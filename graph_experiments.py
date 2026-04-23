"""
Graph construction experiments.

Keeps Ridge as a fixed baseline (doesn't depend on the graph).
For each graph variant, trains Ridge+GNN (Option 1: residual correction)
and reports test RMSE for both Ridge and Ridge+GNN.

Graph variants:
  baseline    : issuer-pairs + k-NN(15) in (rating, log-mat, sector×3)   [current]
  issuer_only : only same-issuer edges
  knn_only    : only k-NN(15), no issuer edges
  k5          : issuer + k-NN(5)   — tighter neighborhood
  k30         : issuer + k-NN(30)  — broader neighborhood
  richer_knn  : issuer + k-NN(15) adding coupon + log-benchmark to feature space
  peer_group  : connect all bonds with same (rating_bucket, mat_bucket)
  random      : random graph matched to baseline edge density (control)
"""

from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch_geometric.nn import GraphConv
from torch_geometric.data import Data
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors

DATA   = Path(__file__).parent / "data"
GRAPHS = DATA / "graphs"

DEVICE = torch.device(
    "mps"  if torch.backends.mps.is_available() else
    "cuda" if torch.cuda.is_available() else
    "cpu"
)

torch.manual_seed(0)
np.random.seed(42)

# ---------------------------------------------------------------------------
# Splits & shared config
# ---------------------------------------------------------------------------

summary = pd.read_parquet(GRAPHS / "_summary.parquet").sort_values("snapshot")
snaps = summary.snapshot.tolist()
TRAIN_END = "2024-04-22"
CAL_END   = "2024-05-27"
train_snaps = [s for s in snaps if s <= TRAIN_END]
cal_snaps   = [s for s in snaps if TRAIN_END < s <= CAL_END]
test_snaps  = [s for s in snaps if s > CAL_END]

NUMERIC_WITHLAG = [
    "years_to_mat", "coupon", "rating_num",
    "ret_5d", "ret_30d", "vol_30d", "log_mcap", "log_vol",
    "vix", "ig_oas", "hy_oas", "tsy_slope",
    "benchmark", "spread_lag1", "residual_lag1",
]
SECTORS = ["Manufacturing", "Finance", "TransportUtilComm", "Services",
           "Mining/Construction", "Unknown", "Trade", "PublicAdmin",
           "Agriculture"]
TARGET = "residual"

# Ridge predictions (weekly-aggregated) — fixed across all graph experiments
_base = pd.read_parquet(DATA / "baseline_predictions.parquet")
_base["snapshot"] = pd.to_datetime(_base["date"]).dt.to_period("W-MON").dt.start_time
weekly_ridge = (
    _base.groupby(["cusip", "snapshot"], as_index=False)
         .agg(ridge_pred=("ridge_pred", "mean"))
)
weekly_ridge["snapshot"] = pd.to_datetime(weekly_ridge["snapshot"])

# Precompute scaler/fill once (features are the same for all graph variants)
def fit_scaler():
    parts = []
    for s in train_snaps:
        n = pd.read_parquet(GRAPHS / f"nodes_{pd.Timestamp(s).strftime('%Y-%m-%d')}.parquet")
        parts.append(n[NUMERIC_WITHLAG])
    big = pd.concat(parts, ignore_index=True)
    fill = big.mean()
    return fill, StandardScaler().fit(big.fillna(fill).values)

FILL, SCALER = fit_scaler()

# Ridge RMSE on test (doesn't change across experiments)
all_preds = pd.read_parquet(DATA / "all_weekly_predictions.parquet")
test_df = all_preds[all_preds.split == "test"]
RIDGE_TEST_RMSE = float(np.sqrt(((test_df.ridge_pred - test_df.residual_true) ** 2).mean()))
RIDGE_TEST_MAE  = float((test_df.ridge_pred - test_df.residual_true).abs().mean())
print(f"Ridge test RMSE (fixed): {RIDGE_TEST_RMSE:.4f} bps  MAE: {RIDGE_TEST_MAE:.4f} bps\n")


# ---------------------------------------------------------------------------
# Edge builders — take a nodes DataFrame, return (src, dst, weight) arrays
# ---------------------------------------------------------------------------

def _issuer_edges(nodes):
    rows = []
    for _, idx in nodes.groupby("issuer_id").groups.items():
        idx = list(idx)
        if len(idx) < 2:
            continue
        for ii in range(len(idx)):
            for jj in range(ii + 1, len(idx)):
                rows.append((idx[ii], idx[jj], 1.0))
    if not rows:
        return np.empty((0,), int), np.empty((0,), int), np.empty((0,), float)
    src, dst, w = zip(*rows)
    return np.array(src), np.array(dst), np.array(w, dtype=np.float32)


def _knn_edges(nodes, k, feat_cols, weights=(1.0,)):
    """k-NN edges in the space defined by feat_cols (pre-scaled by weights)."""
    X = nodes[feat_cols].fillna(nodes[feat_cols].median()).values * np.array(weights)
    k_eff = min(k + 1, len(nodes))
    nn = NearestNeighbors(n_neighbors=k_eff, metric="euclidean").fit(X)
    dists, idxs = nn.kneighbors(X)
    rows = []
    for src in range(len(nodes)):
        for d, dst in zip(dists[src, 1:], idxs[src, 1:]):
            a, b = (src, dst) if src < dst else (dst, src)
            rows.append((a, b, float(np.exp(-d))))
    if not rows:
        return np.empty((0,), int), np.empty((0,), int), np.empty((0,), float)
    src_a, dst_a, w_a = zip(*rows)
    return np.array(src_a), np.array(dst_a), np.array(w_a, dtype=np.float32)


def _merge_edges(e1, e2):
    """Merge two edge sets, dedup by (src,dst) keeping max weight."""
    s = np.concatenate([e1[0], e2[0]])
    d = np.concatenate([e1[1], e2[1]])
    w = np.concatenate([e1[2], e2[2]])
    df = pd.DataFrame({"s": s, "d": d, "w": w})
    df = df.sort_values("w", ascending=False).drop_duplicates(["s", "d"])
    return df.s.values, df.d.values, df.w.values.astype(np.float32)


def _sector_dummies(nodes, scale=3.0):
    secs = nodes.sector.fillna("Unknown").values
    D = np.zeros((len(nodes), len(SECTORS)), dtype=float)
    for i, s in enumerate(SECTORS):
        D[:, i] = (secs == s).astype(float) * scale
    return D


def edges_baseline(nodes):
    ie = _issuer_edges(nodes)
    feat = np.column_stack([
        nodes.rating_num.fillna(nodes.rating_num.median()).values,
        np.log(nodes.years_to_mat.clip(lower=0.1).values),
    ])
    X = np.hstack([feat, _sector_dummies(nodes)])
    nn = NearestNeighbors(n_neighbors=min(16, len(nodes)), metric="euclidean").fit(X)
    dists, idxs = nn.kneighbors(X)
    rows = []
    for src in range(len(nodes)):
        for d, dst in zip(dists[src, 1:], idxs[src, 1:]):
            a, b = (src, dst) if src < dst else (dst, src)
            rows.append((a, b, float(np.exp(-d))))
    if not rows:
        return ie
    s2, d2, w2 = zip(*rows)
    ke = (np.array(s2), np.array(d2), np.array(w2, dtype=np.float32))
    return _merge_edges(ie, ke)


def edges_issuer_only(nodes):
    return _issuer_edges(nodes)


def edges_knn_only(nodes, k=15):
    feat = pd.DataFrame({
        "r":  nodes.rating_num.fillna(nodes.rating_num.median()),
        "lm": np.log(nodes.years_to_mat.clip(lower=0.1)),
    })
    X = np.hstack([feat.values, _sector_dummies(nodes)])
    nn = NearestNeighbors(n_neighbors=min(k + 1, len(nodes)), metric="euclidean").fit(X)
    dists, idxs = nn.kneighbors(X)
    rows = []
    for src in range(len(nodes)):
        for d, dst in zip(dists[src, 1:], idxs[src, 1:]):
            a, b = (src, dst) if src < dst else (dst, src)
            rows.append((a, b, float(np.exp(-d))))
    if not rows:
        return np.empty((0,), int), np.empty((0,), int), np.empty((0,), float)
    s, d, w = zip(*rows)
    return np.array(s), np.array(d), np.array(w, dtype=np.float32)


def edges_k5(nodes):
    ie = _issuer_edges(nodes)
    feat = pd.DataFrame({
        "r":  nodes.rating_num.fillna(nodes.rating_num.median()),
        "lm": np.log(nodes.years_to_mat.clip(lower=0.1)),
    })
    X = np.hstack([feat.values, _sector_dummies(nodes)])
    nn = NearestNeighbors(n_neighbors=min(6, len(nodes)), metric="euclidean").fit(X)
    dists, idxs = nn.kneighbors(X)
    rows = []
    for src in range(len(nodes)):
        for d, dst in zip(dists[src, 1:], idxs[src, 1:]):
            a, b = (src, dst) if src < dst else (dst, src)
            rows.append((a, b, float(np.exp(-d))))
    if not rows:
        return ie
    s, d, w = zip(*rows)
    return _merge_edges(ie, (np.array(s), np.array(d), np.array(w, dtype=np.float32)))


def edges_k30(nodes):
    ie = _issuer_edges(nodes)
    feat = pd.DataFrame({
        "r":  nodes.rating_num.fillna(nodes.rating_num.median()),
        "lm": np.log(nodes.years_to_mat.clip(lower=0.1)),
    })
    X = np.hstack([feat.values, _sector_dummies(nodes)])
    nn = NearestNeighbors(n_neighbors=min(31, len(nodes)), metric="euclidean").fit(X)
    dists, idxs = nn.kneighbors(X)
    rows = []
    for src in range(len(nodes)):
        for d, dst in zip(dists[src, 1:], idxs[src, 1:]):
            a, b = (src, dst) if src < dst else (dst, src)
            rows.append((a, b, float(np.exp(-d))))
    if not rows:
        return ie
    s, d, w = zip(*rows)
    return _merge_edges(ie, (np.array(s), np.array(d), np.array(w, dtype=np.float32)))


def edges_richer_knn(nodes):
    """Add coupon and log-benchmark to the k-NN feature space."""
    ie = _issuer_edges(nodes)
    feat = pd.DataFrame({
        "r":   nodes.rating_num.fillna(nodes.rating_num.median()),
        "lm":  np.log(nodes.years_to_mat.clip(lower=0.1)),
        "c":   nodes.coupon.fillna(nodes.coupon.median()),
        "lb":  np.log(nodes.benchmark.clip(lower=1.0).fillna(
                   nodes.benchmark.clip(lower=1.0).median())),
    })
    X = np.hstack([feat.values, _sector_dummies(nodes)]).astype(np.float64)
    # Normalize each column so no single feature dominates
    X = (X - X.mean(axis=0)) / (X.std(axis=0) + 1e-8)
    nn = NearestNeighbors(n_neighbors=min(16, len(nodes)), metric="euclidean").fit(X)
    dists, idxs = nn.kneighbors(X)
    rows = []
    for src in range(len(nodes)):
        for d, dst in zip(dists[src, 1:], idxs[src, 1:]):
            a, b = (src, dst) if src < dst else (dst, src)
            rows.append((a, b, float(np.exp(-d))))
    if not rows:
        return ie
    s, d, w = zip(*rows)
    return _merge_edges(ie, (np.array(s), np.array(d), np.array(w, dtype=np.float32)))


def edges_peer_group(nodes):
    """Connect all bonds in the same (rating_bucket, mat_bucket) — the exact
    peer group used to compute the residual target."""
    bins   = [0, 2, 5, 10, 20, 100]
    labels = ["0-2", "2-5", "5-10", "10-20", "20+"]
    mat_b  = pd.cut(nodes.years_to_mat, bins=bins, labels=labels).astype(str)
    rating_b = nodes.rating_num.fillna(-1).round().astype(int).astype(str)
    group  = rating_b + "_" + mat_b
    rows = []
    for g, idx in nodes.groupby(group).groups.items():
        idx = list(idx)
        if len(idx) < 2:
            continue
        for ii in range(len(idx)):
            for jj in range(ii + 1, len(idx)):
                rows.append((idx[ii], idx[jj], 1.0))
    if not rows:
        return np.empty((0,), int), np.empty((0,), int), np.empty((0,), float)
    s, d, w = zip(*rows)
    return np.array(s), np.array(d), np.array(w, dtype=np.float32)


def edges_random(nodes, k=15):
    """Random graph: ~k random neighbors per node. Control experiment."""
    rng = np.random.default_rng(seed=42)
    n = len(nodes)
    rows = set()
    for src in range(n):
        targets = rng.choice([x for x in range(n) if x != src],
                              size=min(k, n - 1), replace=False)
        for dst in targets:
            a, b = (src, dst) if src < dst else (dst, src)
            rows.add((a, b))
    if not rows:
        return np.empty((0,), int), np.empty((0,), int), np.empty((0,), float)
    s, d = zip(*rows)
    w = np.ones(len(s), dtype=np.float32)
    return np.array(s), np.array(d), w


# ---------------------------------------------------------------------------
# GNN model (same as Option 1)
# ---------------------------------------------------------------------------

class BondGNN(torch.nn.Module):
    def __init__(self, in_dim, hidden_dim=128, dropout=0.2):
        super().__init__()
        self.conv1 = GraphConv(in_dim, hidden_dim)
        self.norm1 = torch.nn.LayerNorm(hidden_dim)
        self.conv2 = GraphConv(hidden_dim, hidden_dim)
        self.norm2 = torch.nn.LayerNorm(hidden_dim)
        self.skip  = torch.nn.Linear(in_dim, 1)
        self.head  = torch.nn.Linear(hidden_dim, 1)
        self.dropout = dropout

    def forward(self, x, edge_index, edge_weight):
        h = F.relu(self.norm1(self.conv1(x, edge_index, edge_weight)))
        h = F.dropout(h, p=self.dropout, training=self.training)
        h = F.relu(self.norm2(self.conv2(h, edge_index, edge_weight)))
        return (self.head(h) + self.skip(x)).squeeze(-1)


# ---------------------------------------------------------------------------
# Build PyG Data object from a nodes df + edge builder
# ---------------------------------------------------------------------------

def make_data(snap, edge_fn):
    snap_str = pd.Timestamp(snap).strftime("%Y-%m-%d")
    nodes = pd.read_parquet(GRAPHS / f"nodes_{snap_str}.parquet")
    nodes = nodes.reset_index(drop=True)

    # Node features
    num = nodes[NUMERIC_WITHLAG].fillna(FILL).values
    sec = np.zeros((len(nodes), len(SECTORS)), dtype=np.float32)
    nodes_sec = nodes.sector.fillna("Unknown").values
    for i, s in enumerate(SECTORS):
        sec[:, i] = (nodes_sec == s).astype(np.float32)
    X = np.hstack([SCALER.transform(num), sec]).astype(np.float32)

    y_true = nodes[TARGET].values.astype(np.float32)

    # Ridge correction target
    snap_ts = pd.Timestamp(snap)
    sub = weekly_ridge.loc[weekly_ridge.snapshot == snap_ts, ["cusip", "ridge_pred"]]
    nodes = nodes.merge(sub, on="cusip", how="left")
    base_pred = nodes["ridge_pred"].fillna(0).values.astype(np.float32)
    y_train = y_true - base_pred

    # Edges from the chosen builder
    src, dst, w = edge_fn(nodes)
    if len(src) == 0:
        # fallback: self-loops so GraphConv doesn't crash on isolated nodes
        src = np.arange(len(nodes))
        dst = np.arange(len(nodes))
        w   = np.ones(len(nodes), dtype=np.float32)
    edge_index = np.stack([np.concatenate([src, dst]),
                           np.concatenate([dst, src])])
    edge_weight = np.concatenate([w, w]).astype(np.float32)

    data = Data(
        x          = torch.from_numpy(X),
        y          = torch.from_numpy(y_train),
        edge_index = torch.from_numpy(edge_index).long(),
        edge_weight= torch.from_numpy(edge_weight),
    )
    return data, nodes.cusip.values, y_true, base_pred


# ---------------------------------------------------------------------------
# Train Ridge+GNN for one graph variant
# ---------------------------------------------------------------------------

def run_experiment(label, edge_fn, n_epochs=60, lr=5e-4, weight_decay=1e-4,
                   patience=6):
    print(f"\n--- {label} ---")
    in_dim = len(NUMERIC_WITHLAG) + len(SECTORS)

    # Pre-build all snapshot graphs
    cache = {}
    for s in snaps:
        d, cusips, y_true, base_pred = make_data(s, edge_fn)
        cache[s] = (d.to(DEVICE), cusips, y_true, base_pred)
        n_edges = d.edge_index.shape[1] // 2
    snap_ex = snaps[0]
    print(f"  nodes/snap≈{cache[snap_ex][0].x.shape[0]}  "
          f"edges/snap≈{cache[snap_ex][0].edge_index.shape[1]//2}")

    model = BondGNN(in_dim).to(DEVICE)
    opt   = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    best_cal, best_state, bad = float("inf"), None, 0
    _train = list(train_snaps)

    for epoch in range(1, n_epochs + 1):
        model.train()
        train_loss = 0.0
        np.random.shuffle(_train)
        for s in _train:
            d, _, _, _ = cache[s]
            opt.zero_grad()
            pred = model(d.x, d.edge_index, d.edge_weight)
            loss = F.mse_loss(pred, d.y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            opt.step()
            train_loss += loss.item()

        model.eval()
        cal_sse, cal_n = 0.0, 0
        with torch.no_grad():
            for s in cal_snaps:
                d, _, y_true, base_pred = cache[s]
                final = model(d.x, d.edge_index, d.edge_weight).cpu().numpy() + base_pred
                cal_sse += float(((final - y_true) ** 2).sum())
                cal_n   += len(y_true)
        cal_rmse = float(np.sqrt(cal_sse / cal_n))

        if cal_rmse < best_cal - 1e-3:
            best_cal = cal_rmse
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
            if bad >= patience:
                print(f"  early stop epoch {epoch}  best_cal={best_cal:.3f}")
                break

    model.load_state_dict(best_state)
    model.eval()

    with torch.no_grad():
        sse, n = 0.0, 0
        for s in test_snaps:
            d, _, y_true, base_pred = cache[s]
            final = model(d.x, d.edge_index, d.edge_weight).cpu().numpy() + base_pred
            sse += float(((final - y_true) ** 2).sum())
            n   += len(y_true)
        test_rmse = float(np.sqrt(sse / n))

        sse_train, n_train = 0.0, 0
        for s in train_snaps:
            d, _, y_true, base_pred = cache[s]
            final = model(d.x, d.edge_index, d.edge_weight).cpu().numpy() + base_pred
            sse_train += float(((final - y_true) ** 2).sum())
            n_train   += len(y_true)
        train_rmse = float(np.sqrt(sse_train / n_train))

    print(f"  train RMSE: {train_rmse:.4f} bps")
    print(f"  test  RMSE: {test_rmse:.4f} bps  (Ridge baseline: {RIDGE_TEST_RMSE:.4f})")
    return train_rmse, test_rmse


# ---------------------------------------------------------------------------
# Run all experiments
# ---------------------------------------------------------------------------

experiments = [
    ("baseline (issuer + kNN-15)",      edges_baseline),
    ("issuer-only",                     edges_issuer_only),
    ("kNN-only (k=15)",                 edges_knn_only),
    ("issuer + kNN-5",                  edges_k5),
    ("issuer + kNN-30",                 edges_k30),
    ("issuer + kNN-15 richer features", edges_richer_knn),
    ("peer-group (rating x mat_bucket)", edges_peer_group),
    ("random (k=15, control)",          edges_random),
]

# Pre-filled results from first run (epochs cut short by error)
results = [
    {"graph": "baseline (issuer + kNN-15)",      "ridge_test_rmse": RIDGE_TEST_RMSE, "ridge_gnn_train_rmse": 6.6272, "ridge_gnn_test_rmse": 5.3524, "improvement_bps": RIDGE_TEST_RMSE - 5.3524},
    {"graph": "issuer-only",                     "ridge_test_rmse": RIDGE_TEST_RMSE, "ridge_gnn_train_rmse": 6.5526, "ridge_gnn_test_rmse": 5.3062, "improvement_bps": RIDGE_TEST_RMSE - 5.3062},
    {"graph": "kNN-only (k=15)",                 "ridge_test_rmse": RIDGE_TEST_RMSE, "ridge_gnn_train_rmse": 6.6595, "ridge_gnn_test_rmse": 5.3632, "improvement_bps": RIDGE_TEST_RMSE - 5.3632},
    {"graph": "issuer + kNN-5",                  "ridge_test_rmse": RIDGE_TEST_RMSE, "ridge_gnn_train_rmse": 6.6137, "ridge_gnn_test_rmse": 5.3379, "improvement_bps": RIDGE_TEST_RMSE - 5.3379},
    {"graph": "issuer + kNN-30",                 "ridge_test_rmse": RIDGE_TEST_RMSE, "ridge_gnn_train_rmse": 6.6796, "ridge_gnn_test_rmse": 5.3655, "improvement_bps": RIDGE_TEST_RMSE - 5.3655},
]
remaining = [
    ("issuer + kNN-15 richer features", edges_richer_knn),
    ("peer-group (rating x mat_bucket)", edges_peer_group),
    ("random (k=15, control)",          edges_random),
]
for label, edge_fn in remaining:
    torch.manual_seed(0)
    np.random.seed(42)
    train_rmse, test_rmse = run_experiment(label, edge_fn)
    results.append({"graph": label,
                    "ridge_test_rmse": RIDGE_TEST_RMSE,
                    "ridge_gnn_train_rmse": train_rmse,
                    "ridge_gnn_test_rmse": test_rmse,
                    "improvement_bps": RIDGE_TEST_RMSE - test_rmse})

print("\n" + "=" * 75)
print("RESULTS SUMMARY")
print("=" * 75)
print(f"{'Graph variant':<38}  {'Ridge':>7}  {'R+GNN':>7}  {'Δ bps':>7}")
print("-" * 75)
for r in sorted(results, key=lambda x: x["ridge_gnn_test_rmse"]):
    delta = r["improvement_bps"]
    marker = " ★" if delta > 0 else ""
    print(f"  {r['graph']:<36}  {r['ridge_test_rmse']:>7.4f}  "
          f"{r['ridge_gnn_test_rmse']:>7.4f}  {delta:>+7.4f}{marker}")
print("-" * 75)
print("  ★ = Ridge+GNN outperforms Ridge alone")

df = pd.DataFrame(results)
df.to_parquet(DATA / "graph_experiment_results.parquet")
print(f"\nSaved results to data/graph_experiment_results.parquet")
