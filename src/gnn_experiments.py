from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch_geometric.nn import GraphConv, GATConv, SAGEConv, Node2Vec
from torch_geometric.data import Data
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors

DATA   = Path(__file__).resolve().parent.parent / "data"
GRAPHS = DATA / "graphs"

DEVICE = torch.device(
    "mps"  if torch.backends.mps.is_available() else
    "cuda" if torch.cuda.is_available() else
    "cpu"
)

torch.manual_seed(0)
np.random.seed(42)


summary = pd.read_parquet(GRAPHS / "_summary.parquet").sort_values("snapshot")
snaps = summary.snapshot.tolist()
TRAIN_END = "2024-04-22"
CAL_END   = "2024-05-27"
train_snaps = [s for s in snaps if s <= TRAIN_END]
cal_snaps   = [s for s in snaps if TRAIN_END < s <= CAL_END]
test_snaps  = [s for s in snaps if s > CAL_END]

NUMERIC = [
    "years_to_mat", "coupon", "rating_num",
    "ret_5d", "ret_30d", "vol_30d", "log_mcap", "log_vol",
    "vix", "ig_oas", "hy_oas", "tsy_slope",
    "benchmark", "spread_lag1", "residual_lag1",
]
SECTORS = ["Manufacturing", "Finance", "TransportUtilComm", "Services",
           "Mining/Construction", "Unknown", "Trade", "PublicAdmin",
           "Agriculture"]
TARGET = "residual"

_base = pd.read_parquet(DATA / "baseline_predictions.parquet")
_base["snapshot"] = pd.to_datetime(_base["date"]).dt.to_period("W-MON").dt.start_time
weekly_ridge = (
    _base.groupby(["cusip", "snapshot"], as_index=False)
         .agg(ridge_pred=("ridge_pred", "mean"))
)
weekly_ridge["snapshot"] = pd.to_datetime(weekly_ridge["snapshot"])

parts = []
for s in train_snaps:
    n = pd.read_parquet(GRAPHS / f"nodes_{pd.Timestamp(s).strftime('%Y-%m-%d')}.parquet")
    parts.append(n[NUMERIC])
big = pd.concat(parts, ignore_index=True)
FILL = big.mean()
SCALER = StandardScaler().fit(big.fillna(FILL).values)

all_preds = pd.read_parquet(DATA / "all_weekly_predictions.parquet")
test_df   = all_preds[all_preds.split == "test"]
RIDGE_TEST_RMSE = float(np.sqrt(((test_df.ridge_pred - test_df.residual_true) ** 2).mean()))
print(f"ridge test RMSE: {RIDGE_TEST_RMSE:.4f} bps")


def _sector_OH(nodes):
    D = np.zeros((len(nodes), len(SECTORS)), dtype=np.float64)
    sec = nodes.sector.fillna("Unknown").values
    for i, s in enumerate(SECTORS):
        D[:, i] = (sec == s) * 3.0
    return D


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
        return np.zeros(0, int), np.zeros(0, int), np.zeros(0, np.float32)
    s, d, w = zip(*rows)
    return np.array(s), np.array(d), np.array(w, np.float32)


def _topk_edges(sim_matrix, k):
    np.fill_diagonal(sim_matrix, -np.inf)
    rows = []
    for src in range(sim_matrix.shape[0]):
        top = np.argsort(-sim_matrix[src])[:k]
        for dst in top:
            w = float(sim_matrix[src, dst])
            if not np.isfinite(w) or w <= 0:
                continue
            a, b = (src, dst) if src < dst else (dst, src)
            rows.append((a, b, w))
    if not rows:
        return np.zeros(0, int), np.zeros(0, int), np.zeros(0, np.float32)
    s, d, w = zip(*rows)
    df = pd.DataFrame({"s": s, "d": d, "w": w}).sort_values("w", ascending=False).drop_duplicates(["s", "d"])
    return df.s.values.astype(int), df.d.values.astype(int), df.w.values.astype(np.float32)


def _merge(ie, ke):
    df = pd.DataFrame({"s": np.concatenate([ie[0], ke[0]]),
                        "d": np.concatenate([ie[1], ke[1]]),
                        "w": np.concatenate([ie[2], ke[2]])})
    df = df.sort_values("w", ascending=False).drop_duplicates(["s", "d"])
    return df.s.values.astype(int), df.d.values.astype(int), df.w.values.astype(np.float32)


def _base_feature_matrix(nodes):
    feat = np.column_stack([
        nodes.rating_num.fillna(nodes.rating_num.median()).values,
        np.log(nodes.years_to_mat.clip(lower=0.1).values),
    ])
    return np.hstack([feat, _sector_OH(nodes)]).astype(np.float64)


def edges_issuer_only(nodes):
    return _issuer_edges(nodes)


def edges_euclidean_knn(nodes, k=15):
    X = _base_feature_matrix(nodes)
    nn = NearestNeighbors(n_neighbors=min(k+1, len(nodes)), metric="euclidean").fit(X)
    dists, idxs = nn.kneighbors(X)
    rows = []
    for src in range(len(nodes)):
        for d, dst in zip(dists[src, 1:], idxs[src, 1:]):
            a, b = (src, dst) if src < dst else (dst, src)
            rows.append((a, b, float(np.exp(-d))))
    ie = _issuer_edges(nodes)
    if not rows:
        return ie
    s, d, w = zip(*rows)
    return _merge(ie, (np.array(s), np.array(d), np.array(w, np.float32)))


def edges_cosine_knn(nodes, k=15):
    X = _base_feature_matrix(nodes)
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    norms = np.where(norms < 1e-8, 1.0, norms)
    X_norm = X / norms
    sim = (X_norm @ X_norm.T).clip(0, 1)
    se, de, we = _topk_edges(sim, k)
    return _merge(_issuer_edges(nodes), (se, de, we))


def edges_dotproduct_knn(nodes, k=15):
    X = _base_feature_matrix(nodes)
    X_sc = X / (X.std(axis=0) + 1e-8)
    sim = (X_sc @ X_sc.T)
    sim = (sim - sim.min()) / (sim.max() - sim.min() + 1e-8)
    se, de, we = _topk_edges(sim, k)
    return _merge(_issuer_edges(nodes), (se, de, we))


def edges_fullfeature_cosine(nodes, k=15):
    num = nodes[NUMERIC].fillna(nodes[NUMERIC].median()).values.astype(np.float64)
    norms = np.linalg.norm(num, axis=1, keepdims=True)
    norms = np.where(norms < 1e-8, 1.0, norms)
    num_norm = num / norms
    sim = (num_norm @ num_norm.T).clip(0, 1)
    se, de, we = _topk_edges(sim, k)
    return _merge(_issuer_edges(nodes), (se, de, we))


class GNN_GraphConv(torch.nn.Module):
    def __init__(self, in_dim, hidden=128, dropout=0.2):
        super().__init__()
        self.conv1 = GraphConv(in_dim, hidden); self.norm1 = torch.nn.LayerNorm(hidden)
        self.conv2 = GraphConv(hidden, hidden); self.norm2 = torch.nn.LayerNorm(hidden)
        self.skip = torch.nn.Linear(in_dim, 1); self.head = torch.nn.Linear(hidden, 1)
        self.drop = dropout
    def forward(self, x, edge_index, edge_weight):
        h = F.relu(self.norm1(self.conv1(x, edge_index, edge_weight)))
        h = F.dropout(h, p=self.drop, training=self.training)
        h = F.relu(self.norm2(self.conv2(h, edge_index, edge_weight)))
        return (self.head(h) + self.skip(x)).squeeze(-1)


class GNN_GAT(torch.nn.Module):
    def __init__(self, in_dim, hidden=128, dropout=0.2):
        super().__init__()
        heads = 4
        self.conv1 = GATConv(in_dim,  hidden // heads, heads=heads, dropout=dropout)
        self.norm1 = torch.nn.LayerNorm(hidden)
        self.conv2 = GATConv(hidden, hidden // heads, heads=heads, dropout=dropout)
        self.norm2 = torch.nn.LayerNorm(hidden)
        self.skip  = torch.nn.Linear(in_dim, 1)
        self.head  = torch.nn.Linear(hidden, 1)
        self.drop  = dropout
    def forward(self, x, edge_index, edge_weight=None):
        h = F.relu(self.norm1(self.conv1(x, edge_index)))
        h = F.dropout(h, p=self.drop, training=self.training)
        h = F.relu(self.norm2(self.conv2(h, edge_index)))
        return (self.head(h) + self.skip(x)).squeeze(-1)


class GNN_SAGE(torch.nn.Module):
    def __init__(self, in_dim, hidden=128, dropout=0.2):
        super().__init__()
        self.conv1 = SAGEConv(in_dim, hidden); self.norm1 = torch.nn.LayerNorm(hidden)
        self.conv2 = SAGEConv(hidden, hidden); self.norm2 = torch.nn.LayerNorm(hidden)
        self.skip  = torch.nn.Linear(in_dim, 1); self.head = torch.nn.Linear(hidden, 1)
        self.drop  = dropout
    def forward(self, x, edge_index, edge_weight=None):
        h = F.relu(self.norm1(self.conv1(x, edge_index)))
        h = F.dropout(h, p=self.drop, training=self.training)
        h = F.relu(self.norm2(self.conv2(h, edge_index)))
        return (self.head(h) + self.skip(x)).squeeze(-1)


class GNN_DeepGraphConv(torch.nn.Module):
    def __init__(self, in_dim, hidden=128, dropout=0.2):
        super().__init__()
        self.conv1 = GraphConv(in_dim,  hidden); self.norm1 = torch.nn.LayerNorm(hidden)
        self.conv2 = GraphConv(hidden,  hidden); self.norm2 = torch.nn.LayerNorm(hidden)
        self.conv3 = GraphConv(hidden,  hidden); self.norm3 = torch.nn.LayerNorm(hidden)
        self.skip  = torch.nn.Linear(in_dim, 1); self.head  = torch.nn.Linear(hidden, 1)
        self.drop  = dropout
    def forward(self, x, edge_index, edge_weight):
        h = F.relu(self.norm1(self.conv1(x, edge_index, edge_weight)))
        h = F.dropout(h, p=self.drop, training=self.training)
        h = F.relu(self.norm2(self.conv2(h, edge_index, edge_weight)))
        h = F.dropout(h, p=self.drop, training=self.training)
        h = F.relu(self.norm3(self.conv3(h, edge_index, edge_weight)))
        return (self.head(h) + self.skip(x)).squeeze(-1)


def compute_node2vec_embeddings(edge_index, n_nodes, dim=32, walk_len=20,
                                 context=10, walks=5, epochs=20):
    if edge_index.shape[1] == 0:
        return np.zeros((n_nodes, dim), dtype=np.float32)
    model = Node2Vec(
        edge_index, embedding_dim=dim, walk_length=walk_len,
        context_size=context, walks_per_node=walks,
        num_negative_samples=1, p=1.0, q=1.0,
        sparse=True,
    ).to("cpu")
    loader = model.loader(batch_size=128, shuffle=True, num_workers=0)
    opt = torch.optim.SparseAdam(list(model.parameters()), lr=0.01)
    model.train()
    for _ in range(epochs):
        for pos_rw, neg_rw in loader:
            opt.zero_grad()
            model.loss(pos_rw, neg_rw).backward()
            opt.step()
    model.eval()
    with torch.no_grad():
        emb = model().cpu().numpy()
    return emb.astype(np.float32)


ISSUER_AGG_COLS = ["issuer_mean_spread_lag1", "issuer_mean_residual_lag1", "issuer_bond_count"]


def add_issuer_aggregates(nodes):
    agg = (nodes.groupby("issuer_id")[["spread_lag1", "residual_lag1"]]
                .transform("mean"))
    count = nodes.groupby("issuer_id")["cusip"].transform("count")
    nodes = nodes.copy()
    nodes["issuer_mean_spread_lag1"]   = agg["spread_lag1"].fillna(0)
    nodes["issuer_mean_residual_lag1"] = agg["residual_lag1"].fillna(0)
    nodes["issuer_bond_count"]         = count.fillna(1)
    return nodes


def _fit_aug_scaler():
    parts = []
    for s in train_snaps:
        n = pd.read_parquet(GRAPHS / f"nodes_{pd.Timestamp(s).strftime('%Y-%m-%d')}.parquet")
        n = add_issuer_aggregates(n)
        parts.append(n[NUMERIC + ISSUER_AGG_COLS])
    big = pd.concat(parts, ignore_index=True)
    fill = big.mean()
    return fill, StandardScaler().fit(big.fillna(fill).values)


def load_snap(snap, edge_fn, extra_feat_fn=None, scaler=None, fill=None,
              numeric_cols=None):
    snap_str = pd.Timestamp(snap).strftime("%Y-%m-%d")
    nodes = pd.read_parquet(GRAPHS / f"nodes_{snap_str}.parquet").reset_index(drop=True)

    if extra_feat_fn is not None:
        nodes = extra_feat_fn(nodes)

    cols = numeric_cols or NUMERIC
    _fill = fill if fill is not None else FILL
    _scaler = scaler if scaler is not None else SCALER

    num = nodes[cols].fillna(_fill[cols] if hasattr(_fill, '__getitem__') else _fill).values
    sec = np.zeros((len(nodes), len(SECTORS)), dtype=np.float32)
    for i, s in enumerate(SECTORS):
        sec[:, i] = (nodes.sector.fillna("Unknown").values == s).astype(np.float32)
    X = np.hstack([_scaler.transform(num), sec]).astype(np.float32)

    y_true = nodes[TARGET].values.astype(np.float32)

    snap_ts = pd.Timestamp(snap)
    sub = weekly_ridge.loc[weekly_ridge.snapshot == snap_ts, ["cusip", "ridge_pred"]]
    nodes = nodes.merge(sub, on="cusip", how="left")
    base_pred = nodes["ridge_pred"].fillna(0).values.astype(np.float32)
    y_train = y_true - base_pred

    src, dst, w = edge_fn(nodes)
    if len(src) == 0:
        src = dst = np.arange(len(nodes)); w = np.ones(len(nodes), np.float32)
    ei = np.stack([np.concatenate([src, dst]), np.concatenate([dst, src])])
    ew = np.concatenate([w, w]).astype(np.float32)

    data = Data(x=torch.from_numpy(X), y=torch.from_numpy(y_train),
                edge_index=torch.from_numpy(ei).long(),
                edge_weight=torch.from_numpy(ew))
    return data, nodes.cusip.values, y_true, base_pred, nodes


def load_snap_node2vec(snap, edge_fn, n2v_dim=32):
    snap_str = pd.Timestamp(snap).strftime("%Y-%m-%d")
    nodes = pd.read_parquet(GRAPHS / f"nodes_{snap_str}.parquet").reset_index(drop=True)

    num = nodes[NUMERIC].fillna(FILL).values
    sec = np.zeros((len(nodes), len(SECTORS)), dtype=np.float32)
    for i, s in enumerate(SECTORS):
        sec[:, i] = (nodes.sector.fillna("Unknown").values == s).astype(np.float32)
    X_base = np.hstack([SCALER.transform(num), sec]).astype(np.float32)

    y_true = nodes[TARGET].values.astype(np.float32)
    snap_ts = pd.Timestamp(snap)
    sub = weekly_ridge.loc[weekly_ridge.snapshot == snap_ts, ["cusip", "ridge_pred"]]
    nodes = nodes.merge(sub, on="cusip", how="left")
    base_pred = nodes["ridge_pred"].fillna(0).values.astype(np.float32)
    y_train = y_true - base_pred

    src, dst, _ = edges_issuer_only(nodes)
    if len(src) == 0:
        src = dst = np.arange(len(nodes))
    ei = np.stack([np.concatenate([src, dst]), np.concatenate([dst, src])])
    ei_t = torch.from_numpy(ei).long()

    emb = compute_node2vec_embeddings(ei_t, len(nodes), dim=n2v_dim)

    X = np.hstack([X_base, emb]).astype(np.float32)

    ei_self = torch.arange(len(nodes)).unsqueeze(0).repeat(2, 1)
    ew_self = torch.ones(len(nodes))

    data = Data(x=torch.from_numpy(X), y=torch.from_numpy(y_train),
                edge_index=ei_self, edge_weight=ew_self)
    return data, nodes.cusip.values, y_true, base_pred, nodes


def train(label, build_cache_fn, model_cls, in_dim,
          n_epochs=60, lr=5e-4, wd=1e-4, patience=6):
    print(f"\n{label}")
    cache = {s: build_cache_fn(s) for s in snaps}

    model = model_cls(in_dim).to(DEVICE)
    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    best_cal, bad = float("inf"), 0
    _train = list(train_snaps)

    for epoch in range(1, n_epochs + 1):
        model.train()
        np.random.shuffle(_train)
        for s in _train:
            d = cache[s][0].to(DEVICE)
            opt.zero_grad()
            loss = F.mse_loss(model(d.x, d.edge_index, d.edge_weight), d.y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        model.eval()
        sse, n = 0.0, 0
        with torch.no_grad():
            for s in cal_snaps:
                d, _, y_true, base_pred = cache[s][:4]
                d = d.to(DEVICE)
                fp = model(d.x, d.edge_index, d.edge_weight).cpu().numpy() + base_pred
                sse += float(((fp - y_true)**2).sum())
                n += len(y_true)
        cal_rmse = float(np.sqrt(sse / n))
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

    sse, n = 0.0, 0
    rows = []
    with torch.no_grad():
        for s in test_snaps:
            item = cache[s]
            d, cusips, y_true, base_pred = item[:4]
            nodes_df = item[4] if len(item) > 4 else None
            d = d.to(DEVICE)
            fp = model(d.x, d.edge_index, d.edge_weight).cpu().numpy() + base_pred
            sse += float(((fp - y_true)**2).sum())
            n += len(y_true)
            for i, (c, p, yt) in enumerate(zip(cusips, fp, y_true)):
                row = {"cusip": c, "snapshot": s, "pred": float(p), "true": float(yt)}
                if nodes_df is not None:
                    r = nodes_df.iloc[i]
                    row.update({"sector": r.get("sector"), "rating_num": r.get("rating_num"),
                                "years_to_mat": r.get("years_to_mat")})
                rows.append(row)

    rmse = float(np.sqrt(sse / n))
    delta = RIDGE_TEST_RMSE - rmse
    print(f"  test RMSE: {rmse:.4f}  delta={delta:+.4f}  (ridge={RIDGE_TEST_RMSE:.4f})")
    return rmse, pd.DataFrame(rows)


in_dim_base = len(NUMERIC) + len(SECTORS)


print("\narchitecture variants (issuer-only edges)")

def _cache_issuer(s):
    return load_snap(s, edges_issuer_only)

arch_results = []
for arch_label, arch_cls in [
    ("GraphConv 2-layer", GNN_GraphConv),
    ("GAT 2-layer 4 heads", GNN_GAT),
    ("GraphSAGE 2-layer", GNN_SAGE),
    ("GraphConv 3-layer", GNN_DeepGraphConv),
]:
    torch.manual_seed(0); np.random.seed(42)
    rmse, df_test = train(arch_label, _cache_issuer, arch_cls, in_dim_base)
    arch_results.append({"variant": arch_label, "test_rmse": rmse,
                          "delta": RIDGE_TEST_RMSE - rmse, "df": df_test})

best_arch = min(arch_results, key=lambda x: x["test_rmse"])
best_arch_df = best_arch["df"]
print(f"\nbest architecture: {best_arch['variant']}")


print("\nedge similarity metrics (issuer + k=15)")

sim_results = []
for sim_label, edge_fn in [
    ("Euclidean kNN",         edges_euclidean_knn),
    ("Cosine kNN",            edges_cosine_knn),
    ("Dot-product kNN",       edges_dotproduct_knn),
    ("Full-feature cosine",   edges_fullfeature_cosine),
]:
    torch.manual_seed(0); np.random.seed(42)
    def _cache_sim(s, _ef=edge_fn):
        return load_snap(s, _ef)
    rmse, _ = train(sim_label, _cache_sim, GNN_GraphConv, in_dim_base)
    sim_results.append({"variant": sim_label, "test_rmse": rmse,
                         "delta": RIDGE_TEST_RMSE - rmse})


print("\nfeature augmentation")

aug_results = []

N2V_DIM = 32
in_dim_n2v = in_dim_base + N2V_DIM

torch.manual_seed(0); np.random.seed(42)

def _cache_n2v(s):
    return load_snap_node2vec(s, edges_issuer_only, n2v_dim=N2V_DIM)

rmse_n2v, _ = train(f"Node2Vec (dim={N2V_DIM})", _cache_n2v,
                     GNN_GraphConv, in_dim_n2v)
aug_results.append({"variant": f"Node2Vec (dim={N2V_DIM})", "test_rmse": rmse_n2v,
                     "delta": RIDGE_TEST_RMSE - rmse_n2v})

fill_aug, scaler_aug = _fit_aug_scaler()
in_dim_aug = len(NUMERIC) + len(ISSUER_AGG_COLS) + len(SECTORS)

torch.manual_seed(0); np.random.seed(42)

def _cache_aug(s):
    return load_snap(s, edges_issuer_only,
                     extra_feat_fn=add_issuer_aggregates,
                     scaler=scaler_aug, fill=fill_aug,
                     numeric_cols=NUMERIC + ISSUER_AGG_COLS)

rmse_aug, _ = train("Issuer-aggregate features", _cache_aug,
                     GNN_GraphConv, in_dim_aug)
aug_results.append({"variant": "Issuer-aggregate features", "test_rmse": rmse_aug,
                     "delta": RIDGE_TEST_RMSE - rmse_aug})


print("\nsubset evaluation (best architecture)")

df = best_arch_df.copy()
df["err_sq"]  = (df["pred"] - df["true"]) ** 2

test_preds = all_preds[all_preds.split == "test"][["cusip", "snapshot", "ridge_pred", "residual_true"]].copy()
test_preds["snapshot"] = pd.to_datetime(test_preds["snapshot"])
df["snapshot"] = pd.to_datetime(df["snapshot"])
df = df.merge(test_preds, on=["cusip", "snapshot"], how="left")


def subset_rmse(mask, label):
    sub = df[mask]
    if len(sub) == 0:
        return None
    gnn_rmse   = float(np.sqrt(sub["err_sq"].mean()))
    ridge_rmse = float(np.sqrt(((sub["ridge_pred"] - sub["residual_true"])**2).mean()))
    delta = ridge_rmse - gnn_rmse
    print(f"  {label:<35}  n={len(sub):>6}  ridge={ridge_rmse:.3f}  r+gnn={gnn_rmse:.3f}  delta={delta:+.3f}")
    return {"subset": label, "n": len(sub), "ridge_rmse": ridge_rmse,
            "gnn_rmse": gnn_rmse, "delta": delta}


subset_results = []
print("  by sector")
for sec in ["Finance", "Manufacturing", "TransportUtilComm", "Services",
            "Mining/Construction", "Trade"]:
    r = subset_rmse(df.sector == sec, f"  {sec}")
    if r: subset_results.append(r)

print("  by rating tier")
for mask, lbl in [
    (df.rating_num <= 5,                                         "  AAA-A (<=5)"),
    ((df.rating_num > 5) & (df.rating_num <= 8),                 "  A-/BBB+ (6-8)"),
    ((df.rating_num > 8) & (df.rating_num <= 11),                "  BBB/BBB- (9-11)"),
    (df.rating_num > 11,                                         "  BB+ and below (>11)"),
]:
    r = subset_rmse(mask, lbl)
    if r: subset_results.append(r)

print("  by maturity")
for mask, lbl in [
    (df.years_to_mat < 5,                                        "  short (<5y)"),
    ((df.years_to_mat >= 5) & (df.years_to_mat < 10),            "  medium (5-10y)"),
    (df.years_to_mat >= 10,                                      "  long (>=10y)"),
]:
    r = subset_rmse(mask, lbl)
    if r: subset_results.append(r)


print(f"\nsummary (ridge {RIDGE_TEST_RMSE:.4f} bps)")

all_main = (
    [{"section": "architecture", **{k: v for k, v in r.items() if k != "df"}}
     for r in arch_results] +
    [{"section": "similarity", **r} for r in sim_results] +
    [{"section": "augmentation", **r} for r in aug_results]
)

for section in ["architecture", "similarity", "augmentation"]:
    rows = [r for r in all_main if r["section"] == section]
    print(f"\n  {section}")
    for r in sorted(rows, key=lambda x: x["test_rmse"]):
        print(f"    {r['variant']:<32}  RMSE={r['test_rmse']:.4f}  delta={r['delta']:+.4f}")

pd.DataFrame(all_main).drop(columns=["section"]).to_parquet(
    DATA / "gnn_experiment_results.parquet")
print(f"\nwrote gnn_experiment_results.parquet")
