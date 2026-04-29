"""
Phase 5c: Davis et al. (ICLR 2025) — Valid Conformal Prediction for Dynamic GNNs.

Implements the bipartite "unfolding" representation:

    A^UNF = [ 0      A          ]
            [ A^T    0          ]
    A = [ A^(1) | A^(2) | ... | A^(T) ]   (column concatenation of weekly snapshots)

Rows are n anchor nodes (one per unique bond, identity-only).
Columns are n*T (bond, week) pairs with their weekly features.
A standard 2-layer GNN on this bipartite produces an embedding per (bond, week)
that is exchangeable across cal/test weeks under their assumptions, justifying
plain split conformal on (bond, week) calibration scores.

We extend their classification result to regression by using the absolute
residual nonconformity score (the exchangeability argument is task-agnostic;
only the score function changes).

Inputs:
  data/graphs/                       weekly snapshot graphs (already per-week)
  data/baseline_predictions.parquet  optional: ridge/xgb base predictions for
                                     a residual-correction variant

Outputs:
  data/unfolded_intervals.parquet    (cusip, snapshot, split, mu, lo, hi)
  data/unfolded_results.parquet      summary table
"""

from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch_geometric.nn import SAGEConv
from sklearn.preprocessing import StandardScaler

DATA   = Path(__file__).parent / "data"
GRAPHS = DATA / "graphs"

ALPHA = 0.10
TRAIN_END = "2024-04-22"
CAL_END   = "2024-05-27"

DEVICE = torch.device(
    "mps"  if torch.backends.mps.is_available() else
    "cuda" if torch.cuda.is_available() else
    "cpu"
)
print(f"Device: {DEVICE}")
torch.manual_seed(0); np.random.seed(0)


# ---------------------------------------------------------------------------
# 1. Splits + features
# ---------------------------------------------------------------------------

summary = pd.read_parquet(GRAPHS / "_summary.parquet").sort_values("snapshot")
snaps = summary.snapshot.tolist()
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


def fit_scaler():
    parts = []
    for s in train_snaps:
        n = pd.read_parquet(GRAPHS / f"nodes_{pd.Timestamp(s).strftime('%Y-%m-%d')}.parquet")
        parts.append(n[NUMERIC])
    big = pd.concat(parts, ignore_index=True)
    fill = big.mean()
    scaler = StandardScaler().fit(big.fillna(fill).values)
    return fill, scaler


def feat_matrix(nodes, fill, scaler):
    num = nodes[NUMERIC].fillna(fill).values
    sec = np.zeros((len(nodes), len(SECTORS)), dtype=np.float32)
    s_arr = nodes.sector.fillna("Unknown").values
    for i, s in enumerate(SECTORS):
        sec[:, i] = (s_arr == s).astype(np.float32)
    return np.hstack([scaler.transform(num), sec]).astype(np.float32)


# ---------------------------------------------------------------------------
# 2. Build unfolded bipartite graph
# ---------------------------------------------------------------------------
# Node layout in single homogeneous index space:
#   [0, n_anchors)              : anchor rows (one per unique cusip)
#   [n_anchors, n_anchors+n_col): column nodes = (cusip, week) pairs
# Edges (undirected):
#   For each weekly graph snap_t edge (i, j):
#       anchor_i  --  col_(j, t)
#       anchor_j  --  col_(i, t)
#   Plus self-anchor edges:
#       anchor_i  --  col_(i, t)        (so every column connects to its row)

print("Building unfolded bipartite graph...")
fill, scaler = fit_scaler()
in_dim = len(NUMERIC) + len(SECTORS)

# Establish anchor index per cusip (union of all bonds across snapshots)
all_cusips = []
for s in snaps:
    n = pd.read_parquet(GRAPHS / f"nodes_{pd.Timestamp(s).strftime('%Y-%m-%d')}.parquet")
    all_cusips.append(n.cusip.values)
unique_cusips = np.unique(np.concatenate(all_cusips))
cusip_to_anchor = {c: i for i, c in enumerate(unique_cusips)}
n_anchors = len(unique_cusips)
print(f"  unique bonds (anchors): {n_anchors:,}")

# Column nodes: enumerate (cusip, snap) pairs in canonical order, store features
col_rows = []      # (cusip, snap, split, y, base_ridge, base_xgb)
col_feats = []
edges_src = []
edges_dst = []

# Optional: fold in base predictions for residual-correction variant
_base = pd.read_parquet(DATA / "baseline_predictions.parquet")
_base["snapshot"] = pd.to_datetime(_base["date"]).dt.to_period("W-MON").dt.start_time
weekly_base = (_base.groupby(["cusip", "snapshot"], as_index=False)
                    .agg(ridge_pred=("ridge_pred", "mean"),
                         xgb_pred  =("xgb_pred",   "mean")))
weekly_base["snapshot"] = pd.to_datetime(weekly_base["snapshot"])

col_offset = n_anchors  # column nodes start here

for s in snaps:
    snap_str = pd.Timestamp(s).strftime("%Y-%m-%d")
    nodes = pd.read_parquet(GRAPHS / f"nodes_{snap_str}.parquet")
    edges = pd.read_parquet(GRAPHS / f"edges_{snap_str}.parquet")
    snap_ts = pd.Timestamp(s)
    bb = weekly_base.loc[weekly_base.snapshot == snap_ts]
    nodes = nodes.merge(bb, on="cusip", how="left")

    X = feat_matrix(nodes, fill, scaler)
    # Local row index (within this snapshot) -> global column index
    local_to_col = np.arange(len(nodes)) + col_offset

    split = ("train" if s <= TRAIN_END
             else "cal" if s <= CAL_END else "test")
    for i, row in nodes.reset_index(drop=True).iterrows():
        col_rows.append((
            row.cusip, snap_ts, split,
            float(row["residual"]),
            float(row.ridge_pred) if not pd.isna(row.ridge_pred) else 0.0,
            float(row.xgb_pred)   if not pd.isna(row.xgb_pred)   else 0.0,
        ))
    col_feats.append(X)

    # Bipartite edges: anchor_i <-> col_(j, t) for each weekly edge (i, j)
    for src, dst in zip(edges.src.values, edges.dst.values):
        anchor_i = cusip_to_anchor[nodes.cusip.iloc[src]]
        anchor_j = cusip_to_anchor[nodes.cusip.iloc[dst]]
        col_i = local_to_col[src]
        col_j = local_to_col[dst]
        # edge (i, j) -> anchor_i ↔ col_j  AND  anchor_j ↔ col_i
        edges_src.extend([anchor_i, col_j, anchor_j, col_i])
        edges_dst.extend([col_j, anchor_i, col_i, anchor_j])

    # Self-anchor edges
    for i in range(len(nodes)):
        anchor_i = cusip_to_anchor[nodes.cusip.iloc[i]]
        col_i = local_to_col[i]
        edges_src.extend([anchor_i, col_i])
        edges_dst.extend([col_i, anchor_i])

    col_offset += len(nodes)

n_cols = col_offset - n_anchors
print(f"  column nodes (cusip × week): {n_cols:,}")
print(f"  total nodes: {n_anchors + n_cols:,}")
print(f"  bipartite edges: {len(edges_src):,}")

col_feat_mat = np.vstack(col_feats).astype(np.float32)
col_df = pd.DataFrame(col_rows, columns=["cusip", "snapshot", "split",
                                          "residual_true", "ridge_pred", "xgb_pred"])

# Build feature tensor for ALL nodes
# Anchor nodes get zero feature vectors (rely on column features through MP)
X_all = np.zeros((n_anchors + n_cols, in_dim), dtype=np.float32)
X_all[n_anchors:] = col_feat_mat

edge_index = np.stack([edges_src, edges_dst]).astype(np.int64)
print(f"  building tensors...")
X_all_t = torch.from_numpy(X_all).to(DEVICE)
edge_index_t = torch.from_numpy(edge_index).to(DEVICE)

# Column-node target tensor (for training/evaluating only column nodes)
y_col = torch.from_numpy(col_df["residual_true"].values.astype(np.float32)).to(DEVICE)
ridge_col = torch.from_numpy(col_df["ridge_pred"].values.astype(np.float32)).to(DEVICE)
xgb_col   = torch.from_numpy(col_df["xgb_pred"].values.astype(np.float32)).to(DEVICE)
col_global_idx = torch.arange(n_anchors, n_anchors + n_cols, device=DEVICE)

train_mask = torch.from_numpy((col_df["split"] == "train").values).to(DEVICE)
cal_mask   = torch.from_numpy((col_df["split"] == "cal").values).to(DEVICE)
test_mask  = torch.from_numpy((col_df["split"] == "test").values).to(DEVICE)


# ---------------------------------------------------------------------------
# 3. Unfolded GNN model
# ---------------------------------------------------------------------------

class UnfoldedGNN(torch.nn.Module):
    """2-layer GraphSAGE on the unfolded bipartite + linear skip on col features."""
    def __init__(self, in_dim, hidden=64, dropout=0.2):
        super().__init__()
        self.conv1 = SAGEConv(in_dim, hidden, aggr="mean")
        self.norm1 = torch.nn.LayerNorm(hidden)
        self.conv2 = SAGEConv(hidden, hidden, aggr="mean")
        self.norm2 = torch.nn.LayerNorm(hidden)
        self.skip  = torch.nn.Linear(in_dim, 1)
        self.head  = torch.nn.Linear(hidden, 1)
        self.dropout = dropout

    def forward(self, x, edge_index):
        h = F.relu(self.norm1(self.conv1(x, edge_index)))
        h = F.dropout(h, p=self.dropout, training=self.training)
        h = F.relu(self.norm2(self.conv2(h, edge_index)))
        return (self.head(h) + self.skip(x)).squeeze(-1)


def train_unfolded(label, base_tensor, n_epochs=30, lr=2e-3, weight_decay=1e-4,
                   batch_size=16384):
    """label: 'standalone' (predict residual) or 'xgb_corr' (predict residual - xgb_pred).

    Each epoch: do many gradient updates by mini-batching the LOSS over training
    column-nodes. Forward pass still uses the full unfolded graph (preserves the
    architectural benefit of message passing across weeks via anchor rows).
    """
    print(f"\n=== Unfolded GNN ({label}) ===")
    model = UnfoldedGNN(in_dim).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    best_cal = float("inf"); best_state = None; bad = 0; patience = 4

    # Target = residual (standalone) or residual - base (correction)
    y_target = y_col - base_tensor
    train_idx_global = torch.where(train_mask)[0]   # indices into y_col / out_col
    n_train = train_idx_global.numel()
    print(f"  n_train_cols={n_train}, mini-batch={batch_size}, "
          f"steps/epoch={(n_train + batch_size - 1) // batch_size}")

    for epoch in range(1, n_epochs + 1):
        model.train()
        perm = train_idx_global[torch.randperm(n_train, device=DEVICE)]
        epoch_loss = 0.0; n_steps = 0
        for start in range(0, n_train, batch_size):
            opt.zero_grad()
            out = model(X_all_t, edge_index_t)
            out_col = out[n_anchors:]
            batch = perm[start:start + batch_size]
            loss = F.mse_loss(out_col[batch], y_target[batch])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            epoch_loss += loss.item(); n_steps += 1
        train_loss = epoch_loss / n_steps

        model.eval()
        with torch.no_grad():
            out = model(X_all_t, edge_index_t)
            out_col = out[n_anchors:]
            mu_col = out_col + base_tensor
            cal_rmse = float(torch.sqrt(F.mse_loss(mu_col[cal_mask], y_col[cal_mask])))

        if epoch % 2 == 0 or epoch == 1:
            print(f"  epoch {epoch:3d}  train_loss={train_loss:.3f}  cal_rmse={cal_rmse:.2f}")

        if cal_rmse < best_cal - 1e-3:
            best_cal = cal_rmse
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
            if bad >= patience:
                print(f"  early stop at epoch {epoch} (best cal_rmse={best_cal:.2f})")
                break

    model.load_state_dict(best_state); model.eval()

    with torch.no_grad():
        out = model(X_all_t, edge_index_t)
        mu_col = (out[n_anchors:] + base_tensor).cpu().numpy()

    y_np = y_col.cpu().numpy()
    df = col_df.copy()
    df["mu"] = mu_col

    # Split conformal on |y - mu|, n_cal = sum(cal_mask)
    cal = df[df.split == "cal"]
    test = df[df.split == "test"]
    scores = (cal["residual_true"] - cal["mu"]).abs().values
    n = len(scores)
    q_level = min(np.ceil((n + 1) * (1 - ALPHA)) / n, 1.0)
    q = float(np.quantile(scores, q_level, method="higher"))
    print(f"  cal scores: n={n}, q_hat={q:.3f}")

    test = test.assign(lo=test["mu"] - q, hi=test["mu"] + q)
    cov = float(((test["residual_true"] >= test["lo"]) &
                 (test["residual_true"] <= test["hi"])).mean())
    med_w = float((test["hi"] - test["lo"]).median())
    mean_w = float((test["hi"] - test["lo"]).mean())
    cal_rmse = float(np.sqrt(((cal["residual_true"] - cal["mu"])**2).mean()))
    test_rmse = float(np.sqrt(((test["residual_true"] - test["mu"])**2).mean()))
    print(f"  CAL  RMSE={cal_rmse:.2f}   TEST RMSE={test_rmse:.2f}")
    print(f"  TEST coverage={cov:.4f}  median_width={med_w:.2f} bps  "
          f"mean_width={mean_w:.2f} bps")

    df["q_hat"] = q
    df["lo"] = df["mu"] - q
    df["hi"] = df["mu"] + q
    df["method"] = f"unfolded_{label}"
    return df, {"method": f"unfolded_{label}",
                "test_rmse": test_rmse, "coverage": cov,
                "median_width": med_w, "mean_width": mean_w, "q_hat": q}


# Two flavors: standalone unfolded GNN and unfolded with xgb correction
df_std, m_std = train_unfolded("standalone", torch.zeros_like(y_col))
df_xgb, m_xgb = train_unfolded("xgb_corr",  xgb_col)

# ---------------------------------------------------------------------------
# 4. Save
# ---------------------------------------------------------------------------

out = pd.concat([df_std, df_xgb], ignore_index=True)
out.to_parquet(DATA / "unfolded_intervals.parquet", index=False)
results = pd.DataFrame([m_std, m_xgb])
print("\n=== Unfolded GNN summary (alpha=0.10) ===")
print(results.to_string(index=False))
results.to_parquet(DATA / "unfolded_results.parquet", index=False)
