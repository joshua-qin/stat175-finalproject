"""
Option 2: Late-fusion ensemble.

Ridge/XGBoost predictions bypass graph convolution entirely. They are
concatenated to the graph embedding AFTER both GraphConv layers and enter
only at the final output head:

  node features → GraphConv → GraphConv → embedding (128-dim)
                                               ↓
                               concat(embedding, base_pred_scaled) → Linear(129,1)
                             + skip: Linear(in_dim, 1)(node features)

Because base_pred never enters message passing it cannot be corrupted by
neighbor averaging. Unlike Option 1, the base prediction is not hard-wired —
the head learns its own weight for it — so there is no guarantee of matching
base-model performance, but the architecture has more flexibility.

Outputs:
  data/gnn_opt2_predictions.parquet
"""

from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch_geometric.nn import GraphConv
from torch_geometric.data import Data
from sklearn.preprocessing import StandardScaler

DATA   = Path(__file__).parent / "data"
GRAPHS = DATA / "graphs"

DEVICE = torch.device(
    "mps"  if torch.backends.mps.is_available() else
    "cuda" if torch.cuda.is_available() else
    "cpu"
)
print(f"Device: {DEVICE}")

torch.manual_seed(0)
np.random.seed(0)

# ---------------------------------------------------------------------------
# Splits
# ---------------------------------------------------------------------------

summary = pd.read_parquet(GRAPHS / "_summary.parquet").sort_values("snapshot")
snaps = summary.snapshot.tolist()
TRAIN_END = "2024-04-22"
CAL_END   = "2024-05-27"

train_snaps = [s for s in snaps if s <= TRAIN_END]
cal_snaps   = [s for s in snaps if TRAIN_END < s <= CAL_END]
test_snaps  = [s for s in snaps if s > CAL_END]
print(f"Snapshots: train={len(train_snaps)}, cal={len(cal_snaps)}, test={len(test_snaps)}")

# ---------------------------------------------------------------------------
# Features
# ---------------------------------------------------------------------------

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

# Weekly baseline predictions
_base = pd.read_parquet(DATA / "baseline_predictions.parquet")
_base["snapshot"] = pd.to_datetime(_base["date"]).dt.to_period("W-MON").dt.start_time
weekly_base = (
    _base.groupby(["cusip", "snapshot"], as_index=False)
         .agg(ridge_pred=("ridge_pred", "mean"), xgb_pred=("xgb_pred", "mean"))
)
weekly_base["snapshot"] = pd.to_datetime(weekly_base["snapshot"])

# ---------------------------------------------------------------------------
# Data helpers
# ---------------------------------------------------------------------------

def build_X(nodes, numeric_cols, fill, scaler):
    num = nodes[numeric_cols].fillna(fill).values
    sec = np.zeros((len(nodes), len(SECTORS)), dtype=np.float32)
    nodes_sec = nodes.sector.fillna("Unknown").values
    for i, s in enumerate(SECTORS):
        sec[:, i] = (nodes_sec == s).astype(np.float32)
    return np.hstack([scaler.transform(num), sec]).astype(np.float32)


def fit_scaler(snap_list, numeric_cols):
    parts = []
    for s in snap_list:
        n = pd.read_parquet(GRAPHS / f"nodes_{pd.Timestamp(s).strftime('%Y-%m-%d')}.parquet")
        parts.append(n[numeric_cols])
    big = pd.concat(parts, ignore_index=True)
    fill = big.mean()
    return fill, StandardScaler().fit(big.fillna(fill).values)


def fit_meta_stats(snap_list, meta_col):
    """Compute mean/std of meta_col over training snapshots for standardization."""
    vals = []
    for s in snap_list:
        snap_ts = pd.Timestamp(s)
        sub = weekly_base.loc[weekly_base.snapshot == snap_ts, meta_col]
        vals.append(sub.dropna().values)
    arr = np.concatenate(vals)
    return float(arr.mean()), float(arr.std() + 1e-8)


def load_snapshot(snap, numeric_cols, fill, scaler, meta_col, meta_mean, meta_std):
    snap_str = pd.Timestamp(snap).strftime("%Y-%m-%d")
    nodes = pd.read_parquet(GRAPHS / f"nodes_{snap_str}.parquet")
    edges = pd.read_parquet(GRAPHS / f"edges_{snap_str}.parquet")

    snap_ts = pd.Timestamp(snap)
    sub = weekly_base.loc[weekly_base.snapshot == snap_ts, ["cusip", meta_col]]
    nodes = nodes.merge(sub, on="cusip", how="left")
    meta_raw = nodes[meta_col].fillna(0).values.astype(np.float32)
    meta_scaled = (meta_raw - meta_mean) / meta_std

    X = build_X(nodes, numeric_cols, fill, scaler)
    y = nodes[TARGET].values.astype(np.float32)

    src, dst = edges.src.values, edges.dst.values
    edge_index = np.stack([np.concatenate([src, dst]), np.concatenate([dst, src])])
    edge_weight = np.concatenate([edges.weight.values, edges.weight.values]).astype(np.float32)

    data = Data(
        x=torch.from_numpy(X),
        y=torch.from_numpy(y),
        edge_index=torch.from_numpy(edge_index).long(),
        edge_weight=torch.from_numpy(edge_weight),
    )
    return data, nodes.cusip.values, torch.from_numpy(meta_scaled)

# ---------------------------------------------------------------------------
# Model — late fusion: base_pred enters AFTER graph conv at the head
# ---------------------------------------------------------------------------

class BondGNNLateFusion(torch.nn.Module):
    def __init__(self, in_dim, hidden_dim=128, dropout=0.2):
        super().__init__()
        self.conv1 = GraphConv(in_dim, hidden_dim)
        self.norm1 = torch.nn.LayerNorm(hidden_dim)
        self.conv2 = GraphConv(hidden_dim, hidden_dim)
        self.norm2 = torch.nn.LayerNorm(hidden_dim)
        self.skip  = torch.nn.Linear(in_dim, 1)
        self.head  = torch.nn.Linear(hidden_dim + 1, 1)  # +1 for fused base_pred
        self.dropout = dropout

    def forward(self, x, edge_index, edge_weight, meta):
        h = F.relu(self.norm1(self.conv1(x, edge_index, edge_weight)))
        h = F.dropout(h, p=self.dropout, training=self.training)
        h = F.relu(self.norm2(self.conv2(h, edge_index, edge_weight)))
        h_fused = torch.cat([h, meta.unsqueeze(-1)], dim=-1)
        return (self.head(h_fused) + self.skip(x)).squeeze(-1)

# ---------------------------------------------------------------------------
# Train
# ---------------------------------------------------------------------------

def train_one(label, meta_col, n_epochs=75, lr=5e-4, weight_decay=1e-4):
    print(f"\n=== GNN opt2 ({label}) ===")
    fill, scaler = fit_scaler(train_snaps, NUMERIC_WITHLAG)
    meta_mean, meta_std = fit_meta_stats(train_snaps, meta_col)
    in_dim = len(NUMERIC_WITHLAG) + len(SECTORS)
    print(f"  in_dim = {in_dim}, meta_col = {meta_col}")

    cache = {}
    for s in snaps:
        d, cusips, meta = load_snapshot(s, NUMERIC_WITHLAG, fill, scaler,
                                        meta_col, meta_mean, meta_std)
        cache[s] = (d.to(DEVICE), cusips, meta.to(DEVICE))

    model = BondGNNLateFusion(in_dim).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    best_cal, best_state, patience, bad = float("inf"), None, 8, 0

    for epoch in range(1, n_epochs + 1):
        model.train()
        train_loss = 0.0
        np.random.shuffle(train_snaps)
        for s in train_snaps:
            d, _, meta = cache[s]
            opt.zero_grad()
            pred = model(d.x, d.edge_index, d.edge_weight, meta)
            loss = F.mse_loss(pred, d.y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            opt.step()
            train_loss += loss.item()
        train_rmse = np.sqrt(train_loss / len(train_snaps))

        model.eval()
        cal_sse, cal_n = 0.0, 0
        with torch.no_grad():
            for s in cal_snaps:
                d, _, meta = cache[s]
                pred = model(d.x, d.edge_index, d.edge_weight, meta)
                cal_sse += float(((pred - d.y) ** 2).sum())
                cal_n += d.y.numel()
        cal_rmse = float(np.sqrt(cal_sse / cal_n))

        if epoch % 5 == 0 or epoch == 1:
            print(f"  epoch {epoch:3d}  train_rmse={train_rmse:6.2f}   cal_rmse={cal_rmse:6.2f}")

        if cal_rmse < best_cal - 1e-3:
            best_cal = cal_rmse
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
            if bad >= patience:
                print(f"  early stop at epoch {epoch} (best cal_rmse={best_cal:.2f})")
                break

    model.load_state_dict(best_state)
    model.eval()

    rows = []
    with torch.no_grad():
        for s in snaps:
            d, cusips, meta = cache[s]
            pred = model(d.x, d.edge_index, d.edge_weight, meta).cpu().numpy()
            split = "train" if s <= TRAIN_END else ("cal" if s <= CAL_END else "test")
            for c, p, yt in zip(cusips, pred, d.y.cpu().numpy()):
                rows.append((c, s, split, float(yt), float(p)))

    df = pd.DataFrame(rows, columns=["cusip", "snapshot", "split",
                                     "residual_true", f"pred_{label}"])
    for sp in ["train", "cal", "test"]:
        sub = df[df.split == sp]
        rmse = float(np.sqrt(((sub[f"pred_{label}"] - sub.residual_true) ** 2).mean()))
        mae  = float((sub[f"pred_{label}"] - sub.residual_true).abs().mean())
        ss_res = ((sub.residual_true - sub[f"pred_{label}"]) ** 2).sum()
        ss_tot = ((sub.residual_true - sub.residual_true.mean()) ** 2).sum()
        r2 = 1 - ss_res / ss_tot
        print(f"  {sp:5s}  RMSE={rmse:6.2f} bps   MAE={mae:6.2f} bps   R²={r2:+.4f}")
    return df


df_ridge = train_one("ridge_gnn_opt2", "ridge_pred")
df_xgb   = train_one("xgb_gnn_opt2",  "xgb_pred")

out = df_ridge.merge(df_xgb[["cusip", "snapshot", "pred_xgb_gnn_opt2"]],
                     on=["cusip", "snapshot"], how="outer")
out.to_parquet(DATA / "gnn_opt2_predictions.parquet")
print(f"\nSaved {len(out):,} predictions to data/gnn_opt2_predictions.parquet")
