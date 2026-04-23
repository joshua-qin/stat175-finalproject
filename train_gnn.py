"""
Phase 4: train GNN on weekly snapshot graphs.

Architecture: 2-layer GraphConv (uses edge weights), MSE loss on residuals.
Same time-based split as Phase 3.

Trains three flavors (all with lag):
  withlag          : standard GNN, predicts residual directly
  ridge_correction : GNN predicts (residual - ridge_pred); output = ridge_pred + correction
  xgb_correction   : GNN predicts (residual - xgb_pred);  output = xgb_pred  + correction

For the correction variants, ridge/xgb predictions are a hard-wired additive
term in the final output — they never pass through message passing and cannot
be corrupted by neighbor averaging. If the GNN learns nothing, correction → 0
and the output collapses to the base model, guaranteeing at least base-model
performance on train.

Outputs:
  data/gnn_predictions.parquet  (cusip, snapshot, split, residual_true,
                                  gnn_pred, ridge_gnn_pred, xgb_gnn_pred)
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
# 1. Splits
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
# 2. Feature setup
# ---------------------------------------------------------------------------

NUMERIC_WITHLAG = [
    "years_to_mat", "coupon", "rating_num",
    "ret_5d", "ret_30d", "vol_30d", "log_mcap", "log_vol",
    "vix", "ig_oas", "hy_oas", "tsy_slope",
    "benchmark",
    "spread_lag1", "residual_lag1",
]
SECTORS = ["Manufacturing", "Finance", "TransportUtilComm", "Services",
           "Mining/Construction", "Unknown", "Trade", "PublicAdmin",
           "Agriculture"]
TARGET = "residual"


# ---------------------------------------------------------------------------
# 2b. Weekly baseline predictions for correction targets
# ---------------------------------------------------------------------------

_base = pd.read_parquet(DATA / "baseline_predictions.parquet")
_base["snapshot"] = pd.to_datetime(_base["date"]).dt.to_period("W-MON").dt.start_time
weekly_base = (
    _base.groupby(["cusip", "snapshot"], as_index=False)
         .agg(ridge_pred=("ridge_pred", "mean"),
              xgb_pred  =("xgb_pred",   "mean"))
)
weekly_base["snapshot"] = pd.to_datetime(weekly_base["snapshot"])


# ---------------------------------------------------------------------------
# 3. Data loading helpers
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
        snap_str = pd.Timestamp(s).strftime("%Y-%m-%d")
        n = pd.read_parquet(GRAPHS / f"nodes_{snap_str}.parquet")
        parts.append(n[numeric_cols])
    big = pd.concat(parts, ignore_index=True)
    fill = big.mean()
    scaler = StandardScaler().fit(big.fillna(fill).values)
    return fill, scaler


def load_snapshot(snap, numeric_cols, fill, scaler, correction_col=None):
    """Load a weekly snapshot graph.

    If correction_col is given (e.g. 'ridge_pred'), the training target becomes
    (true_residual - base_pred) and the base_pred array is returned separately
    so the caller can add it back at inference time.
    """
    snap_str = pd.Timestamp(snap).strftime("%Y-%m-%d")
    nodes = pd.read_parquet(GRAPHS / f"nodes_{snap_str}.parquet")
    edges = pd.read_parquet(GRAPHS / f"edges_{snap_str}.parquet")

    base_pred = np.zeros(len(nodes), dtype=np.float32)
    if correction_col is not None:
        snap_ts = pd.Timestamp(snap)
        sub = weekly_base.loc[weekly_base.snapshot == snap_ts, ["cusip", correction_col]]
        nodes = nodes.merge(sub, on="cusip", how="left")
        base_pred = nodes[correction_col].fillna(0).values.astype(np.float32)

    X = build_X(nodes, numeric_cols, fill, scaler)
    y_true = nodes[TARGET].values.astype(np.float32)
    y_train = (y_true - base_pred) if correction_col is not None else y_true

    src = edges.src.values
    dst = edges.dst.values
    edge_index = np.stack([np.concatenate([src, dst]), np.concatenate([dst, src])])
    edge_weight = np.concatenate([edges.weight.values, edges.weight.values]).astype(np.float32)

    data = Data(
        x=torch.from_numpy(X),
        y=torch.from_numpy(y_train),
        edge_index=torch.from_numpy(edge_index).long(),
        edge_weight=torch.from_numpy(edge_weight),
    )
    return data, nodes.cusip.values, y_true, base_pred


# ---------------------------------------------------------------------------
# 4. Model
# ---------------------------------------------------------------------------

class BondGNN(torch.nn.Module):
    """2-layer GraphConv with LayerNorm + a linear skip connection."""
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
# 5. Train / eval one flavor
# ---------------------------------------------------------------------------

def train_one(label, numeric_cols, n_epochs=75, lr=5e-4, weight_decay=1e-4,
              correction_col=None):
    """Train one GNN variant.

    correction_col: if set, GNN predicts (residual - base_pred) and base_pred
                    is added back at inference so the reported metric is on
                    the original residual scale.
    """
    print(f"\n=== GNN ({label}) ===")
    fill, scaler = fit_scaler(train_snaps, numeric_cols)
    in_dim = len(numeric_cols) + len(SECTORS)
    print(f"  in_dim = {in_dim} ({len(numeric_cols)} numeric + {len(SECTORS)} sectors)")

    cache = {}
    for s in snaps:
        d, cusips, y_true, base_pred = load_snapshot(
            s, numeric_cols, fill, scaler, correction_col=correction_col)
        cache[s] = (d.to(DEVICE), cusips, y_true, base_pred)

    model = BondGNN(in_dim).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    best_cal = float("inf")
    best_state = None
    patience = 8
    bad = 0

    for epoch in range(1, n_epochs + 1):
        model.train()
        train_loss = 0.0
        np.random.shuffle(train_snaps)
        for s in train_snaps:
            d, _, _, _ = cache[s]
            opt.zero_grad()
            pred = model(d.x, d.edge_index, d.edge_weight)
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
                d, _, y_true, base_pred = cache[s]
                correction = model(d.x, d.edge_index, d.edge_weight).cpu().numpy()
                final_pred = correction + base_pred
                cal_sse += float(((final_pred - y_true) ** 2).sum())
                cal_n   += len(y_true)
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
            d, cusips, y_true, base_pred = cache[s]
            correction = model(d.x, d.edge_index, d.edge_weight).cpu().numpy()
            final_pred = correction + base_pred
            split = ("train" if s <= TRAIN_END
                     else "cal" if s <= CAL_END
                     else "test")
            for c, p, yt in zip(cusips, final_pred, y_true):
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


# ---------------------------------------------------------------------------
# 6. Run all three flavors and merge
# ---------------------------------------------------------------------------

df_gnn       = train_one("withlag",         NUMERIC_WITHLAG)
df_ridge_gnn = train_one("ridge_gnn",       NUMERIC_WITHLAG, correction_col="ridge_pred")
df_xgb_gnn   = train_one("xgb_gnn",        NUMERIC_WITHLAG, correction_col="xgb_pred")

out = (df_gnn
       .merge(df_ridge_gnn[["cusip", "snapshot", "pred_ridge_gnn"]],
              on=["cusip", "snapshot"], how="outer")
       .merge(df_xgb_gnn[["cusip", "snapshot", "pred_xgb_gnn"]],
              on=["cusip", "snapshot"], how="outer"))

out = out.rename(columns={"pred_withlag":   "gnn_pred",
                           "pred_ridge_gnn": "ridge_gnn_pred",
                           "pred_xgb_gnn":   "xgb_gnn_pred"})

out.to_parquet(DATA / "gnn_predictions.parquet")
print(f"\nSaved {len(out):,} predictions to data/gnn_predictions.parquet")
