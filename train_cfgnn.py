"""
Phase 5b: CF-GNN regression analog (locally adaptive split conformal with
GNN-learned heteroscedastic width).

Method
------
Train a GNN with two heads on weekly snapshot graphs:
  - mu(x)        : mean prediction (residual or residual-correction)
  - log_sigma(x) : log of the heteroscedastic width
Loss: Gaussian NLL = 0.5 * (y - mu)^2 / sigma^2 + log(sigma)

After training, normalize cal-set residuals by sigma:
  s_i = |y_i - mu_i| / sigma_i
Compute (1-alpha) finite-sample-corrected quantile q on cal scores.
Test interval: [mu(x) - q * sigma(x), mu(x) + q * sigma(x)].

Faithful to Huang et al. (NeurIPS 2023) for regression: their topology-aware
correction model is a GNN that adjusts prediction sets; for regression the
natural form is GNN-learned width sigma(x). Coverage is preserved exactly by
the post-hoc SCP step.

Two flavors trained:
  ridge_correction : mu = ridge_pred + g_theta(x); sigma also from GNN
  xgb_correction   : mu = xgb_pred   + g_theta(x); sigma also from GNN

Inputs:
  data/graphs/                   weekly snapshots
  data/baseline_predictions.parquet  for ridge/xgb base predictions

Outputs:
  data/cfgnn_intervals.parquet   (cusip, snapshot, split, lo, hi, mu, sigma)
"""

from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch_geometric.nn import GraphConv, SAGEConv
from torch_geometric.data import Data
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
# 1. Splits + features (matches train_gnn.py)
# ---------------------------------------------------------------------------

summary = pd.read_parquet(GRAPHS / "_summary.parquet").sort_values("snapshot")
snaps = summary.snapshot.tolist()
train_snaps = [s for s in snaps if s <= TRAIN_END]
cal_snaps   = [s for s in snaps if TRAIN_END < s <= CAL_END]
test_snaps  = [s for s in snaps if s > CAL_END]
print(f"Snapshots: train={len(train_snaps)} cal={len(cal_snaps)} test={len(test_snaps)}")

NUMERIC = [
    "years_to_mat", "coupon", "rating_num",
    "ret_5d", "ret_30d", "vol_30d", "log_mcap", "log_vol",
    "vix", "ig_oas", "hy_oas", "tsy_slope",
    "benchmark", "spread_lag1", "residual_lag1",
]
SECTORS = ["Manufacturing", "Finance", "TransportUtilComm", "Services",
           "Mining/Construction", "Unknown", "Trade", "PublicAdmin",
           "Agriculture"]

_base = pd.read_parquet(DATA / "baseline_predictions.parquet")
_base["snapshot"] = pd.to_datetime(_base["date"]).dt.to_period("W-MON").dt.start_time
weekly_base = (_base.groupby(["cusip", "snapshot"], as_index=False)
                    .agg(ridge_pred=("ridge_pred", "mean"),
                         xgb_pred  =("xgb_pred",   "mean")))
weekly_base["snapshot"] = pd.to_datetime(weekly_base["snapshot"])


def fit_scaler(snap_list):
    parts = []
    for s in snap_list:
        n = pd.read_parquet(GRAPHS / f"nodes_{pd.Timestamp(s).strftime('%Y-%m-%d')}.parquet")
        parts.append(n[NUMERIC])
    big = pd.concat(parts, ignore_index=True)
    fill = big.mean()
    scaler = StandardScaler().fit(big.fillna(fill).values)
    return fill, scaler


def build_X(nodes, fill, scaler):
    num = nodes[NUMERIC].fillna(fill).values
    sec = np.zeros((len(nodes), len(SECTORS)), dtype=np.float32)
    nodes_sec = nodes.sector.fillna("Unknown").values
    for i, s in enumerate(SECTORS):
        sec[:, i] = (nodes_sec == s).astype(np.float32)
    return np.hstack([scaler.transform(num), sec]).astype(np.float32)


def load_snap(snap, fill, scaler, base_col):
    snap_str = pd.Timestamp(snap).strftime("%Y-%m-%d")
    nodes = pd.read_parquet(GRAPHS / f"nodes_{snap_str}.parquet")
    edges = pd.read_parquet(GRAPHS / f"edges_{snap_str}.parquet")

    snap_ts = pd.Timestamp(snap)
    sub = weekly_base.loc[weekly_base.snapshot == snap_ts, ["cusip", base_col]]
    nodes = nodes.merge(sub, on="cusip", how="left")
    base_pred = nodes[base_col].fillna(0).values.astype(np.float32)

    X = build_X(nodes, fill, scaler)
    y_true = nodes["residual"].values.astype(np.float32)
    y_corr = y_true - base_pred  # GNN target

    src = edges.src.values; dst = edges.dst.values
    edge_index = np.stack([np.concatenate([src, dst]), np.concatenate([dst, src])])
    edge_weight = np.concatenate([edges.weight.values, edges.weight.values]).astype(np.float32)

    data = Data(x=torch.from_numpy(X), y=torch.from_numpy(y_corr),
                edge_index=torch.from_numpy(edge_index).long(),
                edge_weight=torch.from_numpy(edge_weight))
    return data, nodes.cusip.values, y_true, base_pred


# ---------------------------------------------------------------------------
# 2. CF-GNN model: shared trunk, two heads (mu, log_sigma)
# ---------------------------------------------------------------------------

class CFGNN(torch.nn.Module):
    def __init__(self, in_dim, hidden=128, dropout=0.2):
        super().__init__()
        self.conv1 = GraphConv(in_dim, hidden)
        self.norm1 = torch.nn.LayerNorm(hidden)
        self.conv2 = GraphConv(hidden, hidden)
        self.norm2 = torch.nn.LayerNorm(hidden)
        self.skip  = torch.nn.Linear(in_dim, 1)
        self.head_mu  = torch.nn.Linear(hidden, 1)
        self.head_log_sigma = torch.nn.Linear(hidden, 1)
        self.dropout = dropout

    def forward(self, x, edge_index, edge_weight):
        h = F.relu(self.norm1(self.conv1(x, edge_index, edge_weight)))
        h = F.dropout(h, p=self.dropout, training=self.training)
        h = F.relu(self.norm2(self.conv2(h, edge_index, edge_weight)))
        mu = self.head_mu(h).squeeze(-1) + self.skip(x).squeeze(-1)
        # Clamp log-sigma so sigma never collapses or explodes
        log_sigma = self.head_log_sigma(h).squeeze(-1).clamp(-2.0, 5.0)
        return mu, log_sigma


def gaussian_nll(mu, log_sigma, y):
    inv_var = torch.exp(-2.0 * log_sigma)
    return (0.5 * inv_var * (y - mu) ** 2 + log_sigma).mean()


# ---------------------------------------------------------------------------
# 3. Train + conformalize
# ---------------------------------------------------------------------------

def train_cfgnn(label, base_col, n_epochs=75, lr=5e-4, weight_decay=1e-4):
    print(f"\n=== CF-GNN ({label}) ===")
    fill, scaler = fit_scaler(train_snaps)
    in_dim = len(NUMERIC) + len(SECTORS)

    cache = {}
    for s in snaps:
        cache[s] = load_snap(s, fill, scaler, base_col)
    # cache[s] = (data, cusips, y_true, base_pred)

    model = CFGNN(in_dim).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    best_cal_nll = float("inf")
    best_state = None
    bad = 0; patience = 8

    for epoch in range(1, n_epochs + 1):
        model.train()
        np.random.shuffle(train_snaps)
        for s in train_snaps:
            d = cache[s][0].to(DEVICE)
            opt.zero_grad()
            mu, ls = model(d.x, d.edge_index, d.edge_weight)
            loss = gaussian_nll(mu, ls, d.y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        # cal NLL for early stopping
        model.eval()
        cal_nll = 0.0; cal_n = 0
        with torch.no_grad():
            for s in cal_snaps:
                d = cache[s][0].to(DEVICE)
                mu, ls = model(d.x, d.edge_index, d.edge_weight)
                cal_nll += float(gaussian_nll(mu, ls, d.y)) * d.y.numel()
                cal_n   += int(d.y.numel())
        cal_nll /= cal_n

        if epoch % 5 == 0 or epoch == 1:
            print(f"  epoch {epoch:3d}  cal_nll={cal_nll:.4f}")

        if cal_nll < best_cal_nll - 1e-4:
            best_cal_nll = cal_nll
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
            if bad >= patience:
                print(f"  early stop at epoch {epoch} (best cal_nll={best_cal_nll:.4f})")
                break

    model.load_state_dict(best_state); model.eval()

    # Inference: collect mu, sigma, y_true, base_pred for every (cusip, snap)
    rows = []
    with torch.no_grad():
        for s in snaps:
            d, cusips, y_true, base_pred = cache[s]
            d = d.to(DEVICE)
            mu, ls = model(d.x, d.edge_index, d.edge_weight)
            mu = mu.cpu().numpy()
            sigma = np.exp(ls.cpu().numpy())
            mu_total = mu + base_pred
            split = ("train" if s <= TRAIN_END
                     else "cal" if s <= CAL_END else "test")
            for c, m, sg, yt in zip(cusips, mu_total, sigma, y_true):
                rows.append((c, s, split, float(yt), float(m), float(sg)))

    df = pd.DataFrame(rows, columns=["cusip", "snapshot", "split",
                                     "residual_true", "mu", "sigma"])

    # ---- locally-adaptive split conformal ----
    cal = df[df.split == "cal"]
    test = df[df.split == "test"]
    s_cal = (cal["residual_true"] - cal["mu"]).abs() / cal["sigma"].clip(lower=1e-6)
    n = len(s_cal)
    q_level = min(np.ceil((n + 1) * (1 - ALPHA)) / n, 1.0)
    q = float(np.quantile(s_cal.values, q_level, method="higher"))
    print(f"  cal scores: n={n}, q_hat={q:.3f}")

    test = test.assign(
        lo = test["mu"] - q * test["sigma"],
        hi = test["mu"] + q * test["sigma"],
    )
    cov = float(((test["residual_true"] >= test["lo"]) &
                 (test["residual_true"] <= test["hi"])).mean())
    med_w = float((test["hi"] - test["lo"]).median())
    mean_w = float((test["hi"] - test["lo"]).mean())
    print(f"  TEST coverage={cov:.4f}  median_width={med_w:.2f} bps  "
          f"mean_width={mean_w:.2f} bps")

    df_out = df.copy()
    df_out["q_hat"] = q
    df_out["lo"] = df_out["mu"] - q * df_out["sigma"]
    df_out["hi"] = df_out["mu"] + q * df_out["sigma"]
    df_out["method"] = f"cfgnn_{label}"
    return df_out, {"method": f"cfgnn_{label}",
                    "coverage": cov, "median_width": med_w,
                    "mean_width": mean_w, "q_hat": q}


df_ridge, m_ridge = train_cfgnn("ridge_corr", "ridge_pred")
df_xgb,   m_xgb   = train_cfgnn("xgb_corr",   "xgb_pred")

# ---------------------------------------------------------------------------
# 4. Save
# ---------------------------------------------------------------------------

out = pd.concat([df_ridge, df_xgb], ignore_index=True)
out.to_parquet(DATA / "cfgnn_intervals.parquet", index=False)
results = pd.DataFrame([m_ridge, m_xgb])
print("\n=== CF-GNN summary (alpha=0.10) ===")
print(results.to_string(index=False))
results.to_parquet(DATA / "cfgnn_results.parquet", index=False)
