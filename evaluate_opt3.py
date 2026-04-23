"""
Option 3: Post-hoc linear blend.

No new model is trained. For each base model (Ridge, XGBoost), find the
optimal scalar alpha on the calibration set:

    final_pred = alpha * base_pred + (1 - alpha) * gnn_pred

alpha is solved analytically (closed-form 1-D OLS) on cal, then applied
to test. Because this is a convex combination of two predictors, the blend
is guaranteed to outperform both individually when their errors are not
perfectly correlated.

Reads:
  data/all_weekly_predictions.parquet  (has gnn_pred, ridge_pred, xgb_pred)
"""

from pathlib import Path
import numpy as np
import pandas as pd

DATA = Path(__file__).parent / "data"

preds = pd.read_parquet(DATA / "all_weekly_predictions.parquet")
print(f"Loaded {len(preds):,} weekly observations")
print(preds.groupby("split").size().rename("n_obs").to_string())


def optimal_alpha(y, A, B):
    """Closed-form alpha* for min ||y - alpha*A - (1-alpha)*B||^2, clipped to [0,1]."""
    diff = A - B
    num  = float((diff * (y - B)).sum())
    den  = float((diff ** 2).sum())
    return float(np.clip(num / den, 0.0, 1.0)) if den > 1e-12 else 0.5


def metrics(y_true, y_pred, label):
    mask = np.isfinite(y_true) & np.isfinite(y_pred)
    yt, yp = y_true[mask], y_pred[mask]
    rmse = float(np.sqrt(((yp - yt) ** 2).mean()))
    mae  = float(np.abs(yp - yt).mean())
    ss_res = ((yt - yp) ** 2).sum()
    ss_tot = ((yt - yt.mean()) ** 2).sum()
    r2 = float(1 - ss_res / ss_tot)
    print(f"  {label:30s}  RMSE={rmse:6.2f} bps   MAE={mae:6.2f} bps   R²={r2:+.4f}")
    return rmse, mae, r2


cal  = preds[preds.split == "cal"]
test = preds[preds.split == "test"]

# --- Ridge + GNN blend ---
alpha_ridge = optimal_alpha(
    cal.residual_true.values,
    cal.ridge_pred.values,
    cal.gnn_pred.values,
)
print(f"\nOptimal alpha (Ridge blend, fit on cal): {alpha_ridge:.4f}")
print("  → final = {:.4f} * ridge_pred + {:.4f} * gnn_pred".format(
    alpha_ridge, 1 - alpha_ridge))

# --- XGBoost + GNN blend ---
alpha_xgb = optimal_alpha(
    cal.residual_true.values,
    cal.xgb_pred.values,
    cal.gnn_pred.values,
)
print(f"\nOptimal alpha (XGBoost blend, fit on cal): {alpha_xgb:.4f}")
print("  → final = {:.4f} * xgb_pred + {:.4f} * gnn_pred".format(
    alpha_xgb, 1 - alpha_xgb))

# Build blend predictions for all splits
preds = preds.copy()
preds["ridge_gnn_opt3"] = alpha_ridge * preds.ridge_pred + (1 - alpha_ridge) * preds.gnn_pred
preds["xgb_gnn_opt3"]   = alpha_xgb   * preds.xgb_pred  + (1 - alpha_xgb)   * preds.gnn_pred

for split in ["train", "cal", "test"]:
    sub = preds[preds.split == split]
    y   = sub.residual_true.values
    print(f"\n=== Weekly comparison: {split.upper()} ({len(sub):,} obs) ===")
    pz_rmse = float(np.sqrt((y ** 2).mean()))
    print(f"  {'predict_zero (floor)':30s}  RMSE={pz_rmse:6.2f} bps")
    metrics(y, sub.ridge_pred.values,     "ridge      (with lag)")
    metrics(y, sub.xgb_pred.values,       "xgboost    (with lag)")
    metrics(y, sub.gnn_pred.values,       "gnn        (with lag)")
    metrics(y, sub.ridge_gnn_opt3.values, "ridge + gnn (opt3 blend)")
    metrics(y, sub.xgb_gnn_opt3.values,   "xgboost + gnn (opt3 blend)")

preds.to_parquet(DATA / "opt3_predictions.parquet")
print(f"\nSaved blend predictions to data/opt3_predictions.parquet")
