from pathlib import Path
import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parent.parent / "data"

preds = pd.read_parquet(DATA / "all_weekly_predictions.parquet")
print(f"loaded {len(preds):,} weekly obs")
print(preds.groupby("split").size().rename("n").to_string())


def optimal_alpha(y, A, B):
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
    print(f"  {label:30s}  RMSE={rmse:6.2f}  MAE={mae:6.2f}  R2={r2:+.4f}")
    return rmse, mae, r2


cal  = preds[preds.split == "cal"]
test = preds[preds.split == "test"]

alpha_ridge = optimal_alpha(
    cal.residual_true.values,
    cal.ridge_pred.values,
    cal.gnn_pred.values,
)
print(f"\nalpha (ridge blend, fit on cal): {alpha_ridge:.4f}")

alpha_xgb = optimal_alpha(
    cal.residual_true.values,
    cal.xgb_pred.values,
    cal.gnn_pred.values,
)
print(f"alpha (xgb blend, fit on cal):   {alpha_xgb:.4f}")

preds = preds.copy()
preds["ridge_gnn_opt3"] = alpha_ridge * preds.ridge_pred + (1 - alpha_ridge) * preds.gnn_pred
preds["xgb_gnn_opt3"]   = alpha_xgb   * preds.xgb_pred  + (1 - alpha_xgb)   * preds.gnn_pred

for split in ["train", "cal", "test"]:
    sub = preds[preds.split == split]
    y   = sub.residual_true.values
    print(f"\n{split} ({len(sub):,} obs)")
    pz_rmse = float(np.sqrt((y ** 2).mean()))
    print(f"  {'predict_zero':30s}  RMSE={pz_rmse:6.2f}")
    metrics(y, sub.ridge_pred.values,     "ridge")
    metrics(y, sub.xgb_pred.values,       "xgboost")
    metrics(y, sub.gnn_pred.values,       "gnn")
    metrics(y, sub.ridge_gnn_opt3.values, "ridge + gnn (blend)")
    metrics(y, sub.xgb_gnn_opt3.values,   "xgboost + gnn (blend)")

preds.to_parquet(DATA / "opt3_predictions.parquet")
print(f"\nwrote blend predictions to opt3_predictions.parquet")
