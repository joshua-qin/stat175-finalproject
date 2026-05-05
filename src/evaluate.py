from pathlib import Path
import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parent.parent / "data"

baselines = pd.read_parquet(DATA / "baseline_predictions.parquet")
gnn       = pd.read_parquet(DATA / "gnn_predictions.parquet")
print(f"loaded {len(baselines):,} daily baseline preds, {len(gnn):,} weekly gnn preds")


baselines["date"] = pd.to_datetime(baselines.date)
baselines["snapshot"] = baselines.date.dt.to_period("W-MON").dt.start_time

weekly_base = (baselines.groupby(["cusip", "snapshot"], as_index=False)
                        .agg(residual_true  = ("residual_true",  "mean"),
                             ridge_pred     = ("ridge_pred",     "mean"),
                             xgb_pred       = ("xgb_pred",       "mean")))


TRAIN_END = pd.Timestamp("2024-04-22")
CAL_END   = pd.Timestamp("2024-05-27")
weekly_base["split"] = np.where(
    weekly_base.snapshot <= TRAIN_END, "train",
    np.where(weekly_base.snapshot <= CAL_END, "cal", "test"),
)


gnn["snapshot"] = pd.to_datetime(gnn.snapshot)
gnn_keep = gnn[["cusip", "snapshot", "gnn_pred", "ridge_gnn_pred",
                 "xgb_gnn_pred", "residual_true"]] \
              .rename(columns={"residual_true": "residual_true_gnn"})

merged = weekly_base.merge(gnn_keep, on=["cusip", "snapshot"], how="inner")

diff = (merged.residual_true - merged.residual_true_gnn).abs().mean()
print(f"target alignment check: mean abs diff = {diff:.4f} bps")
merged = merged.drop(columns=["residual_true_gnn"])
print(f"merged: {len(merged):,} (cusip, week) obs")
print(merged.groupby("split").size().rename("n").to_string())


def metrics(y_true, y_pred, label):
    mask = y_true.notna() & y_pred.notna()
    yt, yp = y_true[mask].values, y_pred[mask].values
    rmse = float(np.sqrt(((yp - yt) ** 2).mean()))
    mae  = float(np.abs(yp - yt).mean())
    ss_res = ((yt - yp) ** 2).sum()
    ss_tot = ((yt - yt.mean()) ** 2).sum()
    r2 = float(1 - ss_res / ss_tot) if ss_tot > 0 else float("nan")
    print(f"  {label:30s}  RMSE={rmse:6.2f}  MAE={mae:6.2f}  R2={r2:+.4f}")
    return {"model": label, "rmse": rmse, "mae": mae, "r2": r2}


for split in ["train", "cal", "test"]:
    sub = merged[merged.split == split]
    print(f"\n{split} ({len(sub):,} obs)")
    pz_rmse = float(np.sqrt((sub.residual_true ** 2).mean()))
    print(f"  {'predict_zero':30s}  RMSE={pz_rmse:6.2f}")
    metrics(sub.residual_true, sub.ridge_pred,     "ridge")
    metrics(sub.residual_true, sub.xgb_pred,       "xgboost")
    metrics(sub.residual_true, sub.gnn_pred,       "gnn")
    metrics(sub.residual_true, sub.ridge_gnn_pred, "ridge + gnn")
    metrics(sub.residual_true, sub.xgb_gnn_pred,   "xgboost + gnn")


merged.to_parquet(DATA / "all_weekly_predictions.parquet")
print(f"\nwrote {len(merged):,} rows to all_weekly_predictions.parquet")
