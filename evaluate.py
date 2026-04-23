"""
Phase 4 evaluation: fair comparison of all models at weekly granularity.

The baselines (Phase 3) train and predict on DAILY observations.
The GNN (Phase 4) trains and predicts on WEEKLY snapshot graphs.

To compare them honestly, this script aggregates the daily baseline
predictions up to weekly (mean per cusip per Monday-week) and merges them
with the GNN's weekly predictions. Then computes RMSE/MAE/R² for every
model on the SAME (cusip, week) targets.

Models reported:
  ridge, xgboost, gnn, ridge+gnn, xgboost+gnn  (all with lag features)

Outputs:
  data/all_weekly_predictions.parquet  (input for Phase 5 conformal)
"""

from pathlib import Path
import numpy as np
import pandas as pd

DATA = Path(__file__).parent / "data"

baselines = pd.read_parquet(DATA / "baseline_predictions.parquet")
gnn       = pd.read_parquet(DATA / "gnn_predictions.parquet")
print(f"Loaded {len(baselines):,} daily baseline preds, {len(gnn):,} weekly GNN preds")


# ---------------------------------------------------------------------------
# 1. Aggregate baseline daily predictions to weekly
# ---------------------------------------------------------------------------

baselines["date"] = pd.to_datetime(baselines.date)
baselines["snapshot"] = baselines.date.dt.to_period("W-MON").dt.start_time

weekly_base = (baselines.groupby(["cusip", "snapshot"], as_index=False)
                        .agg(residual_true  = ("residual_true",  "mean"),
                             ridge_pred     = ("ridge_pred",     "mean"),
                             xgb_pred       = ("xgb_pred",       "mean")))


# ---------------------------------------------------------------------------
# 2. Snapshot-level split assignment
# ---------------------------------------------------------------------------

TRAIN_END = pd.Timestamp("2024-04-22")
CAL_END   = pd.Timestamp("2024-05-27")
weekly_base["split"] = np.where(
    weekly_base.snapshot <= TRAIN_END, "train",
    np.where(weekly_base.snapshot <= CAL_END, "cal", "test"),
)


# ---------------------------------------------------------------------------
# 3. Merge with GNN predictions on (cusip, snapshot)
# ---------------------------------------------------------------------------

gnn["snapshot"] = pd.to_datetime(gnn.snapshot)
gnn_keep = gnn[["cusip", "snapshot", "gnn_pred", "ridge_gnn_pred",
                 "xgb_gnn_pred", "residual_true"]] \
              .rename(columns={"residual_true": "residual_true_gnn"})

merged = weekly_base.merge(gnn_keep, on=["cusip", "snapshot"], how="inner")

diff = (merged.residual_true - merged.residual_true_gnn).abs().mean()
print(f"\nSanity check: mean |residual_true(baseline-agg) - residual_true(gnn)| = {diff:.4f} bps")
if diff > 0.5:
    print("  WARNING: targets disagree by more than 0.5 bps — check aggregation logic")
merged = merged.drop(columns=["residual_true_gnn"])
print(f"Merged: {len(merged):,} (cusip, week) observations")
print(merged.groupby("split").size().rename("n_obs").to_string())


# ---------------------------------------------------------------------------
# 4. Metrics for each model on each split
# ---------------------------------------------------------------------------

def metrics(y_true, y_pred, label):
    mask = y_true.notna() & y_pred.notna()
    yt, yp = y_true[mask].values, y_pred[mask].values
    rmse = float(np.sqrt(((yp - yt) ** 2).mean()))
    mae  = float(np.abs(yp - yt).mean())
    ss_res = ((yt - yp) ** 2).sum()
    ss_tot = ((yt - yt.mean()) ** 2).sum()
    r2 = float(1 - ss_res / ss_tot) if ss_tot > 0 else float("nan")
    print(f"  {label:30s}  RMSE={rmse:6.2f} bps   MAE={mae:6.2f} bps   R²={r2:+.4f}")
    return {"model": label, "rmse": rmse, "mae": mae, "r2": r2}


for split in ["train", "cal", "test"]:
    sub = merged[merged.split == split]
    print(f"\n=== Weekly comparison: {split.upper()} ({len(sub):,} obs) ===")
    pz_rmse = float(np.sqrt((sub.residual_true ** 2).mean()))
    print(f"  {'predict_zero (floor)':30s}  RMSE={pz_rmse:6.2f} bps")
    metrics(sub.residual_true, sub.ridge_pred,     "ridge      (with lag)")
    metrics(sub.residual_true, sub.xgb_pred,       "xgboost    (with lag)")
    metrics(sub.residual_true, sub.gnn_pred,       "gnn        (with lag)")
    metrics(sub.residual_true, sub.ridge_gnn_pred, "ridge + gnn")
    metrics(sub.residual_true, sub.xgb_gnn_pred,   "xgboost + gnn")


# ---------------------------------------------------------------------------
# 5. Save merged predictions for Phase 5 (conformal)
# ---------------------------------------------------------------------------

merged.to_parquet(DATA / "all_weekly_predictions.parquet")
print(f"\nSaved {len(merged):,} weekly predictions to data/all_weekly_predictions.parquet")
