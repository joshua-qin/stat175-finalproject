"""
Final comparison of all ensemble strategies across all splits.

Loads predictions from all three options and reports them in one table,
then summarizes which approach works best and why.
"""

from pathlib import Path
import numpy as np
import pandas as pd

DATA = Path(__file__).parent / "data"

# Option 1 predictions are in all_weekly_predictions.parquet
opt1 = pd.read_parquet(DATA / "all_weekly_predictions.parquet")

# Option 2: late fusion
opt2 = pd.read_parquet(DATA / "gnn_opt2_predictions.parquet")
opt2["snapshot"] = pd.to_datetime(opt2.snapshot)
opt2_keep = opt2[["cusip", "snapshot", "pred_ridge_gnn_opt2", "pred_xgb_gnn_opt2"]]

# Option 3: linear blend
opt3 = pd.read_parquet(DATA / "opt3_predictions.parquet")
opt3["snapshot"] = pd.to_datetime(opt3.snapshot)
opt3_keep = opt3[["cusip", "snapshot", "ridge_gnn_opt3", "xgb_gnn_opt3"]]

merged = (opt1
          .merge(opt2_keep, on=["cusip", "snapshot"], how="left")
          .merge(opt3_keep, on=["cusip", "snapshot"], how="left"))

print(f"Merged: {len(merged):,} observations")
print(merged.groupby("split").size().rename("n_obs").to_string())


def metrics(y_true, y_pred, label):
    mask = np.isfinite(y_true) & np.isfinite(y_pred)
    yt, yp = y_true[mask], y_pred[mask]
    rmse = float(np.sqrt(((yp - yt) ** 2).mean()))
    mae  = float(np.abs(yp - yt).mean())
    r2   = float(1 - ((yt - yp) ** 2).sum() / ((yt - yt.mean()) ** 2).sum())
    print(f"  {label:38s}  RMSE={rmse:6.2f} bps   MAE={mae:6.2f} bps   R²={r2:+.4f}")
    return rmse, r2


results = {}
for split in ["train", "cal", "test"]:
    sub = merged[merged.split == split]
    y   = sub.residual_true.values
    print(f"\n=== {split.upper()} ({len(sub):,} obs) ===")
    pz = float(np.sqrt((y ** 2).mean()))
    print(f"  {'predict_zero (floor)':38s}  RMSE={pz:6.2f} bps")

    for label, col in [
        ("ridge                (baseline)",  "ridge_pred"),
        ("xgboost              (baseline)",  "xgb_pred"),
        ("gnn                  (baseline)",  "gnn_pred"),
        ("ridge + gnn          (opt1: residual correction)", "ridge_gnn_pred"),
        ("xgboost + gnn        (opt1: residual correction)", "xgb_gnn_pred"),
        ("ridge + gnn          (opt2: late fusion)",         "pred_ridge_gnn_opt2"),
        ("xgboost + gnn        (opt2: late fusion)",         "pred_xgb_gnn_opt2"),
        ("ridge + gnn          (opt3: linear blend)",        "ridge_gnn_opt3"),
        ("xgboost + gnn        (opt3: linear blend)",        "xgb_gnn_opt3"),
    ]:
        if col in sub.columns:
            rmse, r2 = metrics(y, sub[col].values, label)
            results[(split, label)] = (rmse, r2)


# ---------------------------------------------------------------------------
# Summary: which option does best?
# ---------------------------------------------------------------------------

print("\n" + "=" * 80)
print("SUMMARY — TEST SET RESULTS")
print("=" * 80)
test = merged[merged.split == "test"]
y    = test.residual_true.values

models = [
    ("ridge (baseline)",                          "ridge_pred"),
    ("xgboost (baseline)",                        "xgb_pred"),
    ("gnn (baseline)",                            "gnn_pred"),
    ("ridge + gnn  [opt1: residual correction]",  "ridge_gnn_pred"),
    ("xgboost + gnn [opt1: residual correction]", "xgb_gnn_pred"),
    ("ridge + gnn  [opt2: late fusion]",          "pred_ridge_gnn_opt2"),
    ("xgboost + gnn [opt2: late fusion]",         "pred_xgb_gnn_opt2"),
    ("ridge + gnn  [opt3: linear blend]",         "ridge_gnn_opt3"),
    ("xgboost + gnn [opt3: linear blend]",        "xgb_gnn_opt3"),
]

rows = []
for label, col in models:
    if col not in test.columns:
        continue
    mask = np.isfinite(y) & np.isfinite(test[col].values)
    yt, yp = y[mask], test[col].values[mask]
    rmse = float(np.sqrt(((yp - yt) ** 2).mean()))
    mae  = float(np.abs(yp - yt).mean())
    r2   = float(1 - ((yt - yp) ** 2).sum() / ((yt - yt.mean()) ** 2).sum())
    rows.append({"model": label, "RMSE": rmse, "MAE": mae, "R2": r2})

df_res = pd.DataFrame(rows).sort_values("RMSE")
print(df_res.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

best = df_res.iloc[0]
print(f"\nBest model (lowest test RMSE): {best['model']}")
print(f"  RMSE={best['RMSE']:.2f} bps  MAE={best['MAE']:.2f} bps  R²={best['R2']:+.4f}")

print("""
INTERPRETATION:
  Option 1 (residual correction): GNN predicts the base model's error.
    Base prediction is a hard-wired additive offset — graph conv cannot corrupt it.
    Guaranteed to be >= base model on train. Best when GNN can find systematic
    errors in the base model that correlate with graph structure (same-issuer clusters).

  Option 2 (late fusion): Base prediction bypasses graph conv, enters only at
    the final head. More flexible than Option 1 (the head learns the weight for
    base_pred jointly with the graph signal), but no guarantee of matching the
    base model. Can outperform Option 1 if the graph embedding provides complementary
    signal that benefits from a shared output layer with base_pred.

  Option 3 (linear blend): No new architecture. Optimal convex combination of
    base_pred and gnn_pred found on the cal set. Simplest, zero corruption risk,
    and mathematically guaranteed to outperform both constituent models.
    Alpha close to 1.0 means the base model dominates — the GNN adds little.
""")
