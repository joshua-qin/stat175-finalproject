from pathlib import Path
import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parent.parent / "data"

opt1 = pd.read_parquet(DATA / "all_weekly_predictions.parquet")

opt2 = pd.read_parquet(DATA / "gnn_opt2_predictions.parquet")
opt2["snapshot"] = pd.to_datetime(opt2.snapshot)
opt2_keep = opt2[["cusip", "snapshot", "pred_ridge_gnn_opt2", "pred_xgb_gnn_opt2"]]

opt3 = pd.read_parquet(DATA / "opt3_predictions.parquet")
opt3["snapshot"] = pd.to_datetime(opt3.snapshot)
opt3_keep = opt3[["cusip", "snapshot", "ridge_gnn_opt3", "xgb_gnn_opt3"]]

merged = (opt1
          .merge(opt2_keep, on=["cusip", "snapshot"], how="left")
          .merge(opt3_keep, on=["cusip", "snapshot"], how="left"))

print(f"merged: {len(merged):,} obs")
print(merged.groupby("split").size().rename("n").to_string())


def metrics(y_true, y_pred, label):
    mask = np.isfinite(y_true) & np.isfinite(y_pred)
    yt, yp = y_true[mask], y_pred[mask]
    rmse = float(np.sqrt(((yp - yt) ** 2).mean()))
    mae  = float(np.abs(yp - yt).mean())
    r2   = float(1 - ((yt - yp) ** 2).sum() / ((yt - yt.mean()) ** 2).sum())
    print(f"  {label:42s}  RMSE={rmse:6.2f}  MAE={mae:6.2f}  R2={r2:+.4f}")
    return rmse, r2


for split in ["train", "cal", "test"]:
    sub = merged[merged.split == split]
    y   = sub.residual_true.values
    print(f"\n{split} ({len(sub):,} obs)")
    pz = float(np.sqrt((y ** 2).mean()))
    print(f"  {'predict_zero':42s}  RMSE={pz:6.2f}")

    for label, col in [
        ("ridge",                          "ridge_pred"),
        ("xgboost",                        "xgb_pred"),
        ("gnn",                            "gnn_pred"),
        ("ridge + gnn (residual correction)",  "ridge_gnn_pred"),
        ("xgboost + gnn (residual correction)", "xgb_gnn_pred"),
        ("ridge + gnn (late fusion)",         "pred_ridge_gnn_opt2"),
        ("xgboost + gnn (late fusion)",        "pred_xgb_gnn_opt2"),
        ("ridge + gnn (linear blend)",         "ridge_gnn_opt3"),
        ("xgboost + gnn (linear blend)",       "xgb_gnn_opt3"),
    ]:
        if col in sub.columns:
            metrics(y, sub[col].values, label)


print("\ntest set ranking")
test = merged[merged.split == "test"]
y    = test.residual_true.values

models = [
    ("ridge",                                  "ridge_pred"),
    ("xgboost",                                "xgb_pred"),
    ("gnn",                                    "gnn_pred"),
    ("ridge + gnn (residual correction)",      "ridge_gnn_pred"),
    ("xgboost + gnn (residual correction)",    "xgb_gnn_pred"),
    ("ridge + gnn (late fusion)",              "pred_ridge_gnn_opt2"),
    ("xgboost + gnn (late fusion)",            "pred_xgb_gnn_opt2"),
    ("ridge + gnn (linear blend)",             "ridge_gnn_opt3"),
    ("xgboost + gnn (linear blend)",           "xgb_gnn_opt3"),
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
print(f"\nbest: {best['model']}  RMSE={best['RMSE']:.2f}  MAE={best['MAE']:.2f}  R2={best['R2']:+.4f}")
