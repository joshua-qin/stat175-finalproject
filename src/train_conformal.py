from pathlib import Path
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.preprocessing import StandardScaler

DATA = Path(__file__).resolve().parent.parent / "data"
ALPHA = 0.10
TARGET_COVERAGE = 1 - ALPHA

TRAIN_END = pd.Timestamp("2024-04-22")
CAL_END   = pd.Timestamp("2024-05-27")


def conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    n = len(scores)
    q_level = np.ceil((n + 1) * (1 - alpha)) / n
    q_level = min(q_level, 1.0)
    return float(np.quantile(scores, q_level, method="higher"))


def coverage(y, lo, hi):
    return float(((y >= lo) & (y <= hi)).mean())


def width(lo, hi):
    return float(np.median(hi - lo))


def report_intervals(name, y, lo, hi):
    cov = coverage(y, lo, hi)
    w_med = width(lo, hi)
    w_mean = float(np.mean(hi - lo))
    print(f"  {name:30s}  coverage={cov:.4f}  median_w={w_med:6.2f}  mean_w={w_mean:6.2f}")
    return {"method": name, "coverage": cov,
            "median_width": w_med, "mean_width": w_mean}


w = pd.read_parquet(DATA / "all_weekly_predictions.parquet")
print(f"loaded {len(w):,} weekly predictions")
print(w.groupby("split").size().rename("n").to_string())

cal  = w[w.split == "cal"].copy()
test = w[w.split == "test"].copy()
print(f"cal={len(cal):,}  test={len(test):,}")


PREDICTORS = ["ridge_pred", "xgb_pred", "gnn_pred",
              "ridge_gnn_pred", "xgb_gnn_pred"]

print(f"\nSCP intervals (alpha={ALPHA})")
scp_rows = []
scp_intervals = {}

for col in PREDICTORS:
    cal_pred  = cal[col].values
    cal_y     = cal["residual_true"].values
    test_pred = test[col].values
    test_y    = test["residual_true"].values

    mask = ~(np.isnan(cal_pred) | np.isnan(cal_y))
    scores = np.abs(cal_y[mask] - cal_pred[mask])
    q = conformal_quantile(scores, ALPHA)

    lo = test_pred - q
    hi = test_pred + q
    res = report_intervals(col.replace("_pred", "_SCP"), test_y, lo, hi)
    res["q_hat"] = q
    scp_rows.append(res)
    scp_intervals[col] = (lo, hi)


print(f"\nCQR (xgboost quantile, alpha={ALPHA})")

panel = pd.read_parquet(DATA / "enriched_panel.parquet")
panel["snapshot"] = panel.date.dt.to_period("W-MON").dt.start_time

NUMERIC = [
    "years_to_mat", "coupon", "rating_num",
    "ret_5d", "ret_30d", "vol_30d", "log_mcap", "log_vol",
    "vix", "ig_oas", "hy_oas", "tsy_10y", "tsy_2y", "tsy_slope",
    "spread_lag1", "residual_lag1", "benchmark",
    "dow", "month",
]
panel = pd.get_dummies(panel, columns=["sector"], prefix="sec", dummy_na=True)
sector_cols = [c for c in panel.columns if c.startswith("sec_")]
FEATURES = NUMERIC + sector_cols
panel = panel.dropna(subset=["residual"]).reset_index(drop=True)

panel["split"] = np.where(
    panel.date <= TRAIN_END, "train",
    np.where(panel.date <= CAL_END, "cal", "test"),
)
train_pan = panel[panel.split == "train"]
cal_pan   = panel[panel.split == "cal"]
test_pan  = panel[panel.split == "test"]


def fit_quantile(qtarget):
    m = xgb.XGBRegressor(
        objective="reg:quantileerror",
        quantile_alpha=qtarget,
        n_estimators=500, max_depth=6, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8,
        tree_method="hist", n_jobs=-1, random_state=0,
    )
    m.fit(train_pan[FEATURES], train_pan["residual"])
    return m

print(f"  fitting q={ALPHA/2}")
m_lo = fit_quantile(ALPHA / 2)
print(f"  fitting q={1 - ALPHA/2}")
m_hi = fit_quantile(1 - ALPHA / 2)

for label, m in [("q_lo", m_lo), ("q_hi", m_hi)]:
    panel[label] = m.predict(panel[FEATURES])

weekly_q = (panel.groupby(["cusip", "snapshot"], as_index=False)
                  .agg(q_lo=("q_lo", "mean"),
                       q_hi=("q_hi", "mean"),
                       residual_true=("residual", "mean")))

merged = w.merge(weekly_q[["cusip", "snapshot", "q_lo", "q_hi"]],
                 on=["cusip", "snapshot"], how="inner")

cal_m  = merged[merged.split == "cal"]
test_m = merged[merged.split == "test"]

cal_y    = cal_m["residual_true"].values
cal_qlo  = cal_m["q_lo"].values
cal_qhi  = cal_m["q_hi"].values
scores = np.maximum(cal_qlo - cal_y, cal_y - cal_qhi)
q = conformal_quantile(scores, ALPHA)
print(f"  CQR offset q = {q:.3f} bps")

test_y   = test_m["residual_true"].values
test_qlo = test_m["q_lo"].values
test_qhi = test_m["q_hi"].values
lo = test_qlo - q
hi = test_qhi + q
cqr_res = report_intervals("xgb_CQR", test_y, lo, hi)
cqr_res["q_hat"] = q


print("\ncoverage by sector (CQR)")
test_m = test_m.copy()
test_m["lo"] = lo
test_m["hi"] = hi
test_m["covered"] = (test_m["residual_true"] >= test_m["lo"]) & \
                    (test_m["residual_true"] <= test_m["hi"])
test_m["width"] = test_m["hi"] - test_m["lo"]
sector_lookup = panel[["cusip", "snapshot"]].copy()
for c in sector_cols:
    sector_lookup[c] = panel[c].values
sector_lookup = sector_lookup.drop_duplicates(["cusip", "snapshot"])
test_m = test_m.merge(sector_lookup, on=["cusip", "snapshot"], how="left")

test_m["sector"] = test_m[sector_cols].idxmax(axis=1).str.replace("sec_", "")
sec_summary = (test_m.groupby("sector")
                    .agg(n=("covered", "size"),
                         coverage=("covered", "mean"),
                         med_width=("width", "median"))
                    .sort_values("n", ascending=False))
print(sec_summary.to_string())


results = pd.DataFrame(scp_rows + [cqr_res])
results.to_parquet(DATA / "conformal_results.parquet", index=False)
print(f"\nwrote {len(results)} method results to conformal_results.parquet")
print(results.to_string(index=False))
