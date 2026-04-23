"""
Phase 3: tabular baselines (ridge, XGBoost, predict-zero).

Time-based split:
  Train       : 2024-01-02 → 2024-04-22  (weeks 1-16)
  Calibration : 2024-04-23 → 2024-05-27  (weeks 17-21, for conformal in Phase 5)
  Test        : 2024-05-28 → 2024-06-28  (weeks 22-26)

Outputs:
  data/baseline_predictions.parquet  (cusip, date, residual_true, ridge_pred, xgb_pred, split)
"""

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import xgboost as xgb

DATA = Path(__file__).parent / "data"
panel = pd.read_parquet(DATA / "enriched_panel.parquet")

TRAIN_END = pd.Timestamp("2024-04-22")
CAL_END   = pd.Timestamp("2024-05-27")

panel["split"] = np.where(
    panel.date <= TRAIN_END, "train",
    np.where(panel.date <= CAL_END, "cal", "test"),
)
print(panel.groupby("split").size().rename("n_obs").to_string())


# ---------------------------------------------------------------------------
# Feature setup
# ---------------------------------------------------------------------------

NUMERIC = [
    "years_to_mat", "coupon", "rating_num",
    "ret_5d", "ret_30d", "vol_30d", "log_mcap", "log_vol",
    "vix", "ig_oas", "hy_oas", "tsy_10y", "tsy_2y", "tsy_slope",
    "spread_lag1", "residual_lag1", "benchmark",
    "dow", "month",
]
CATEGORICAL = ["sector"]
TARGET = "residual"

# One-hot sector
panel = pd.get_dummies(panel, columns=CATEGORICAL, prefix="sec", dummy_na=True)
sector_cols = [c for c in panel.columns if c.startswith("sec_")]
FEATURES = NUMERIC + sector_cols

# Drop rows where target is NaN (shouldn't happen, but safety)
panel = panel.dropna(subset=[TARGET]).reset_index(drop=True)

train = panel[panel.split == "train"]
cal   = panel[panel.split == "cal"]
test  = panel[panel.split == "test"]
print(f"Splits: train={len(train):,}, cal={len(cal):,}, test={len(test):,}")
print(f"Test residual std (= predict-zero RMSE): {test[TARGET].std():.2f} bps\n")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def metrics(y_true, y_pred, label):
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae  = mean_absolute_error(y_true, y_pred)
    r2   = r2_score(y_true, y_pred)
    print(f"  {label:8s}  RMSE={rmse:6.2f} bps   MAE={mae:6.2f} bps   R²={r2:+.4f}")
    return rmse, mae, r2


# ---------------------------------------------------------------------------
# Model 1: predict-zero (the "do nothing" baseline)
# ---------------------------------------------------------------------------

print("\n=== predict-zero ===")
metrics(test[TARGET], np.zeros(len(test)), "test")


# ---------------------------------------------------------------------------
# Model 2: Ridge regression (needs imputation + scaling)
# ---------------------------------------------------------------------------

print("\n=== Ridge ===")
fill = train[FEATURES].mean()  # impute NaN with train-set mean
def prep_ridge(df):
    return df[FEATURES].fillna(fill).values

scaler = StandardScaler().fit(prep_ridge(train))
X_train = scaler.transform(prep_ridge(train))
X_cal   = scaler.transform(prep_ridge(cal))
X_test  = scaler.transform(prep_ridge(test))

ridge = Ridge(alpha=10.0).fit(X_train, train[TARGET].values)
ridge_train = ridge.predict(X_train)
ridge_cal   = ridge.predict(X_cal)
ridge_test  = ridge.predict(X_test)

metrics(train[TARGET], ridge_train, "train")
metrics(cal[TARGET],   ridge_cal,   "cal")
metrics(test[TARGET],  ridge_test,  "test")


# ---------------------------------------------------------------------------
# Model 3: XGBoost — two flavors
#   3a. with lag features (matches Ridge above)
#   3b. WITHOUT lag features (residual_lag1, spread_lag1)
#
# Lag features dominate because spreads are autocorrelated. The "no-lag" run
# is the real test of whether the structural features (rating/sector/equity/
# macro/benchmark) carry signal — and it's the harder bar for the GNN.
# ---------------------------------------------------------------------------

LAG_COLS = ["residual_lag1", "spread_lag1"]

def fit_xgb(features, label):
    print(f"\n=== XGBoost ({label}) ===")
    m = xgb.XGBRegressor(
        n_estimators=500, max_depth=6, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8,
        early_stopping_rounds=20, eval_metric="rmse",
        tree_method="hist", n_jobs=-1, random_state=0,
    )
    m.fit(train[features], train[TARGET],
          eval_set=[(cal[features], cal[TARGET])], verbose=False)
    print(f"  best iteration: {m.best_iteration}")
    metrics(train[TARGET], m.predict(train[features]), "train")
    metrics(cal[TARGET],   m.predict(cal[features]),   "cal")
    metrics(test[TARGET],  m.predict(test[features]),  "test")
    return m

xgb_model    = fit_xgb(FEATURES, "with lag")
xgb_no_lag   = fit_xgb([f for f in FEATURES if f not in LAG_COLS], "no lag")


# ---------------------------------------------------------------------------
# Top feature importances (both models)
# ---------------------------------------------------------------------------

print("\n=== Top 10 features (with lag) ===")
print(pd.Series(xgb_model.feature_importances_, index=FEATURES)
        .sort_values(ascending=False).head(10).to_string())
print("\n=== Top 10 features (no lag) ===")
no_lag_feats = [f for f in FEATURES if f not in LAG_COLS]
print(pd.Series(xgb_no_lag.feature_importances_, index=no_lag_feats)
        .sort_values(ascending=False).head(10).to_string())


# ---------------------------------------------------------------------------
# Save predictions for Phase 5 (conformal)
# ---------------------------------------------------------------------------

out = pd.DataFrame({
    "cusip":         panel.cusip.values,
    "date":          panel.date.values,
    "split":         panel.split.values,
    "residual_true": panel[TARGET].values,
    "ridge_pred":    np.concatenate([ridge_train, ridge_cal, ridge_test])[
        np.argsort(np.concatenate([train.index, cal.index, test.index]))
    ],
})
# simpler reconstruction: predict over the whole panel for each model
out["ridge_pred"]      = scaler.transform(panel[FEATURES].fillna(fill).values) @ ridge.coef_ + ridge.intercept_
out["xgb_pred"]        = xgb_model.predict(panel[FEATURES])
out["xgb_nolag_pred"]  = xgb_no_lag.predict(panel[no_lag_feats])

out.to_parquet(DATA / "baseline_predictions.parquet")
print(f"\nSaved {len(out):,} predictions to data/baseline_predictions.parquet")
