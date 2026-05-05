from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import xgboost as xgb

DATA = Path(__file__).resolve().parent.parent / "data"
panel = pd.read_parquet(DATA / "enriched_panel.parquet")

TRAIN_END = pd.Timestamp("2024-04-22")
CAL_END   = pd.Timestamp("2024-05-27")

panel["split"] = np.where(
    panel.date <= TRAIN_END, "train",
    np.where(panel.date <= CAL_END, "cal", "test"),
)
print(panel.groupby("split").size().rename("n").to_string())


NUMERIC = [
    "years_to_mat", "coupon", "rating_num",
    "ret_5d", "ret_30d", "vol_30d", "log_mcap", "log_vol",
    "vix", "ig_oas", "hy_oas", "tsy_10y", "tsy_2y", "tsy_slope",
    "spread_lag1", "residual_lag1", "benchmark",
    "dow", "month",
]
CATEGORICAL = ["sector"]
TARGET = "residual"

panel = pd.get_dummies(panel, columns=CATEGORICAL, prefix="sec", dummy_na=True)
sector_cols = [c for c in panel.columns if c.startswith("sec_")]
FEATURES = NUMERIC + sector_cols

panel = panel.dropna(subset=[TARGET]).reset_index(drop=True)

train = panel[panel.split == "train"]
cal   = panel[panel.split == "cal"]
test  = panel[panel.split == "test"]
print(f"train={len(train):,} cal={len(cal):,} test={len(test):,}")
print(f"test residual std (predict-zero RMSE): {test[TARGET].std():.2f} bps")


def metrics(y_true, y_pred, label):
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae  = mean_absolute_error(y_true, y_pred)
    r2   = r2_score(y_true, y_pred)
    print(f"  {label:8s}  RMSE={rmse:6.2f}  MAE={mae:6.2f}  R2={r2:+.4f}")
    return rmse, mae, r2


print("\npredict-zero")
metrics(test[TARGET], np.zeros(len(test)), "test")


print("\nridge")
fill = train[FEATURES].mean()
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


LAG_COLS = ["residual_lag1", "spread_lag1"]

def fit_xgb(features, label):
    print(f"\nxgboost ({label})")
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


print("\ntop 10 features (with lag)")
print(pd.Series(xgb_model.feature_importances_, index=FEATURES)
        .sort_values(ascending=False).head(10).to_string())
print("\ntop 10 features (no lag)")
no_lag_feats = [f for f in FEATURES if f not in LAG_COLS]
print(pd.Series(xgb_no_lag.feature_importances_, index=no_lag_feats)
        .sort_values(ascending=False).head(10).to_string())


out = pd.DataFrame({
    "cusip":         panel.cusip.values,
    "date":          panel.date.values,
    "split":         panel.split.values,
    "residual_true": panel[TARGET].values,
})
out["ridge_pred"]      = scaler.transform(panel[FEATURES].fillna(fill).values) @ ridge.coef_ + ridge.intercept_
out["xgb_pred"]        = xgb_model.predict(panel[FEATURES])
out["xgb_nolag_pred"]  = xgb_no_lag.predict(panel[no_lag_feats])

out.to_parquet(DATA / "baseline_predictions.parquet")
print(f"\nwrote {len(out):,} rows to baseline_predictions.parquet")
