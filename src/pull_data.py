from pathlib import Path
import numpy as np
import pandas as pd
import wrds
import pandas_datareader.data as pdr

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DATA_DIR.mkdir(exist_ok=True)

START = "2024-01-01"
END   = "2024-06-30"

db = wrds.Connection()


bonds_path = DATA_DIR / "bonds.parquet"
if not bonds_path.exists():
    bonds = db.raw_sql(f"""
        SELECT
            issue_id, complete_cusip AS cusip, issuer_id, issuer_cusip,
            offering_date, maturity, offering_amt, coupon,
            bond_type, security_level
        FROM fisd.fisd_mergedissue
        WHERE security_level = 'SEN'
          AND bond_type IN ('CDEB', 'CMTN')
          AND foreign_currency = 'N'
          AND coupon_type = 'F'
          AND convertible = 'N'
          AND putable = 'N'
          AND asset_backed = 'N'
          AND offering_amt >= 100000
          AND maturity > '{END}'
          AND offering_date < '{START}'
    """, date_cols=["offering_date", "maturity"])
    bonds.to_parquet(bonds_path)
else:
    bonds = pd.read_parquet(bonds_path)

print(f"bonds: {len(bonds):,}")


ratings_path = DATA_DIR / "ratings.parquet"
if not ratings_path.exists():
    issue_ids = tuple(bonds.issue_id.unique().tolist())
    ratings = db.raw_sql(f"""
        SELECT issue_id, rating_date, rating, rating_type, investment_grade
        FROM fisd.fisd_ratings
        WHERE issue_id IN {issue_ids}
          AND rating_date <= '{START}'
    """, date_cols=["rating_date"])
    latest = (ratings.sort_values("rating_date")
                     .groupby(["issue_id", "rating_type"]).tail(1))
    ig_per_bond = (latest.groupby("issue_id")
                         .investment_grade.agg(lambda s: (s == 'Y').any())
                         .rename("is_ig").reset_index())
    rating_str = (latest.assign(prio=lambda d: (d.rating_type != 'SPR').astype(int))
                        .sort_values(["issue_id", "prio", "rating_date"])
                        .groupby("issue_id").head(1)[["issue_id", "rating"]])
    latest_summary = ig_per_bond.merge(rating_str, on="issue_id")
    latest_summary.to_parquet(ratings_path)
else:
    latest_summary = pd.read_parquet(ratings_path)

ig_ids = latest_summary[latest_summary.is_ig].issue_id
bonds = bonds[bonds.issue_id.isin(ig_ids)].merge(
    latest_summary[["issue_id", "rating"]], on="issue_id"
)
print(f"after IG filter: {len(bonds):,}")


trades_path = DATA_DIR / "trades_daily.parquet"
if not trades_path.exists():
    cusips = tuple(bonds.cusip.unique().tolist())
    raw = db.raw_sql(f"""
        SELECT cusip_id AS cusip, trd_exctn_dt AS date,
               rptd_pr AS price, yld_pt AS yld, entrd_vol_qt AS size
        FROM trace.trace_enhanced
        WHERE trd_exctn_dt BETWEEN '{START}' AND '{END}'
          AND cusip_id IN {cusips}
          AND rptd_pr > 0
          AND yld_pt IS NOT NULL
          AND yld_pt > 0 AND yld_pt < 30
          AND entrd_vol_qt >= 25000
    """, date_cols=["date"])
    daily = (raw.assign(wy=raw.yld * raw["size"])
                .groupby(["cusip", "date"])
                .agg(yld=("wy", "sum"), size=("size", "sum"),
                     n_trades=("yld", "size"))
                .assign(yld=lambda d: d.yld / d["size"])
                .reset_index())
    daily.to_parquet(trades_path)
else:
    daily = pd.read_parquet(trades_path)

print(f"daily trade obs: {len(daily):,}")


tsy_path = DATA_DIR / "treasury.parquet"
if not tsy_path.exists():
    series = ["DGS1", "DGS2", "DGS3", "DGS5", "DGS7", "DGS10", "DGS20", "DGS30"]
    tsy = pdr.DataReader(series, "fred", START, END).ffill()
    tsy.columns = [int(s.replace("DGS", "")) for s in tsy.columns]
    tsy.to_parquet(tsy_path)
else:
    tsy = pd.read_parquet(tsy_path)
    tsy.columns = [int(c) for c in tsy.columns]


panel = daily.merge(bonds[["cusip", "maturity", "rating", "issuer_id"]], on="cusip")
panel["years_to_mat"] = (panel.maturity - panel.date).dt.days / 365.25

tsy_aligned = tsy.reindex(panel.date.values).reset_index(drop=True)
tenors = np.array(tsy.columns, dtype=float)
yld_matrix = tsy_aligned.values
mat = panel.years_to_mat.values
idx = np.clip(np.searchsorted(tenors, mat), 1, len(tenors) - 1)
t_lo, t_hi = tenors[idx - 1], tenors[idx]
y_lo = yld_matrix[np.arange(len(panel)), idx - 1]
y_hi = yld_matrix[np.arange(len(panel)), idx]
w = (mat - t_lo) / (t_hi - t_lo)
panel["tsy_yld"] = y_lo + w * (y_hi - y_lo)
panel["g_spread"] = (panel.yld - panel.tsy_yld) * 100

n0 = len(panel)
panel = panel[panel.g_spread.between(-50, 800)].reset_index(drop=True)
print(f"dropped {n0 - len(panel):,} g-spread outliers")


panel["mat_bucket"] = pd.cut(panel.years_to_mat,
                             bins=[0, 2, 5, 10, 20, 100],
                             labels=["0-2", "2-5", "5-10", "10-20", "20+"])
panel["benchmark"] = (panel.groupby(["date", "rating", "mat_bucket"], observed=True)
                          .g_spread.transform("median"))
panel["residual"] = panel.g_spread - panel.benchmark

n1 = len(panel)
panel = panel[panel.residual.between(-150, 150)].reset_index(drop=True)
print(f"dropped {n1 - len(panel):,} residual-tail obs")

panel.to_parquet(DATA_DIR / "panel.parquet")
print(f"panel: {len(panel):,} rows, {panel.cusip.nunique()} bonds, {panel.date.nunique()} days")
print(panel[["g_spread", "benchmark", "residual"]].describe())
