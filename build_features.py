"""
Phase 1: feature engineering.

Reads panel.parquet from pull_data.py and adds:
  - Issuer sector (FISD)
  - Issuer equity returns + vol + market cap (CRSP)
  - Macro factors (FRED: VIX, IG/HY OAS, Treasury slope)
  - Derived: lagged residual, numeric rating, time features

Writes enriched_panel.parquet.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import wrds
import pandas_datareader.data as pdr

DATA = Path(__file__).parent / "data"
START = "2024-01-01"
END   = "2024-06-30"

panel = pd.read_parquet(DATA / "panel.parquet")
bonds = pd.read_parquet(DATA / "bonds.parquet")
print(f"Loaded panel: {len(panel):,} rows, {panel.cusip.nunique()} bonds")

db = wrds.Connection()


# ---------------------------------------------------------------------------
# 1. Issuer sector info from FISD
# ---------------------------------------------------------------------------

issuer_path = DATA / "issuers.parquet"
if not issuer_path.exists():
    issuer_ids = tuple(bonds.issuer_id.unique().tolist())
    issuers = db.raw_sql(f"""
        SELECT issuer_id, cusip_name AS issuer_name,
               sic_code, industry_group, industry_code,
               country_domicile, in_bankruptcy
        FROM fisd.fisd_mergedissuer
        WHERE issuer_id IN {issuer_ids}
    """)
    issuers.to_parquet(issuer_path)
else:
    issuers = pd.read_parquet(issuer_path)

# Broad sector from SIC first digit (Fama-French-style coarse grouping)
sic_to_sector = {
    "0": "Agriculture", "1": "Mining/Construction", "2": "Manufacturing",
    "3": "Manufacturing", "4": "TransportUtilComm", "5": "Trade",
    "6": "Finance", "7": "Services", "8": "Services", "9": "PublicAdmin",
}
issuers["sector"] = issuers.sic_code.fillna("").str[:1].map(sic_to_sector).fillna("Unknown")
print(f"Issuers: {len(issuers):,}, sectors: {issuers.sector.value_counts().to_dict()}")


# ---------------------------------------------------------------------------
# 2. CRSP CUSIP -> PERMNO mapping
# ---------------------------------------------------------------------------
# Bonds use 6-digit issuer_cusip; CRSP uses 8-digit. Match on first 6.

permno_path = DATA / "permnos.parquet"
if not permno_path.exists():
    issuer_cusips = tuple(bonds.issuer_cusip.dropna().unique().tolist())
    permnos = db.raw_sql(f"""
        SELECT DISTINCT permno, SUBSTR(cusip, 1, 6) AS issuer_cusip,
               comnam, namedt, nameenddt
        FROM crsp.stocknames
        WHERE SUBSTR(cusip, 1, 6) IN {issuer_cusips}
          AND nameenddt >= '{START}'
          AND namedt    <= '{END}'
    """, date_cols=["namedt", "nameenddt"])
    # If multiple permnos per issuer (rare — share class changes), keep latest
    permnos = permnos.sort_values("namedt").groupby("issuer_cusip").tail(1)
    permnos.to_parquet(permno_path)
else:
    permnos = pd.read_parquet(permno_path)
print(f"Matched {len(permnos):,} issuers to PERMNOs (of {bonds.issuer_cusip.nunique()} total)")


# ---------------------------------------------------------------------------
# 3. CRSP daily equity returns
# ---------------------------------------------------------------------------

equity_path = DATA / "equity.parquet"
if not equity_path.exists():
    pn = tuple(int(p) for p in permnos.permno.unique().tolist())
    equity = db.raw_sql(f"""
        SELECT permno, date, ret, prc, shrout, vol
        FROM crsp.dsf
        WHERE permno IN {pn}
          AND date BETWEEN '{START}' AND '{END}'
    """, date_cols=["date"])
    equity.to_parquet(equity_path)
else:
    equity = pd.read_parquet(equity_path)
print(f"Equity obs: {len(equity):,}")


# ---------------------------------------------------------------------------
# 4. Compute equity features per (permno, date)
# ---------------------------------------------------------------------------

equity = equity.sort_values(["permno", "date"]).reset_index(drop=True)
g = equity.groupby("permno")
equity["ret_5d"]   = g.ret.transform(lambda s: s.rolling(5).sum())
equity["ret_30d"]  = g.ret.transform(lambda s: s.rolling(30).sum())
equity["vol_30d"]  = g.ret.transform(lambda s: s.rolling(30).std())
equity["log_mcap"] = np.log(equity.prc.abs() * equity.shrout)
equity["log_vol"]  = np.log(equity.vol.replace(0, np.nan))


# ---------------------------------------------------------------------------
# 5. Macro factors from FRED
# ---------------------------------------------------------------------------

macro_path = DATA / "macro.parquet"
if not macro_path.exists():
    series = {
        "VIXCLS":         "vix",
        "BAMLC0A0CM":     "ig_oas",       # ICE BofA US Corporate Index OAS
        "BAMLH0A0HYM2":   "hy_oas",       # ICE BofA US HY Index OAS
        "DGS10":          "tsy_10y",
        "DGS2":           "tsy_2y",
    }
    macro = pdr.DataReader(list(series), "fred", START, END).rename(columns=series).ffill()
    macro["tsy_slope"] = macro.tsy_10y - macro.tsy_2y
    macro = macro.reset_index().rename(columns={"DATE": "date"})
    macro.to_parquet(macro_path)
else:
    macro = pd.read_parquet(macro_path)
print(f"Macro: {len(macro):,} days, cols: {list(macro.columns)}")


# ---------------------------------------------------------------------------
# 6. Merge everything onto the panel
# ---------------------------------------------------------------------------

panel = panel.merge(bonds[["cusip", "issuer_cusip", "coupon"]], on="cusip", how="left")
panel = panel.merge(issuers[["issuer_id", "sector", "sic_code"]], on="issuer_id", how="left")
panel = panel.merge(permnos[["issuer_cusip", "permno"]], on="issuer_cusip", how="left")
panel = panel.merge(
    equity[["permno", "date", "ret_5d", "ret_30d", "vol_30d", "log_mcap", "log_vol"]],
    on=["permno", "date"], how="left",
)
panel = panel.merge(macro, on="date", how="left")


# ---------------------------------------------------------------------------
# 7. Bond-level derived features
# ---------------------------------------------------------------------------

# Numeric rating: AAA=1, AA+=2, ... BBB-=10. Lower = safer.
RATING_ORDER = ["AAA", "AA+", "AA", "AA-", "A+", "A", "A-",
                "BBB+", "BBB", "BBB-", "BB+", "BB", "BB-",
                "B+", "B", "B-", "CCC+", "CCC", "CCC-", "CC", "C", "D"]
panel["rating_num"] = panel.rating.map({r: i + 1 for i, r in enumerate(RATING_ORDER)})

# Lagged residual: previous observation for the same bond. Bonds don't trade
# daily, so this is "last time this bond traded" not "yesterday".
panel = panel.sort_values(["cusip", "date"]).reset_index(drop=True)
panel["residual_lag1"] = panel.groupby("cusip").residual.shift(1)
panel["spread_lag1"]   = panel.groupby("cusip").g_spread.shift(1)

# Time features
panel["dow"] = panel.date.dt.dayofweek
panel["month"] = panel.date.dt.month


# ---------------------------------------------------------------------------
# 8. Save
# ---------------------------------------------------------------------------

panel.to_parquet(DATA / "enriched_panel.parquet")
print(f"\nEnriched panel: {len(panel):,} rows, {panel.shape[1]} columns")
print("\nFeature coverage (% non-null):")
for col in ["sector", "permno", "ret_5d", "vol_30d", "log_mcap",
            "vix", "ig_oas", "tsy_slope", "rating_num", "residual_lag1"]:
    pct = panel[col].notna().mean() * 100
    print(f"  {col:18s} {pct:5.1f}%")
