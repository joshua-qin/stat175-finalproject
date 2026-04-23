# Graph-Based Bond Spread Prediction with Conformal Inference

STAT 175 final project. We model bond credit spreads with a GNN over a bond-similarity graph, and wrap predictions in conformal intervals so the output is a calibrated range, not a point.

**Status as of 2026-04-22 (end of day):**
- Phases 1–3 complete: data, features, graphs, tabular baselines.
- Phase 4 (GNN): first run finished but **architecture has been patched** since — needs to be re-run before reading the numbers.
- Phase 5 (conformal) and Phase 6 (writeup): not started.

**For whoever picks this up — start at the "Handoff" section near the bottom.**

---

## What we're predicting and why

For each (bond, day), we compute three numbers:

- `g_spread` = the bond's yield minus the duration-matched Treasury yield (in bps). This is the bond's actual credit spread.
- `benchmark` = the median g_spread of all bonds in the same `(rating, maturity-bucket)` peer group on that day. A "what should this bond yield, given its rating and maturity" baseline.
- `residual` = `g_spread − benchmark`. **This is the prediction target.**

Why predict the residual instead of the spread directly:
1. The benchmark already explains ~90% of cross-sectional spread variation (rating + maturity dominates). Predicting raw spreads would let a trivial model claim a high R² without doing anything interesting.
2. By zeroing out the easy structure, any predictive accuracy on residuals is a real win.
3. Residuals are mean-zero and similarly scaled across bonds, which is what neural nets and tree models prefer.
4. It matches the trader's actual question: not "what's the yield" but "is this bond rich or cheap to its peers?"

The downstream story: a model that predicts residuals well, combined with a conformal interval, can flag mispriced bonds — useful for marking illiquid portfolios and identifying relative-value trades.

---

## Repo layout

```
stat175 fproject/
  pull_data.py         # Step 1: pull bond universe + TRACE trades + Treasury curve
  build_features.py    # Step 2: pull sector + equity + macro, add derived features
  build_graph.py       # Step 3: build weekly snapshot graphs
  verify_wrds.py       # one-time: confirm WRDS schema (run if anything errors)
  verify_features.py   # one-time: same, for the FISD/CRSP feature tables
  data/                # all generated parquet files (gitignored, must be regenerated)
  *.log                # captured stdout from each pipeline step
  project_proposal.md  # original 1-page proposal
  instructions.md      # course requirements
  README.md            # this file
```

---

## Setup

You need:
- Python 3.11+ (anaconda or framework — pick one and stick with it)
- A WRDS account with access to the `fisd`, `trace`, `crsp` libraries
- Dependencies:
  ```bash
  python3 -m pip install wrds pandas pyarrow numpy pandas-datareader scikit-learn xgboost
  ```
  When we get to the GNN we'll also need `torch` and `torch_geometric`.

WRDS auth: the first script that runs will prompt for your WRDS username and password and offer to create `~/.pgpass`. Say yes — every subsequent run is then non-interactive.

---

## Pipeline

Run in order. Each script caches its output to `data/`, so re-runs are seconds.

### 1. `pull_data.py` (~2 min)
Pulls from WRDS:
- Bond universe from `fisd.fisd_mergedissue` (US, fixed-coupon, non-convertible, non-putable, $100M+ outstanding)
- Ratings from `fisd.fisd_ratings`, filtered to investment-grade as of the start date
- Daily volume-weighted yields from `trace.trace_enhanced` ($25k+ trade size, sane yield bounds)
- Treasury curve from FRED (DGS1...DGS30)

Computes:
- g_spread per (bond, day) by interpolating the Treasury curve at the bond's remaining maturity
- benchmark = median g_spread within `(date, rating, maturity-bucket)`
- residual = g_spread − benchmark, clipped to ±150 bps

Outputs: `data/panel.parquet` (~500k rows).

### 2. `build_features.py` (~3 min)
Pulls from WRDS:
- Issuer info (sector, SIC) from `fisd.fisd_mergedissuer`
- CUSIP→PERMNO map from `crsp.stocknames`
- Daily issuer equity returns from `crsp.dsf`

Pulls from FRED:
- VIX, IG OAS index, HY OAS index, Treasury 2y/10y, slope

Adds derived features:
- Numeric rating (AAA=1 ... D=22)
- 5d/30d equity return, 30d realized vol, log market cap, log volume
- Lagged residual (previous trade for same bond)
- Time features (day of week, month)

Outputs: `data/enriched_panel.parquet` (35 columns).

### 3. `build_graph.py` (~30 sec, no WRDS)
For each weekly snapshot (~26 weeks):
- Nodes = bonds that traded that week
- **Issuer edges**: every pair of bonds from the same issuer, weight 1.0
- **k-NN edges**: each bond linked to its 15 nearest neighbors in (rating, log-maturity, sector) space, weight = exp(−distance)

Outputs: `data/graphs/nodes_YYYY-MM-DD.parquet` and `edges_YYYY-MM-DD.parquet` per snapshot, plus a `_summary.parquet`.

---

## Data inventory

After running all three scripts, `data/` contains:

| File | Rows | What it is |
|---|---|---|
| `bonds.parquet` | ~13,300 | Bond reference data (CUSIP, issuer, maturity, coupon, etc.) before IG filter |
| `ratings.parquet` | ~8,000 | One row per bond: latest rating + IG flag as of 2024-01-01 |
| `trades_daily.parquet` | ~506,000 | Daily volume-weighted yield per (bond, date) |
| `treasury.parquet` | 132 | Treasury yield curve from FRED |
| `panel.parquet` | 501,869 | Main panel with g_spread + benchmark + residual |
| `issuers.parquet` | 3,302 | Per-issuer sector + SIC code |
| `permnos.parquet` | 809 | CUSIP→PERMNO map for issuers with public equity |
| `equity.parquet` | 99,845 | Daily equity return + price + shares for 809 PERMNOs |
| `macro.parquet` | 132 | Daily VIX, IG OAS, HY OAS, Treasury slope |
| `enriched_panel.parquet` | **501,869** | Full panel with all features merged. **This is the modeling table.** |
| `graphs/nodes_*.parquet` | ~5,200 each | Per-snapshot node tables (one per week) |
| `graphs/edges_*.parquet` | ~75,000 each | Per-snapshot edge lists |
| `graphs/_summary.parquet` | 26 | Snapshot count summary |

### Final dataset summary

- **Window**: 2024-01-02 → 2024-06-28 (128 trading days, ~6 months)
- **Bonds**: 5,684 unique CUSIPs (US investment-grade corporates, $100M+ outstanding)
- **Issuers**: 984 unique
- **Observations**: 501,869 (bond, day) cells
- **Snapshots**: 26 weekly graphs, ~5,200 nodes and ~75,000 edges each
- **Target (`residual`)**: mean ≈ 3 bps, std ≈ 24 bps, Q1=−11, Q3=+14

### Key columns in `enriched_panel.parquet`

| Column | Meaning |
|---|---|
| `cusip`, `date` | Identifiers |
| `yld` | Volume-weighted bond yield that day (decimal, e.g. 0.0462) |
| `g_spread` | Bond yield − interpolated Treasury yield, in bps |
| `benchmark` | Median g_spread in (date, rating, maturity-bucket) |
| **`residual`** | **Prediction target**: g_spread − benchmark, in bps |
| `rating`, `rating_num` | S&P rating string + numeric encoding (AAA=1) |
| `years_to_mat`, `coupon` | Bond attributes |
| `sector`, `sic_code` | Issuer industry |
| `ret_5d`, `ret_30d`, `vol_30d` | Issuer equity features |
| `log_mcap`, `log_vol` | Issuer market cap + trading volume |
| `vix`, `ig_oas`, `hy_oas`, `tsy_slope` | Macro factors |
| `residual_lag1`, `spread_lag1` | Previous observation for same bond |
| `dow`, `month` | Time features |

### Feature coverage (% non-null)

| Feature | Coverage |
|---|---|
| sector | 100.0% |
| permno | 63.0% |
| ret_5d | 60.9% |
| vol_30d | 48.1% |
| log_mcap | 62.9% |
| vix, ig_oas, tsy_slope | 100.0% |
| rating_num | 99.1% |
| residual_lag1 | 98.9% |

The ~37% of bond-day observations missing equity features are private issuers, foreign issuers, or special-purpose vehicles. Tree models handle the NaN natively; for ridge we'll mean-impute.

---

## Planned splits

Time-based, no random shuffling:

| Split | Snapshots | Approx weeks | Purpose |
|---|---|---|---|
| Train | 1–16 | Jan 2 – Apr 22 | Fit GNN and baselines |
| Calibration | 17–21 | Apr 29 – May 27 | Compute conformal score quantiles |
| Test | 22–26 | Jun 3 – Jun 28 | Report final metrics |

---

## Pipeline (continued — modeling phases)

### 4. `train_baselines.py` (~1–2 min)
Trains ridge regression, XGBoost (with lag features), and XGBoost (without lag features) on `enriched_panel.parquet`. Time-based split:

| Split | Date range | Use |
|---|---|---|
| train | 2024-01-02 → 2024-04-22 | Fit models |
| cal   | 2024-04-23 → 2024-05-27 | Conformal calibration in Phase 5 |
| test  | 2024-05-28 → 2024-06-28 | Final reported metrics |

Outputs: `data/baseline_predictions.parquet` with columns `cusip, date, split, residual_true, ridge_pred, xgb_pred, xgb_nolag_pred`.

**Phase 3 results (daily granularity)**:

| Model | Test RMSE | Test R² |
|---|---|---|
| predict_zero | 22.21 bps | -0.01 |
| Ridge (with lag) | 6.35 bps | 0.917 |
| XGBoost (with lag) | 6.03 bps | 0.925 |
| XGBoost (no lag) | 14.04 bps | 0.596 |

The "no lag" XGBoost is the cleaner science number. With-lag is dominated by `residual_lag1` (68% feature importance — bond spreads are highly autocorrelated day-to-day).

### 5. `train_gnn.py` (~3–6 min)
Trains a 2-layer GraphConv GNN on the weekly snapshot graphs in `data/graphs/`. Architecture has a linear skip connection (so the model never does worse than ridge), LayerNorm, and gradient clipping. Trains both with-lag and no-lag flavors.

Outputs: `data/gnn_predictions.parquet` with columns `cusip, snapshot, split, residual_true, gnn_pred, gnn_nolag_pred`.

**WARNING — the existing `gnn_predictions.parquet` was produced before the architecture patch and shows the GNN much worse than baselines (RMSE ~21 bps). Delete it and re-run `train_gnn.py` to get fresh predictions before evaluation.**

### 6. `evaluate.py` (~10 sec)
Apples-to-apples comparison. Aggregates daily baseline predictions to weekly (mean per cusip per Monday-week) and merges with GNN weekly predictions. Computes RMSE/MAE/R² per model per split on the SAME (cusip, week) targets.

Outputs: `data/all_weekly_predictions.parquet` — the input to Phase 5 conformal.

---

## Phases not yet started

### 7. Conformal prediction (Phase 5)
Wrap each model's predictions in calibrated intervals.

- **Split conformal** (the easy version): on the cal set, compute residuals = |y_true − y_pred|. The (1−α)-quantile of those is the half-width. Every test prediction becomes `[ŷ − q, ŷ + q]`.
- **CF-GNN** (Huang et al.): graph-aware variant. Score function uses neighbor information.

For each model, report:
- Empirical coverage at target 90%
- Median interval width
- Coverage stratified by node degree (the proposal's central question)

### 8. Evaluation & report (Phase 6)
Tables and plots for the writeup. Due **2026-05-01**.

---

## Handoff (start here if you're picking this up)

### Setup
```bash
python3 -m pip install wrds pandas pyarrow numpy pandas-datareader scikit-learn xgboost torch torch_geometric
```

You also need WRDS credentials. The first script that runs will prompt for username/password and offer to create `~/.pgpass`. Say yes.

### Current state
- `data/panel.parquet`, `data/enriched_panel.parquet`, `data/graphs/`, `data/baseline_predictions.parquet`: **all good — don't re-pull**
- `data/gnn_predictions.parquet`: **stale** — was generated before the GNN architecture was patched. Delete and re-run.

### Next concrete steps

1. **Re-run the GNN with patched architecture:**
   ```bash
   rm data/gnn_predictions.parquet
   python3 -u train_gnn.py 2>&1 | tee gnn.log
   ```
   Hopefully cal RMSE (with-lag) lands in 6–10 bps range, no-lag in 10–14 bps. If still much worse than that, the architecture needs more work — see "Phase 4 issues" below.

2. **Run the weekly evaluation:**
   ```bash
   python3 -u evaluate.py 2>&1 | tee eval.log
   ```
   This is the actual model comparison. Look for: does the GNN beat XGBoost on either flavor?

3. **Phase 5: conformal layer.** Write `train_conformal.py`. Loads `data/all_weekly_predictions.parquet`, uses the `cal` split to compute split-conformal half-widths per model, applies them to `test`. Reports empirical coverage and median width. Then implement CF-GNN per the Huang et al. paper.

4. **Phase 6: write the report.** Use the comparison table from `evaluate.py` plus the conformal coverage/width table from Phase 5. Add ablations (drop issuer edges, vary k, etc.).

### Known issues / things to watch

- **Apples-to-apples comparison**: the daily baselines have access to finer-grained features (e.g., `residual_lag1` = literally yesterday) than the weekly GNN (`residual_lag1` = mean of past-week trades). This is partially unfixable without retraining baselines at weekly. We document this honestly in the report.
- **Phase 4 issues**: if the patched GNN still underperforms badly even at weekly granularity, options are: (a) increase hidden dim or layers, (b) try GAT instead of GraphConv, (c) lower learning rate further, (d) add target normalization. The skip connection is the most important fix and should already get us close to ridge baseline.
- **Residual_lag1 dominance**: bond spreads are extremely sticky. Any "scientific" claim about graph helping should focus on the no-lag setting, not with-lag.

### Files in this repo

| File | What it does |
|---|---|
| `pull_data.py` | Phase 0: pull bonds + TRACE + Treasury → `data/panel.parquet` |
| `build_features.py` | Phase 1: pull sector/equity/macro → `data/enriched_panel.parquet` |
| `build_graph.py` | Phase 2: weekly snapshot graphs → `data/graphs/` |
| `train_baselines.py` | Phase 3: ridge + XGBoost → `data/baseline_predictions.parquet` |
| `train_gnn.py` | Phase 4: GNN → `data/gnn_predictions.parquet` |
| `evaluate.py` | Weekly comparison → `data/all_weekly_predictions.parquet` |
| `verify_wrds.py`, `verify_features.py` | One-time WRDS schema checks (run if anything errors) |
| `*.log` | Captured stdout from each run — useful for spotting regressions |

---

## Key design decisions (so we're all on the same page)

- **G-spread, not OAS**: callable bonds are in the universe but we don't model the call option explicitly. The residual framing absorbs option value into the benchmark.
- **Residual prediction, not spread prediction**: see "What we're predicting" above.
- **Outlier clipping at ±150 bps on residual**: a few off-market trades / fallen angels would otherwise dominate the loss. Drops 0.7% of obs.
- **Weekly snapshots**: bonds don't trade daily, so per-day graphs would be sparse. Weekly aggregation gives us ~5k nodes per snapshot consistently.
- **k-NN edges in (rating, log-maturity, sector) space**: peer-similarity is the proxy for "should trade at similar spreads."
- **Same-issuer edges always included**: an issuer's bonds across the curve are highly informative about each other.

---

## Reference papers (from proposal)

- Huang et al., *Uncertainty Quantification over Graph with Conformalized Graph Neural Networks*
- *Conformal Prediction Sets for Graph Neural Networks*

---

## Reproducing from scratch

```bash
cd "stat175 fproject"
rm -rf data/
python3 -u pull_data.py 2>&1 | tee pull.log
python3 -u build_features.py 2>&1 | tee features.log
python3 -u build_graph.py 2>&1 | tee graph.log
```

Total time end-to-end: ~10–15 minutes (mostly TRACE + CRSP queries).
