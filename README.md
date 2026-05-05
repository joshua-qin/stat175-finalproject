# Graph-Based Bond Spread Prediction with Conformal Inference

STAT 175 final project. Predicts the residual credit spread of US investment-grade
corporate bonds using a GNN over a bond-similarity graph, with conformal intervals
for calibrated uncertainty.

## Target

For each (bond, day): `residual = g_spread - benchmark`, in bps, where the
benchmark is the median g-spread within the bond's `(rating, maturity-bucket)`
peer group on that date. The benchmark absorbs ~90% of cross-sectional variation,
so any predictive accuracy on the residual is informative beyond the trivial
rating-and-maturity grouping.

## Data

- Bond reference, ratings: WRDS Mergent FISD
- TRACE enhanced trades: WRDS
- Issuer equity: WRDS CRSP
- Treasury curve, VIX, OAS: FRED
- Window: 2024-01-02 to 2024-06-28 (128 trading days, 26 weekly snapshots)
- Universe: 5,684 IG bonds, 984 issuers, ~502k (bond, day) observations

## Splits (time-based, no shuffling)

| Split | Date range | Use |
|---|---|---|
| train | 2024-01-02 to 2024-04-22 | fit models |
| cal   | 2024-04-23 to 2024-05-27 | conformal calibration |
| test  | 2024-05-28 to 2024-06-28 | reported metrics |

## Pipeline

Run scripts in order from the repo root. Each step caches its output in `data/`.

| Step | Script | Output |
|---|---|---|
| 1 | `src/pull_data.py` | `data/panel.parquet` |
| 2 | `src/build_features.py` | `data/enriched_panel.parquet` |
| 3 | `src/build_graph.py` | `data/graphs/` |
| 4 | `src/train_baselines.py` | `data/baseline_predictions.parquet` |
| 5 | `src/train_gnn.py` | `data/gnn_predictions.parquet` |
| 6 | `src/evaluate.py` | `data/all_weekly_predictions.parquet` |
| 7 | `src/train_conformal.py` | `data/conformal_results.parquet` |
| 8 | `src/train_cfgnn.py` | `data/cfgnn_results.parquet` |
| 9 | `src/train_unfolded_gnn.py` | `data/unfolded_results.parquet` |

Ablation scripts: `src/graph_experiments.py` (graph variants), `src/gnn_experiments.py`
(architectures, similarity metrics, augmentation, subset analysis), `src/train_opt2.py`
(late-fusion ensemble), `src/evaluate_opt3.py` (linear blend), `src/compare_all.py`
(side-by-side ensemble comparison).

## Setup

```bash
python3 -m pip install wrds pandas pyarrow numpy pandas-datareader scikit-learn xgboost torch torch_geometric
```

WRDS credentials are required. The first script will prompt for username and
password and offer to create `~/.pgpass` for non-interactive runs.

## Reproducing from scratch

```bash
rm -rf data/
python3 -u src/pull_data.py
python3 -u src/build_features.py
python3 -u src/build_graph.py
python3 -u src/train_baselines.py
python3 -u src/train_gnn.py
python3 -u src/evaluate.py
python3 -u src/train_conformal.py
python3 -u src/train_cfgnn.py
python3 -u src/train_unfolded_gnn.py
```

## Files

- `src/`: pipeline and modeling scripts
- `results.md`: experimental results and findings
- `project_proposal.md`: original proposal
- `instructions.md`: course requirements
- `slides.tex`, `slides.pdf`: presentation
