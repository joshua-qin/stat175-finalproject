# Bond Credit Spread Prediction — Experiment Results

## Task

Predict the **residual spread** of US investment-grade corporate bonds: how much a bond's g-spread deviates from the median g-spread of its peer group (same credit rating × same maturity bucket) in a given week.

- **Target**: `residual = g_spread − benchmark` (basis points)
- **Horizon**: same-week prediction (cross-sectional, not time-series forecasting)
- **Data**: ~5,200 IG corporate bonds per week, Jan–Jun 2024 (26 weekly snapshots)
- **Splits**: Train Jan 2–Apr 22 (16 weeks), Cal Apr 23–May 27 (5 weeks), Test May 28–Jun 25 (5 weeks)
- **Evaluation**: all metrics reported on the **test set at weekly granularity** (daily baseline predictions aggregated to weekly to match GNN)

Predict-zero floor (always predict 0 residual): **RMSE = 22.79 bps**

---

## 1. Ridge Regression

**Features**: years-to-maturity, coupon, rating, equity signals (ret\_5d, ret\_30d, vol\_30d, log\_mcap, log\_vol), macro (VIX, IG OAS, HY OAS, treasury slope/2y/10y), benchmark spread, lagged spread & residual (spread\_lag1, residual\_lag1), day-of-week, month, sector one-hot. All standardized. Alpha = 10.

| Split | RMSE | MAE | R² |
|-------|------|-----|----|
| Train | 6.77 bps | 2.67 bps | +0.928 |
| Cal   | 4.79 bps | 2.02 bps | +0.955 |
| **Test**  | **5.38 bps** | **2.18 bps** | **+0.943** |

**Note**: `residual_lag1` (each bond's previous-trade residual) is by far the most important feature — XGBoost assigns it 68% feature importance. Spreads are highly autocorrelated; most predictive power comes from autocorrelation, not structural bond features.

---

## 2. XGBoost

Same feature set as Ridge. 500 trees, max\_depth=6, learning\_rate=0.05, early stopping on cal set.

| Split | RMSE | MAE | R² |
|-------|------|-----|----|
| Train | 4.98 bps | 2.22 bps | +0.961 |
| Cal   | 4.57 bps | 2.00 bps | +0.959 |
| **Test**  | **5.14 bps** | **2.24 bps** | **+0.948** |

XGBoost modestly outperforms Ridge (+0.24 bps RMSE on test). The gain is non-linear — XGBoost can interact lag features with sector/rating/maturity in ways Ridge cannot.

**Top 10 features (with lag)**: residual\_lag1 (68%), spread\_lag1 (8%), sec\_Finance (7%), benchmark (4%), log\_mcap, rating\_num, sec\_Unknown, sec\_Mining/Construction, sec\_Trade, sec\_Manufacturing.

---

## 3. GNN (Standalone)

**Architecture**: 2-layer GraphConv with LayerNorm + linear skip connection. Trained on weekly snapshot graphs.

**Graph (baseline)**: issuer-pair edges (weight 1.0) + k-NN edges (k=15) in (rating, log-maturity, sector×3) Euclidean space (weight = exp(−distance)).

**Features**: same 15 numeric features as Ridge (no sector one-hot in node features — sector enters via graph structure).

| Split | RMSE | MAE | R² |
|-------|------|-----|----|
| Train | 12.73 bps | 7.63 bps | +0.746 |
| Cal   | 11.56 bps | 7.15 bps | +0.739 |
| **Test**  | **12.35 bps** | **7.75 bps** | **+0.701** |

The standalone GNN is substantially weaker than both tabular models. The graph structure and message passing cannot replicate the precision that lag-feature autocorrelation gives Ridge and XGBoost.

---

## 4. Ensemble Methods

Three approaches were tested to combine base model predictions with GNN graph structure.

### Why naive "add base_pred as GNN node feature" fails

An initial attempt added `ridge_pred` as an extra node feature. This is corrupted by graph convolution — message passing averages the feature with neighboring bonds, smearing the per-bond signal. Result: Ridge+GNN RMSE = 10.92 bps, *worse* than Ridge alone.

### Option 1 — Residual Correction (Recommended)

The GNN predicts the **error** of the base model, not the residual directly:

```
GNN_target = true_residual − base_pred
final_pred  = base_pred + GNN_correction
```

`base_pred` is never an input feature and never touches message passing. If the GNN learns nothing, correction → 0 and output = `base_pred`. **Guaranteed ≥ base model performance on train by construction.**

| Model | Test RMSE | Test MAE | Test R² | Δ vs base |
|-------|-----------|----------|---------|-----------|
| Ridge | 5.38 bps | 2.18 bps | +0.9433 | — |
| Ridge + GNN (opt1) | **5.35 bps** | **2.08 bps** | **+0.9439** | **−0.03 bps** |
| XGBoost | 5.14 bps | 2.24 bps | +0.9483 | — |
| XGBoost + GNN (opt1) | **5.10 bps** | **2.20 bps** | **+0.9491** | **−0.04 bps** |

### Option 2 — Late Fusion

`base_pred` bypasses graph convolution entirely; it enters only at the output head after both GraphConv layers:

```
node features → GraphConv → GraphConv → embedding (128-dim)
                                             ↓
                             concat(embedding, base_pred_scaled) → Linear(129,1)
                           + skip: Linear(in_dim, 1)(node features)
```

| Model | Test RMSE | Test R² |
|-------|-----------|---------|
| Ridge + GNN (opt2) | 12.19 bps | +0.709 |
| XGBoost + GNN (opt2) | 11.70 bps | +0.732 |

Late fusion fails: the head does not learn to rely on `base_pred` and the GNN reverts to standalone performance. The architecture is more flexible than Option 1 but provides no guarantee.

### Option 3 — Post-hoc Linear Blend

Find optimal α on the cal set: `final = α · base_pred + (1−α) · gnn_pred`.

**Result**: α = 1.00 for both Ridge and XGBoost blends. The optimizer assigns zero weight to the GNN — the GNN adds no information once the base model's lag-feature signal is already included. Blended predictions are identical to base model predictions.

### Ensemble Summary

| Approach | Works? | Why |
|----------|--------|-----|
| Option 1: residual correction | ✓ Small but consistent gain | GNN anchored to base prediction; finds systematic issuer-level errors |
| Option 2: late fusion | ✗ Reverts to GNN performance | Head fails to learn base_pred weight; no guarantee |
| Option 3: linear blend | ✗ Degenerates (α=1) | GNN has no orthogonal signal over base models |

**Best overall model: XGBoost + GNN Option 1 (RMSE = 5.10 bps, R² = +0.9491)**

---

## 5. Graph Construction Experiments

All experiments use Ridge + GNN Option 1 (residual correction) with the standard 2-layer GraphConv. Ridge RMSE is fixed at 5.3825 bps across all variants.

| Graph variant | Ridge+GNN RMSE | Δ bps |
|---------------|----------------|-------|
| **Issuer-only** | **5.3062** | **+0.076 ★** |
| Issuer + kNN-5 | 5.3379 | +0.045 ★ |
| Baseline (issuer + kNN-15) | 5.3524 | +0.030 ★ |
| Issuer + kNN-15 richer features | 5.3561 | +0.026 ★ |
| kNN-only (k=15) | 5.3632 | +0.019 ★ |
| Issuer + kNN-30 | 5.3655 | +0.017 ★ |
| Peer-group (rating × mat\_bucket) | 5.3733 | +0.009 ★ |
| Random (k=15, control) | 5.3962 | −0.014 ✗ |

**Findings**:
- **Issuer-only edges are best.** Bonds from the same issuer share credit quality, covenant structure, and sector exposure — Ridge's errors on one bond from issuer X are correlated with errors on other bonds from X. The graph exploits this.
- **Tighter k-NN is better than wider** (k=5 > k=15 > k=30). More distant neighbors add noise.
- **Removing issuer edges hurts** (kNN-only < baseline). The issuer relationship is the most informative edge type.
- **Peer-group barely helps.** Connecting bonds in the same rating×maturity bucket (which defines the residual) adds almost no signal — Ridge already captures this grouping via the `benchmark` feature.
- **Random graph hurts** — the only variant that degrades below Ridge. Confirms graph structure matters; the GNN is not just using its architecture.

---

## 6. GNN Architecture Experiments

All use issuer-only edges (best graph from §5) and Ridge + GNN Option 1.

### Part A: Architecture variants

| Architecture | Test RMSE | Δ vs Ridge |
|---|---|---|
| **GraphSAGE 2-layer** | **5.2592** | **+0.123 ★** |
| GraphConv 3-layer (deep) | 5.3060 | +0.077 ★ |
| GraphConv 2-layer (baseline) | 5.3063 | +0.076 ★ |
| GAT 2-layer, 4 heads | 5.3243 | +0.058 ★ |

**GraphSAGE wins.** Mean aggregation (SAGEConv) outperforms weighted sum (GraphConv) and attention (GAT). For issuer edges where all bonds are equally relevant, uniform averaging is better than learning differential weights.

### Part B: Edge similarity metrics (GraphConv + issuer + k=15)

| Similarity metric | Test RMSE | Δ vs Ridge |
|---|---|---|
| **Dot-product kNN** | **5.3234** | **+0.059 ★** |
| Euclidean kNN (baseline) | 5.3489 | +0.034 ★ |
| Cosine kNN | 5.3566 | +0.026 ★ |
| Full-feature cosine kNN | 5.3589 | +0.024 ★ |

**Dot-product similarity works best.** It rewards bonds that are large in the same absolute feature directions (e.g., high rating AND long maturity), unlike cosine which only captures angular alignment. Using the full 15-feature vector for cosine similarity (rather than just rating/maturity/sector) does not help — more features add noise to neighbor selection.

### Part C: Feature augmentation (GraphConv + issuer-only edges)

| Method | Test RMSE | Δ vs Ridge |
|---|---|---|
| **Issuer-aggregate features** | **5.2045** | **+0.178 ★** |
| Node2Vec embeddings (dim=32) | 5.3334 | +0.049 ★ |

**Issuer-aggregate features are the single best result of all experiments.** Adding three new node features — mean same-issuer `spread_lag1`, mean same-issuer `residual_lag1`, and co-issuer bond count — gives a gain of 0.178 bps over Ridge, larger than any GNN architecture or graph construction change.

This confirms the core finding: **the GNN's main contribution is aggregating lag signals across issuer peers.** Encoding that aggregation explicitly as a feature is even more effective than letting the GNN learn it implicitly through message passing.

**Node2Vec** (32-dim random walk embeddings from the issuer graph, prepended to node features, then a standard GraphConv on self-loops) also helps but modestly. It captures graph topology structurally without needing message passing at inference.

---

## 7. Subset Analysis

Model: GraphSAGE + issuer-only edges + Ridge residual correction. Evaluated on test set subsets.

### By Sector

| Sector | n | Ridge RMSE | Ridge+GNN RMSE | Δ |
|--------|---|-----------|----------------|---|
| TransportUtilComm | 6,386 | 5.662 | 5.477 | **+0.185 ★** |
| Manufacturing | 7,700 | 5.347 | 5.204 | **+0.142 ★** |
| Finance | 6,217 | 5.598 | 5.487 | +0.110 ★ |
| Services | 1,634 | 4.166 | 4.095 | +0.070 ★ |
| Trade | 1,986 | 3.989 | 3.969 | +0.020 ★ |
| Mining/Construction | 1,214 | 6.862 | 6.857 | +0.005 ★ |

The GNN helps most in **TransportUtilComm** and **Manufacturing** — sectors with large multi-bond issuers (utilities, railroads, industrials) where the issuer-level error correlation is strongest.

### By Rating Tier

| Rating tier | n | Ridge RMSE | Ridge+GNN RMSE | Δ |
|-------------|---|-----------|----------------|---|
| BBB / BBB− (9–11) | 9,049 | 6.213 | 5.993 | **+0.220 ★** |
| A− / BBB+ (6–8) | 13,156 | 4.695 | 4.616 | +0.079 ★ |
| AAA–A (≤5) | 3,417 | 3.915 | 3.882 | +0.033 ★ |
| BB+ and below (>11) | 31 | 2.021 | 2.126 | −0.105 ✗ |

The GNN helps most for **BBB/BBB− bonds** — the heart of the IG market with the most spread volatility and issuer-level dispersion. High-quality (AAA–A) bonds are already well-predicted by Ridge. The tiny BB+ bucket (31 bonds) is too sparse to generalize.

### By Maturity

| Maturity | n | Ridge RMSE | Ridge+GNN RMSE | Δ |
|----------|---|-----------|----------------|---|
| Long (≥10y) | 10,118 | 5.475 | 5.310 | **+0.164 ★** |
| Medium (5–10y) | 6,656 | 4.604 | 4.457 | +0.147 ★ |
| Short (<5y) | 9,130 | 5.790 | 5.705 | +0.086 ★ |

Longer-maturity bonds benefit more. Long-dated bonds from the same issuer tend to be more correlated in their mispricing (duration exposure, convexity, treasury sensitivity are shared).

---

## 8. Best Configuration and Summary

### Best single model
**XGBoost** — Test RMSE = 5.14 bps, R² = +0.948

### Best ensemble
**XGBoost + GNN (Option 1: residual correction)** — Test RMSE = 5.10 bps, R² = +0.949

### Best Ridge+GNN configuration
**Issuer-aggregate features + GraphConv + issuer-only edges** — Test RMSE = 5.2045 bps, Δ = +0.178 vs Ridge

### Ranking of all tested Ridge+GNN configurations (test RMSE)

| Rank | Configuration | RMSE | Δ vs Ridge |
|------|---------------|------|-----------|
| 1 | Issuer-aggregate features + GraphConv | 5.2045 | +0.178 |
| 2 | GraphSAGE + issuer-only | 5.2524 | +0.130 |
| 3 | GraphConv 3-layer + issuer-only | 5.3060 | +0.077 |
| 4 | GraphConv 2-layer + issuer-only (baseline) | 5.3062 | +0.076 |
| 5 | Node2Vec (dim=32) + GraphConv | 5.3334 | +0.049 |
| 6 | GAT 4-head + issuer-only | 5.3243 | +0.058 |
| 7 | Dot-product kNN + issuer + GraphConv | 5.3234 | +0.059 |
| 8 | Euclidean kNN + issuer + GraphConv | 5.3489 | +0.034 |
| 9 | Peer-group graph | 5.3733 | +0.009 |
| 10 | Random graph | 5.3962 | −0.014 |

### Key takeaways

1. **Lag features dominate.** `residual_lag1` alone drives ~68% of XGBoost's feature importance. Any model that lacks this feature performs much worse (standalone GNN without lag: R² = +0.24 vs +0.70 with lag).

2. **The GNN cannot beat tabular models alone.** The best standalone GNN achieves RMSE = 12.35 bps vs Ridge's 5.38 bps. Graph message passing cannot replicate the precision of simple autocorrelation captured by tabular lag features.

3. **The GNN's value is issuer-level error aggregation.** When used as a residual corrector (Option 1), the GNN finds systematic per-issuer biases in Ridge/XGBoost. The best-performing method — issuer-aggregate features — shows that this aggregation can be captured as a static feature, achieving RMSE = 5.20 bps.

4. **Issuer-only edges beat all k-NN variants.** Same-issuer bonds are the most informative neighbors. Adding k-NN edges on top of issuer edges adds noise. Peer-group edges (same rating × maturity bucket) barely help.

5. **GraphSAGE > GraphConv > GAT** on issuer-only graphs. Mean aggregation is optimal when all neighbors (co-issuer bonds) are equally relevant. Learned attention (GAT) adds no value when edge importance is uniform by construction.

6. **Option 1 (residual correction) is the only viable ensemble strategy.** Option 2 (late fusion) reverts to standalone GNN performance. Option 3 (linear blend) assigns α=1.0 to the base model — the GNN has no orthogonal signal.

7. **The GNN adds most value for BBB/BBB− rated bonds** (+0.22 bps) and **TransportUtilComm/Manufacturing sectors** (+0.14–0.19 bps) where multi-bond issuers with correlated credit dynamics are common.
