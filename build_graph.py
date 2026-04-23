"""
Phase 2: graph construction.

Reads enriched_panel.parquet and produces weekly snapshot graphs:
  - Nodes  = bonds with at least one trade that week
  - Edges  = same-issuer ties (weight 1.0) + k-NN similarity (weight in (0,1])
  - x      = node features
  - y      = mean residual that week (the prediction target)

Writes graphs/snapshot_YYYY-MM-DD.parquet (nodes + edges per snapshot).
"""

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors

DATA = Path(__file__).parent / "data"
GRAPHS = DATA / "graphs"
GRAPHS.mkdir(exist_ok=True)

K = 15           # k-NN edges per node
MIN_NODES = 200  # skip snapshots with fewer than this many bonds

panel = pd.read_parquet(DATA / "enriched_panel.parquet")
print(f"Loaded enriched panel: {len(panel):,} rows, {panel.cusip.nunique()} bonds")


# ---------------------------------------------------------------------------
# 1. Bin observations into weekly snapshots
# ---------------------------------------------------------------------------
# Each snapshot = Mon-Fri of a week. Snapshot key = the Monday date.

panel["snapshot"] = panel.date.dt.to_period("W-MON").dt.start_time
snap_dates = sorted(panel.snapshot.unique())
print(f"Weekly snapshots: {len(snap_dates)} ({snap_dates[0].date()} → {snap_dates[-1].date()})")


# ---------------------------------------------------------------------------
# 2. Per-snapshot node tables
# ---------------------------------------------------------------------------
# Within a snapshot, each bond becomes one node. Reduce multiple trades that
# week by averaging features and the residual target.

NUMERIC_FEATS = [
    "g_spread", "benchmark", "years_to_mat", "coupon",
    "rating_num", "spread_lag1", "residual_lag1",
    "ret_5d", "ret_30d", "vol_30d", "log_mcap", "log_vol",
    "vix", "ig_oas", "hy_oas", "tsy_slope",
]
KEEP = ["cusip", "issuer_id", "issuer_cusip", "sector", "rating_num",
        "years_to_mat"]

agg_spec = {f: "mean" for f in NUMERIC_FEATS} | {"residual": "mean"}
for c in KEEP:
    if c not in agg_spec:
        agg_spec[c] = "first"

snapshots_summary = []

for snap in snap_dates:
    sub = panel[panel.snapshot == snap]
    nodes = sub.groupby("cusip", as_index=False).agg(agg_spec)
    if len(nodes) < MIN_NODES:
        continue

    # ---- Same-issuer edges: connect every pair of bonds from same issuer ----
    issuer_groups = nodes.groupby("issuer_id").indices
    issuer_edges = []
    for _, idx in issuer_groups.items():
        if len(idx) < 2:
            continue
        # all unordered pairs
        i, j = np.meshgrid(idx, idx, indexing="ij")
        mask = i < j
        for a, b in zip(i[mask], j[mask]):
            issuer_edges.append((int(a), int(b), 1.0, "issuer"))

    # ---- k-NN similarity edges in (rating, log-maturity, sector) space ----
    feat = pd.DataFrame({
        "r":   nodes.rating_num.fillna(nodes.rating_num.median()),
        "lm":  np.log(nodes.years_to_mat.clip(lower=0.1)),
    })
    sector_dummies = pd.get_dummies(nodes.sector.fillna("Unknown"), prefix="s")
    # weight sector mismatches strongly so within-sector neighbors are preferred
    sector_dummies = sector_dummies * 3.0
    X = pd.concat([feat, sector_dummies], axis=1).values

    nn = NearestNeighbors(n_neighbors=min(K + 1, len(nodes)), metric="euclidean")
    nn.fit(X)
    dists, idxs = nn.kneighbors(X)

    # convert distances to weights in (0, 1]; 0th neighbor is self, skip
    knn_edges = []
    for src in range(len(nodes)):
        for d, dst in zip(dists[src, 1:], idxs[src, 1:]):
            if src == dst:
                continue
            a, b = (src, dst) if src < dst else (dst, src)
            w = float(np.exp(-d))
            knn_edges.append((a, b, w, "knn"))

    edges = pd.DataFrame(issuer_edges + knn_edges,
                         columns=["src", "dst", "weight", "kind"])
    # de-dup (issuer + knn may overlap); keep max weight per pair
    edges = (edges.sort_values("weight", ascending=False)
                  .drop_duplicates(["src", "dst"])
                  .reset_index(drop=True))

    snap_str = pd.Timestamp(snap).strftime("%Y-%m-%d")
    nodes.to_parquet(GRAPHS / f"nodes_{snap_str}.parquet")
    edges.to_parquet(GRAPHS / f"edges_{snap_str}.parquet")
    snapshots_summary.append((snap_str, len(nodes), len(edges),
                              (edges.kind == "issuer").sum(),
                              (edges.kind == "knn").sum()))

summary = pd.DataFrame(snapshots_summary,
                       columns=["snapshot", "n_nodes", "n_edges", "n_issuer", "n_knn"])
summary.to_parquet(GRAPHS / "_summary.parquet")
print(f"\nBuilt {len(summary)} snapshot graphs")
print(summary.describe()[["n_nodes", "n_edges", "n_issuer", "n_knn"]])
print("\nFirst 5 snapshots:")
print(summary.head().to_string(index=False))
