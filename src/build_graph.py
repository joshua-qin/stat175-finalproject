from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors

DATA = Path(__file__).resolve().parent.parent / "data"
GRAPHS = DATA / "graphs"
GRAPHS.mkdir(exist_ok=True)

K = 15
MIN_NODES = 200

panel = pd.read_parquet(DATA / "enriched_panel.parquet")
print(f"panel: {len(panel):,} rows, {panel.cusip.nunique()} bonds")


panel["snapshot"] = panel.date.dt.to_period("W-MON").dt.start_time
snap_dates = sorted(panel.snapshot.unique())
print(f"snapshots: {len(snap_dates)} ({snap_dates[0].date()} to {snap_dates[-1].date()})")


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

    issuer_groups = nodes.groupby("issuer_id").indices
    issuer_edges = []
    for _, idx in issuer_groups.items():
        if len(idx) < 2:
            continue
        i, j = np.meshgrid(idx, idx, indexing="ij")
        mask = i < j
        for a, b in zip(i[mask], j[mask]):
            issuer_edges.append((int(a), int(b), 1.0, "issuer"))

    feat = pd.DataFrame({
        "r":   nodes.rating_num.fillna(nodes.rating_num.median()),
        "lm":  np.log(nodes.years_to_mat.clip(lower=0.1)),
    })
    sector_dummies = pd.get_dummies(nodes.sector.fillna("Unknown"), prefix="s")
    sector_dummies = sector_dummies * 3.0
    X = pd.concat([feat, sector_dummies], axis=1).values

    nn = NearestNeighbors(n_neighbors=min(K + 1, len(nodes)), metric="euclidean")
    nn.fit(X)
    dists, idxs = nn.kneighbors(X)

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
print(f"built {len(summary)} snapshot graphs")
print(summary.describe()[["n_nodes", "n_edges", "n_issuer", "n_knn"]])
