"""End-to-end run without the UI. Saves figures + CSVs to ./outputs.

    python run_pipeline.py --data data/sample_online_retail.csv --k 5
    python run_pipeline.py --data "Online Retail.xlsx"
"""
import argparse
from pathlib import Path

import pandas as pd

import data_prep as dp
import plots
import recommender as rc
import segmentation as sg

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data/sample_online_retail.csv")
ap.add_argument("--k", type=int, default=0, help="number of clusters (0 = pick best silhouette)")
ap.add_argument("--out", default="outputs")
args = ap.parse_args()
out = Path(args.out); out.mkdir(exist_ok=True)

print("1/5 loading + cleaning ...")
sales, returns, feats, report = dp.prepare(args.data)
for k, v in report.items():
    print(f"   {k}: {v}")
X, _ = dp.transform(feats)

print("2/5 choosing k ...")
sweep = sg.k_sweep(X)
k = args.k or int(sweep.loc[sweep.silhouette.idxmax(), "k"])
print(sweep.round(3).to_string(index=False)); print("   -> using k =", k)
plots.fig_k_selection(sweep, k).savefig(out / "k_selection.png", dpi=130)

print("3/5 clustering with 4 algorithms ...")
res = sg.run_all(X, k)
cmp_ = sg.compare(X, res)
print(cmp_.to_string()); print("   DBSCAN params:", res["_dbscan_params"])
cmp_.to_csv(out / "clustering_comparison.csv")

Z, pca = sg.pca_2d(X)
ev = pca.explained_variance_ratio_
labels = res["K-Means"]
names = sg.name_segments(feats, labels)
prof = sg.profile(feats, labels, names)
print(prof.to_string())
prof.to_csv(out / "segment_profile.csv")
feats.assign(Segment=pd.Series(labels, index=feats.index).map(names)).to_csv(out / "customers_segmented.csv")
plots.fig_pca(Z, labels, names, ev).savefig(out / "pca_kmeans.png", dpi=130, bbox_inches="tight")
plots.fig_pca_grid(Z, res, ev).savefig(out / "pca_all_algorithms.png", dpi=130)
plots.fig_heatmap(feats, labels, names).savefig(out / "segment_heatmap.png", dpi=130)
plots.fig_sizes(prof).savefig(out / "segment_sizes.png", dpi=130)
plots.fig_boxplots(feats, labels, names).savefig(out / "segment_boxplots.png", dpi=130)
plots.fig_dendrogram(X).savefig(out / "dendrogram.png", dpi=130)

print("4/5 building recommender ...")
M, cust, prod, catalog = rc.build_interactions(sales)
print(f"   matrix {M.shape}, density {M.nnz / (M.shape[0] * M.shape[1]):.2%}")
rec = rc.Recommender(M, cust, prod, catalog)
demo = cust[0]
print(f"   sample recommendations for customer {demo}:")
print(rec.recommend(demo, "Hybrid", 5).to_string(index=False))

print("5/5 evaluating recommenders ...")
evr = rc.evaluate(M, cust, prod, catalog)
print(evr.to_string()); evr.to_csv(out / "recommender_eval.csv")
plots.fig_rec_eval(evr).savefig(out / "recommender_eval.png", dpi=130)
print("done ->", out.resolve())
