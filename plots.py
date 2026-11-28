"""Matplotlib / Seaborn figures shared by the CLI pipeline and the Streamlit app."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

sns.set_theme(style="whitegrid", context="notebook")


def fig_k_selection(sweep: pd.DataFrame, chosen_k=None):
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    ax[0].plot(sweep.k, sweep.inertia, "o-"); ax[0].set(title="Elbow (K-Means inertia)", xlabel="k")
    ax[1].plot(sweep.k, sweep.silhouette, "o-", color="tab:green"); ax[1].set(title="Silhouette (K-Means)", xlabel="k")
    ax[2].plot(sweep.k, sweep.gmm_bic, "o-", color="tab:red"); ax[2].set(title="GMM BIC (lower=better)", xlabel="k")
    if chosen_k:
        for a in ax:
            a.axvline(chosen_k, ls="--", color="grey")
    fig.tight_layout()
    return fig


def fig_pca(Z: pd.DataFrame, labels, names: dict, var_ratio, title="Customer segments (PCA)"):
    fig, ax = plt.subplots(figsize=(8, 6))
    seg = pd.Series(labels, index=Z.index).map(names)
    sns.scatterplot(x=Z.PC1, y=Z.PC2, hue=seg, palette="tab10", s=22, alpha=.75, ax=ax, linewidth=0)
    ax.set(title=title, xlabel=f"PC1 ({var_ratio[0]:.0%} variance)", ylabel=f"PC2 ({var_ratio[1]:.0%} variance)")
    ax.legend(title="Segment", bbox_to_anchor=(1.02, 1), loc="upper left")
    fig.tight_layout()
    return fig


def fig_pca_grid(Z, results: dict, var_ratio):
    algos = [k for k in results if not k.startswith("_")]
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    for ax, a in zip(axes.ravel(), algos):
        lab = pd.Series(results[a], index=Z.index).astype(str).replace("-1", "noise")
        sns.scatterplot(x=Z.PC1, y=Z.PC2, hue=lab, palette="tab10", s=12, alpha=.7, ax=ax, linewidth=0, legend=False)
        ax.set_title(a)
    fig.suptitle("Same customers, four clustering algorithms (PCA view)")
    fig.tight_layout()
    return fig


def fig_heatmap(features, labels, names):
    cols = ["Recency", "Frequency", "Monetary", "AvgOrderValue", "AvgItemsPerOrder", "UniqueProducts", "ReturnRate"]
    seg = pd.Series(labels, index=features.index).map(names)
    prof = features[cols].groupby(seg).mean()
    z = (prof - features[cols].mean()) / features[cols].std()      # relative to the overall average
    fig, ax = plt.subplots(figsize=(9, 0.9 * len(z) + 2))
    sns.heatmap(z, annot=prof.round(1), fmt="", cmap="RdBu_r", center=0, ax=ax, cbar_kws={"label": "z-score vs overall"})
    ax.set(title="Segment profile (cell = mean value, colour = relative to average)", ylabel="")
    fig.tight_layout()
    return fig


def fig_sizes(profile: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(9, 4))
    d = profile[["% Customers", "% Revenue"]]
    d.plot.barh(ax=ax, color=["#8da0cb", "#fc8d62"])
    ax.set(title="Share of customers vs share of revenue", xlabel="%", ylabel="")
    ax.invert_yaxis()
    fig.tight_layout()
    return fig


def fig_boxplots(features, labels, names, cols=("Recency", "Frequency", "Monetary")):
    seg = pd.Series(labels, index=features.index).map(names)
    fig, axes = plt.subplots(1, len(cols), figsize=(5 * len(cols), 4.5))
    for ax, c in zip(np.atleast_1d(axes), cols):
        sns.boxplot(x=seg, y=features[c], ax=ax, showfliers=False, palette="tab10", hue=seg, legend=False)
        ax.set_xlabel(""); ax.set_title(c); ax.tick_params(axis="x", rotation=40)
    fig.tight_layout()
    return fig


def fig_dendrogram(X: pd.DataFrame, sample=300, seed=42):
    from scipy.cluster.hierarchy import dendrogram, linkage
    Xs = X.sample(min(sample, len(X)), random_state=seed)
    fig, ax = plt.subplots(figsize=(11, 4.5))
    dendrogram(linkage(Xs.values, "ward"), truncate_mode="lastp", p=25, ax=ax, no_labels=True)
    ax.set(title=f"Ward dendrogram ({len(Xs)} sampled customers, last 25 merges)", ylabel="distance")
    fig.tight_layout()
    return fig


def fig_rec_eval(ev: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(9, 4))
    ev.plot.bar(ax=ax, rot=0)
    ax.set(title="Recommender evaluation (held-out purchases)", ylabel="score", xlabel="")
    fig.tight_layout()
    return fig
