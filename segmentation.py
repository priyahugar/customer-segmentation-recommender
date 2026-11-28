"""Customer segmentation: K-Means, Hierarchical, DBSCAN, GMM + comparison, PCA, profiling."""
import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN, AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import NearestNeighbors

SEED = 42


def k_sweep(X, k_range=range(2, 11)) -> pd.DataFrame:
    """Inertia, silhouette and Davies-Bouldin for K-Means; BIC for GMM (to choose k)."""
    rows = []
    for k in k_range:
        km = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(X)
        gm = GaussianMixture(n_components=k, random_state=SEED, n_init=2).fit(X)
        rows.append({"k": k, "inertia": km.inertia_,
                     "silhouette": silhouette_score(X, km.labels_),
                     "davies_bouldin": davies_bouldin_score(X, km.labels_),
                     "gmm_bic": gm.bic(X)})
    return pd.DataFrame(rows)


def tune_dbscan(X, max_noise=0.30):
    """Grid-search eps / min_samples; keep the best silhouette with 2-10 clusters and limited noise."""
    best, tried = None, []
    dim = X.shape[1]
    for ms in (dim, 2 * dim, 3 * dim):
        d, _ = NearestNeighbors(n_neighbors=ms).fit(X).kneighbors(X)
        kd = d[:, -1]
        for q in (50, 60, 70, 80, 90, 95):
            eps = float(np.percentile(kd, q))
            lab = DBSCAN(eps=eps, min_samples=ms).fit_predict(X)
            mask = lab != -1
            n_cl = len(set(lab[mask]))
            noise = 1 - mask.mean()
            if n_cl < 2 or noise > max_noise:
                continue
            sil = silhouette_score(X[mask], lab[mask])
            tried.append((eps, ms, n_cl, noise, sil))
            if best is None or sil > best[4]:
                best = (eps, ms, n_cl, noise, sil)
    if best is None:  # fall back to a permissive setting
        eps = float(np.percentile(NearestNeighbors(n_neighbors=2 * dim).fit(X).kneighbors(X)[0][:, -1], 90))
        return eps, 2 * dim
    return best[0], best[1]


def run_all(X: pd.DataFrame, k: int) -> dict:
    """Fit all four algorithms. Returns {name: labels (np.ndarray)}; DBSCAN noise = -1."""
    A = X.values
    out = {
        "K-Means": KMeans(n_clusters=k, n_init=20, random_state=SEED).fit_predict(A),
        "Hierarchical (Ward)": AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(A),
        "GMM": GaussianMixture(n_components=k, random_state=SEED, n_init=5).fit(A).predict(A),
    }
    eps, ms = tune_dbscan(A)
    out["DBSCAN"] = DBSCAN(eps=eps, min_samples=ms).fit_predict(A)
    out["_dbscan_params"] = {"eps": round(eps, 3), "min_samples": ms}
    return out


def compare(X: pd.DataFrame, results: dict) -> pd.DataFrame:
    """Silhouette / Davies-Bouldin / Calinski-Harabasz. For DBSCAN, noise points are excluded."""
    A, rows = X.values, []
    for name, lab in results.items():
        if name.startswith("_"):
            continue
        mask = lab != -1
        n_cl = len(set(lab[mask]))
        row = {"Algorithm": name, "Clusters": n_cl, "Noise %": round(100 * (1 - mask.mean()), 1)}
        if n_cl >= 2:
            row["Silhouette"] = round(silhouette_score(A[mask], lab[mask]), 3)
            row["Davies-Bouldin (lower=better)"] = round(davies_bouldin_score(A[mask], lab[mask]), 3)
            row["Calinski-Harabasz"] = round(calinski_harabasz_score(A[mask], lab[mask]), 1)
        rows.append(row)
    return pd.DataFrame(rows).set_index("Algorithm")


def pca_2d(X: pd.DataFrame):
    p = PCA(n_components=2, random_state=SEED)
    Z = p.fit_transform(X.values)
    return pd.DataFrame(Z, index=X.index, columns=["PC1", "PC2"]), p


def pca_loadings(p: PCA, cols) -> pd.DataFrame:
    return pd.DataFrame(p.components_.T, index=cols, columns=["PC1", "PC2"]).round(3)


def name_segments(features: pd.DataFrame, labels) -> dict:
    """Rule-based names from each cluster's median R/F/M versus the overall median.
    The cluster with the highest value score (high F + M, low R) is the only 'Champions'."""
    f = features.assign(cluster=labels)
    f = f[f.cluster != -1]
    med = features[["Recency", "Frequency", "Monetary"]].median()
    prof = f.groupby("cluster")[["Recency", "Frequency", "Monetary"]].median()
    score = prof.Frequency.rank() + prof.Monetary.rank() - prof.Recency.rank()
    champion = score.idxmax()
    names = {}
    for c, r in prof.iterrows():
        recent, freq, big = r.Recency <= med.Recency, r.Frequency >= med.Frequency, r.Monetary >= med.Monetary
        if c == champion and recent:
            n = "Champions"
        elif recent and (freq or big):
            n = "Loyal Regulars" if freq else "Big Spenders"
        elif recent:
            n = "New / Light Buyers"
        elif freq or big:
            n = "At-Risk Loyalists" if freq else "Lapsed Big Spenders"
        else:
            n = "Lost / Dormant"
        names[c] = n
    # make duplicate names unique (#1, #2 ...)
    counts = pd.Series(list(names.values())).value_counts()
    seen = {}
    for c in sorted(names):
        if counts[names[c]] > 1:
            seen[names[c]] = seen.get(names[c], 0) + 1
            names[c] = f"{names[c]} #{seen[names[c]]}"
    names[-1] = "Noise / Outliers"
    return names


def profile(features: pd.DataFrame, labels, names: dict) -> pd.DataFrame:
    f = features.assign(Segment=pd.Series(labels, index=features.index).map(names))
    cols = ["Recency", "Frequency", "Monetary", "AvgOrderValue", "AvgItemsPerOrder",
            "UniqueProducts", "ReturnRate"]
    p = f.groupby("Segment")[cols].mean().round(2)
    p.insert(0, "Customers", f.groupby("Segment").size())
    p.insert(1, "% Customers", (100 * p["Customers"] / len(f)).round(1))
    p.insert(2, "% Revenue", (100 * f.groupby("Segment")["Monetary"].sum() / f["Monetary"].sum()).round(1))
    return p.sort_values("Monetary", ascending=False)
