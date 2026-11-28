"""Product recommendation: item-based CF, user-based CF, content-based (TF-IDF) and a hybrid."""
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import normalize

METHODS = ["Item-based CF", "User-based CF", "Content-based", "Hybrid", "Popular"]


def build_interactions(sales: pd.DataFrame, min_customers_per_product=3):
    """Customer x product matrix of log(1 + #orders containing the product)."""
    counts = sales.groupby(["CustomerID", "StockCode"])["InvoiceNo"].nunique().reset_index(name="n")
    keep = counts.groupby("StockCode")["CustomerID"].nunique()
    counts = counts[counts.StockCode.isin(keep[keep >= min_customers_per_product].index)]
    cust = pd.Index(sorted(counts.CustomerID.unique()), name="CustomerID")
    prod = pd.Index(sorted(counts.StockCode.unique()), name="StockCode")
    M = sparse.csr_matrix(
        (np.log1p(counts.n.values), (cust.get_indexer(counts.CustomerID), prod.get_indexer(counts.StockCode))),
        shape=(len(cust), len(prod)))
    desc = (sales.groupby("StockCode")["Description"]
            .agg(lambda s: s.mode().iat[0]).reindex(prod))
    price = sales.groupby("StockCode")["UnitPrice"].median().reindex(prod)
    catalog = pd.DataFrame({"Description": desc, "UnitPrice": price.round(2)})
    return M, cust, prod, catalog


class Recommender:
    def __init__(self, M, customers: pd.Index, products: pd.Index, catalog: pd.DataFrame, n_neighbors=50):
        self.M, self.customers, self.products, self.catalog = M.tocsr(), customers, products, catalog
        self.n_neighbors = n_neighbors
        # item-item cosine similarity on purchase columns
        Mt = normalize(self.M.T.tocsr())
        self.item_sim = (Mt @ Mt.T).toarray()
        np.fill_diagonal(self.item_sim, 0)
        # user vectors (L2 normalised) for user-based CF
        self.Mn = normalize(self.M)
        # TF-IDF over product descriptions for content-based filtering
        self.tfidf = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), min_df=1)
        self.T = self.tfidf.fit_transform(self.catalog["Description"].fillna(""))
        self.popularity = np.asarray((self.M > 0).sum(axis=0)).ravel().astype(float)

    # ---- scoring: each returns an array of length n_products --------------------------------
    def _item_cf(self, u):
        return self.M[u].toarray().ravel() @ self.item_sim

    def _user_cf(self, u):
        sims = (self.Mn[u] @ self.Mn.T).toarray().ravel()
        sims[u] = 0
        top = np.argpartition(sims, -self.n_neighbors)[-self.n_neighbors:]
        w = np.zeros_like(sims)
        w[top] = sims[top]
        return (sparse.csr_matrix(w) @ self.M).toarray().ravel()

    def _content(self, u):
        profile = self.M[u] @ self.T                      # weighted sum of purchased TF-IDF vectors
        if profile.nnz == 0:
            return np.zeros(len(self.products))
        return cosine_similarity(profile, self.T).ravel()

    @staticmethod
    def _norm(s):
        rng = s.max() - s.min()
        return (s - s.min()) / rng if rng > 0 else np.zeros_like(s)

    def score(self, customer_id, method="Hybrid", weights=(0.5, 0.3, 0.2)):
        u = self.customers.get_loc(customer_id)
        if method == "Item-based CF":
            return self._item_cf(u)
        if method == "User-based CF":
            return self._user_cf(u)
        if method == "Content-based":
            return self._content(u)
        if method == "Popular":
            return self.popularity.copy()
        a, b, c = weights
        return (a * self._norm(self._item_cf(u)) + b * self._norm(self._user_cf(u))
                + c * self._norm(self._content(u)))

    # ---- public API --------------------------------------------------------------------------
    def recommend(self, customer_id, method="Hybrid", k=10, exclude_purchased=True) -> pd.DataFrame:
        s = self.score(customer_id, method)
        if exclude_purchased:
            s = np.where(self.M[self.customers.get_loc(customer_id)].toarray().ravel() > 0, -np.inf, s)
        top = np.argsort(-s)[:k]
        out = self.catalog.iloc[top].copy()
        out.insert(0, "StockCode", self.products[top])
        out["Score"] = np.round(s[top], 4)
        return out.reset_index(drop=True)

    def similar_products(self, stock_code, k=10, method="Content-based") -> pd.DataFrame:
        i = self.products.get_loc(stock_code)
        s = cosine_similarity(self.T[i], self.T).ravel() if method == "Content-based" else self.item_sim[i].copy()
        s[i] = -np.inf
        top = np.argsort(-s)[:k]
        out = self.catalog.iloc[top].copy()
        out.insert(0, "StockCode", self.products[top])
        out["Similarity"] = np.round(s[top], 4)
        return out.reset_index(drop=True)

    def recommend_for_segment(self, customer_ids, k=10) -> pd.DataFrame:
        """Most widely bought products inside a segment (also a cold-start fallback)."""
        idx = [self.customers.get_loc(c) for c in customer_ids if c in self.customers]
        share = np.asarray((self.M[idx] > 0).mean(axis=0)).ravel()
        top = np.argsort(-share)[:k]
        out = self.catalog.iloc[top].copy()
        out.insert(0, "StockCode", self.products[top])
        out["% of segment buying"] = (100 * share[top]).round(1)
        return out.reset_index(drop=True)


def evaluate(M, customers, products, catalog, k=10, holdout=0.2, min_items=5, sample=400, seed=42):
    """Hold out a share of each customer's products, recommend, and measure how many come back."""
    rng = np.random.default_rng(seed)
    M = M.tocsr()
    n_items = np.diff(M.indptr)
    eligible = np.where(n_items >= min_items)[0]
    users = rng.choice(eligible, min(sample, len(eligible)), replace=False)
    train = M.tolil(copy=True)
    hidden = {}
    for u in users:
        items = M[u].indices
        h = rng.choice(items, max(1, int(len(items) * holdout)), replace=False)
        hidden[u] = set(h)
        train[u, h] = 0
    train = train.tocsr()
    train.eliminate_zeros()
    rec = Recommender(train, customers, products, catalog)
    rows = []
    for m in METHODS:
        p, r, hit = [], [], []
        for u in users:
            s = rec.score(customers[u], m)
            s = np.where(train[u].toarray().ravel() > 0, -np.inf, s)
            top = set(np.argsort(-s)[:k])
            n_hit = len(top & hidden[u])
            p.append(n_hit / k)
            r.append(n_hit / len(hidden[u]))
            hit.append(n_hit > 0)
        rows.append({"Method": m, f"Precision@{k}": np.mean(p), f"Recall@{k}": np.mean(r), f"HitRate@{k}": np.mean(hit)})
    return pd.DataFrame(rows).set_index("Method").round(4)
