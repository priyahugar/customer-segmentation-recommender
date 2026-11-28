"""Streamlit app: Customer Segmentation & Product Recommendation.   streamlit run app.py"""
from pathlib import Path

import pandas as pd
import streamlit as st

import data_prep as dp
import plots
import recommender as rc
import segmentation as sg

st.set_page_config(page_title="Customer Segmentation & Recommender", layout="wide")
SAMPLE = Path(__file__).parent / "data" / "sample_online_retail.csv"


# ----------------------------------------------------------------------------- cached steps
@st.cache_data(show_spinner="Loading and cleaning data ...")
def load(file_bytes, name):
    import io
    buf = io.BytesIO(file_bytes)
    buf.name = name
    return dp.prepare(buf)


@st.cache_data(show_spinner="Scaling features and sweeping k ...")
def prep_models(feats: pd.DataFrame):
    X, _ = dp.transform(feats)
    return X, sg.k_sweep(X)


@st.cache_data(show_spinner="Fitting K-Means, Hierarchical, GMM and DBSCAN ...")
def cluster(X: pd.DataFrame, k: int):
    res = sg.run_all(X, k)
    return res, sg.compare(X, res)


@st.cache_resource(show_spinner="Building recommender ...")
def build_rec(sales: pd.DataFrame):
    M, cust, prod, cat = rc.build_interactions(sales)
    return rc.Recommender(M, cust, prod, cat), (M, cust, prod, cat)


@st.cache_data(show_spinner="Evaluating recommenders on held-out purchases ...")
def run_eval(_parts, key):
    return rc.evaluate(*_parts)


# ----------------------------------------------------------------------------- sidebar
st.sidebar.title("Data")
up = st.sidebar.file_uploader("UCI Online Retail (.xlsx / .csv)", type=["xlsx", "xls", "csv"])
if up is not None:
    data_bytes, data_name = up.getvalue(), up.name
elif SAMPLE.exists():
    st.sidebar.info("Using the bundled **synthetic** sample. Upload the real UCI file for real results.")
    data_bytes, data_name = SAMPLE.read_bytes(), SAMPLE.name
else:
    st.info("Upload the Online Retail dataset in the sidebar to begin.")
    st.stop()

try:
    sales, returns, feats, report = load(data_bytes, data_name)
except Exception as e:  # noqa: BLE001
    st.error(f"Could not read the file: {e}")
    st.stop()

X, sweep = prep_models(feats)
best_k = int(sweep.loc[sweep.silhouette.idxmax(), "k"])
k = st.sidebar.slider("Number of clusters (k)", 2, 10, best_k,
                      help=f"Highest K-Means silhouette is at k={best_k}.")
algo = st.sidebar.selectbox("Algorithm used for segments", ["K-Means", "Hierarchical (Ward)", "GMM", "DBSCAN"])

results, comparison = cluster(X, k)
labels = results[algo]
names = sg.name_segments(feats, labels)
seg_series = pd.Series(labels, index=feats.index).map(names)
prof = sg.profile(feats, labels, names)
Z, pca = sg.pca_2d(X)
var = pca.explained_variance_ratio_

# ----------------------------------------------------------------------------- tabs
st.title("Customer Segmentation & Product Recommendation")
t_data, t_seg, t_cmp, t_rec = st.tabs(["1. Data & features", "2. Segments", "3. Compare algorithms", "4. Recommendations"])

with t_data:
    c = st.columns(5)
    c[0].metric("Raw rows", f"{report['raw_rows']:,}")
    c[1].metric("Customers", f"{report['customers']:,}")
    c[2].metric("Products", f"{report['products']:,}")
    c[3].metric("Purchase lines", f"{report['sales_rows']:,}")
    c[4].metric("Return lines", f"{report['return_rows']:,}")
    st.caption(f"Period: {report['date_from']:%d %b %Y} to {report['date_to']:%d %b %Y}. Rows without CustomerID, "
               "non-product codes (POST, D, M, ...), zero prices and cancellations are removed from purchases; "
               "cancellations feed the return-rate feature.")
    st.subheader("Customer-level features")
    st.dataframe(feats[dp.FEATURES].round(2), width="stretch", height=300)
    with st.expander("Feature definitions"):
        st.markdown("""
- **Recency**: days since last purchase · **Frequency**: distinct invoices · **Monetary**: total spend
- **AvgOrderValue**, **AvgItemsPerOrder**: basket value and size · **UniqueProducts**: product variety
- **PurchaseRate**: orders per active month · **ReturnRate**: returned units / purchased units
- Skewed features are `log1p`-transformed and all features standardised before clustering.""")

with t_seg:
    st.subheader(f"{algo}: {len([n for n in set(names) if n != -1])} segments")
    a, b = st.columns([3, 2])
    a.pyplot(plots.fig_pca(Z, labels, names, var))
    b.pyplot(plots.fig_sizes(prof))
    st.pyplot(plots.fig_heatmap(feats, labels, names))
    st.dataframe(prof, width="stretch")
    st.pyplot(plots.fig_boxplots(feats, labels, names))
    st.download_button("Download customers + segments (CSV)",
                       feats.assign(Segment=seg_series).to_csv().encode(), "customers_segmented.csv")

with t_cmp:
    st.subheader("Choosing k")
    st.pyplot(plots.fig_k_selection(sweep, k))
    st.subheader(f"Algorithm comparison at k = {k}")
    st.dataframe(comparison, width="stretch")
    st.caption(f"DBSCAN chooses its own number of clusters (eps={results['_dbscan_params']['eps']}, "
               f"min_samples={results['_dbscan_params']['min_samples']}). Its silhouette excludes noise points, so it is "
               "not directly comparable with the others.")
    st.pyplot(plots.fig_pca_grid(Z, results, var))
    c1, c2 = st.columns(2)
    c1.pyplot(plots.fig_dendrogram(X))
    c2.markdown(f"**PCA**: PC1 + PC2 explain **{var.sum():.0%}** of the variance.")
    c2.dataframe(sg.pca_loadings(pca, X.columns), width="stretch")

with t_rec:
    rec, parts = build_rec(sales)
    st.subheader("Recommend products for a customer")
    c1, c2, c3 = st.columns([2, 2, 1])
    cid = c1.selectbox("Customer ID", list(rec.customers), index=0)
    method = c2.selectbox("Method", rc.METHODS, index=3)
    n = c3.number_input("Top-N", 3, 30, 10)
    seg = seg_series.get(cid, "n/a")
    st.markdown(f"**Segment:** {seg}")
    left, right = st.columns(2)
    hist = (sales[sales.CustomerID == cid].groupby(["StockCode", "Description"])["Quantity"].sum()
            .sort_values(ascending=False).head(10).reset_index())
    left.markdown("**Most-bought products**"); left.dataframe(hist, hide_index=True, width="stretch")
    right.markdown(f"**Recommended ({method})**")
    right.dataframe(rec.recommend(cid, method, int(n)), hide_index=True, width="stretch")

    st.divider()
    st.subheader("Top products in this customer's segment")
    members = seg_series[seg_series == seg].index
    st.dataframe(rec.recommend_for_segment(members, 10), hide_index=True, width="stretch")

    st.divider()
    st.subheader("Similar products")
    opts = {f"{c}: {d}": c for c, d in rec.catalog["Description"].items()}
    pick = st.selectbox("Product", list(opts))
    how = st.radio("Similarity based on", ["Content-based", "Item-based CF"], horizontal=True)
    st.dataframe(rec.similar_products(opts[pick], 10, how), hide_index=True, width="stretch")

    st.divider()
    st.subheader("Offline evaluation")
    st.caption("20% of each sampled customer's products are hidden; we measure how many reappear in the top-10.")
    if st.button("Run evaluation"):
        ev = run_eval(parts, (data_name, len(sales)))
        st.dataframe(ev, width="stretch")
        st.pyplot(plots.fig_rec_eval(ev))
