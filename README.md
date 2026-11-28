# Customer Segmentation & Product Recommendation System

Unsupervised customer segmentation + a separate product recommender on the **UCI Online Retail** data.

## Run

```bash
pip install -r requirements.txt

# 1. get the real data: https://archive.ics.uci.edu/dataset/352/online+retail
#    save as  data/Online Retail.xlsx   (the CSV or "Online Retail II" also works)

streamlit run app.py                                   # interactive app (upload the file in the sidebar)
python run_pipeline.py --data "data/Online Retail.xlsx"   # CLI: saves plots + CSVs to ./outputs
```
No dataset yet? `python make_sample_data.py` makes a synthetic file with the same columns
(`data/sample_online_retail.csv`, used by default). **Report results only from the real data.**

## Files
| File | Purpose |
|---|---|
| `data_prep.py` | load, clean, build customer features (RFM + behaviour), log-transform + scale |
| `segmentation.py` | K-Means, Hierarchical (Ward), GMM, DBSCAN; k sweep, comparison metrics, PCA, segment naming/profiling |
| `recommender.py` | item-based CF, user-based CF, content-based (TF-IDF), hybrid, popularity baseline, offline evaluation |
| `plots.py` | all figures |
| `app.py` | Streamlit UI (data, segments, algorithm comparison, recommendations) |
| `run_pipeline.py` | same pipeline without a UI |

## Method
1. **Cleaning**: drop rows without CustomerID, non-product codes (POST, D, M, ...), zero/negative prices; cancellations (`C...` invoices) are kept separately and used for the return-rate feature.
2. **Features** (per customer): Recency, Frequency, Monetary, AvgOrderValue, AvgItemsPerOrder, UniqueProducts, PurchaseRate, ReturnRate. `log1p` on skewed ones, then StandardScaler.
3. **Clustering**: K-Means, Ward hierarchical, GMM, DBSCAN (eps/min_samples tuned by silhouette). Compared with Silhouette, Davies-Bouldin, Calinski-Harabasz. DBSCAN metrics exclude noise points, so read them separately.
4. **PCA** to 2 components for visualisation only (clustering runs in the full feature space).
5. **Recommenders** on a customer x product matrix of `log(1 + orders containing product)`:
   - *Item-based CF*: cosine similarity between product columns
   - *User-based CF*: weighted purchases of the 50 most similar customers
   - *Content-based*: TF-IDF of product descriptions; customer profile = weighted average of their products
   - *Hybrid*: 0.5 item CF + 0.3 user CF + 0.2 content (min-max normalised)
6. **Evaluation**: hide 20% of each sampled customer's products, report Precision/Recall/HitRate@10 against a Popular baseline.

## Notes for your report
- Pick k using elbow + silhouette + GMM BIC **and** whether the segments are interpretable.
- Silhouette is only a guide; business usefulness of segments matters too.
- Limitations: no ratings (implicit purchase data only), one year of history, the dataset is mostly wholesale customers from the UK.
