"""Load, clean and turn UCI Online Retail transactions into customer-level features."""
from pathlib import Path

import numpy as np
import pandas as pd

# Online Retail II uses slightly different column names
_RENAME = {"Invoice": "InvoiceNo", "Price": "UnitPrice", "Customer ID": "CustomerID"}

# columns used for clustering (raw, before transform)
FEATURES = ["Recency", "Frequency", "Monetary", "AvgOrderValue",
            "AvgItemsPerOrder", "UniqueProducts", "PurchaseRate", "ReturnRate"]
# right-skewed features that get log1p before scaling
LOG_FEATURES = [f for f in FEATURES if f != "ReturnRate"]


def load_raw(path_or_buffer) -> pd.DataFrame:
    """Read .xlsx / .xls / .csv (original or 'Online Retail II' layout)."""
    name = str(getattr(path_or_buffer, "name", path_or_buffer)).lower()
    if name.endswith((".xlsx", ".xls")):
        sheets = pd.read_excel(path_or_buffer, sheet_name=None)  # all sheets (Retail II has 2)
        df = pd.concat(sheets.values(), ignore_index=True)
    else:
        try:
            df = pd.read_csv(path_or_buffer, encoding="utf-8")
        except UnicodeDecodeError:
            if hasattr(path_or_buffer, "seek"):
                path_or_buffer.seek(0)
            df = pd.read_csv(path_or_buffer, encoding="ISO-8859-1")
    df = df.rename(columns=_RENAME)
    missing = {"InvoiceNo", "StockCode", "Description", "Quantity",
               "InvoiceDate", "UnitPrice", "CustomerID"} - set(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing columns: {sorted(missing)}")
    return df


def clean(df: pd.DataFrame):
    """Return (sales, returns, report). `sales` = valid purchase lines; `returns` = cancellations."""
    n0 = len(df)
    df = df.copy()
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])
    df["InvoiceNo"] = df["InvoiceNo"].astype(str)
    df["StockCode"] = df["StockCode"].astype(str).str.strip().str.upper()
    df["Description"] = df["Description"].astype(str).str.strip().str.upper()

    df = df.dropna(subset=["CustomerID"])                       # guest checkouts cannot be segmented
    n_with_id = len(df)
    df["CustomerID"] = df["CustomerID"].astype(float).astype(int)
    df = df.drop_duplicates()
    df = df[df["StockCode"].str.match(r"^\d{5}")]                # drops POST, D, M, BANK CHARGES, ...
    df = df[df["UnitPrice"] > 0]

    is_cancel = df["InvoiceNo"].str.startswith("C")
    returns = df[is_cancel & (df["Quantity"] < 0)].copy()
    sales = df[~is_cancel & (df["Quantity"] > 0)].copy()
    sales["Revenue"] = sales["Quantity"] * sales["UnitPrice"]
    returns["Revenue"] = returns["Quantity"] * returns["UnitPrice"]

    report = {
        "raw_rows": n0,
        "rows_with_customer_id": n_with_id,
        "sales_rows": len(sales),
        "return_rows": len(returns),
        "customers": sales["CustomerID"].nunique(),
        "products": sales["StockCode"].nunique(),
        "date_from": sales["InvoiceDate"].min(),
        "date_to": sales["InvoiceDate"].max(),
    }
    return sales, returns, report


def build_customer_features(sales: pd.DataFrame, returns: pd.DataFrame) -> pd.DataFrame:
    """One row per customer with RFM + behavioural features."""
    snapshot = sales["InvoiceDate"].max() + pd.Timedelta(days=1)
    g = sales.groupby("CustomerID")
    f = pd.DataFrame({
        "Recency": (snapshot - g["InvoiceDate"].max()).dt.days,
        "Frequency": g["InvoiceNo"].nunique(),
        "Monetary": g["Revenue"].sum(),
        "TotalItems": g["Quantity"].sum(),
        "UniqueProducts": g["StockCode"].nunique(),
        "TenureDays": (g["InvoiceDate"].max() - g["InvoiceDate"].min()).dt.days,
    })
    f["AvgOrderValue"] = f["Monetary"] / f["Frequency"]
    f["AvgItemsPerOrder"] = f["TotalItems"] / f["Frequency"]
    f["PurchaseRate"] = f["Frequency"] / (f["TenureDays"] / 30 + 1)      # orders per month active
    ret_qty = (-returns.groupby("CustomerID")["Quantity"].sum()).reindex(f.index).fillna(0)
    f["ReturnRate"] = (ret_qty / f["TotalItems"]).clip(0, 1)
    f = f[f["Monetary"] > 0]
    return f


def transform(features: pd.DataFrame, cols=FEATURES):
    """log1p the skewed columns and standardise. Returns (scaled DataFrame, fitted scaler)."""
    from sklearn.preprocessing import StandardScaler
    X = features[cols].copy()
    for c in cols:
        if c in LOG_FEATURES:
            X[c] = np.log1p(X[c])
    sc = StandardScaler()
    Xs = pd.DataFrame(sc.fit_transform(X), index=X.index, columns=cols)
    return Xs, sc


def prepare(path_or_buffer):
    """Convenience: raw file -> (sales, returns, customer features, report)."""
    sales, returns, report = clean(load_raw(path_or_buffer))
    return sales, returns, build_customer_features(sales, returns), report
