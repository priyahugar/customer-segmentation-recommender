"""Generate a synthetic dataset with the SAME schema as the UCI Online Retail data.
Only for testing the pipeline when the real file is not at hand.

    python make_sample_data.py
"""
import numpy as np
import pandas as pd

rng = np.random.default_rng(42)

CATEGORIES = {
    "kitchen":    ["MUG", "TEAPOT", "CAKE TIN", "JAM JAR", "BOWL", "SPOON SET"],
    "garden":     ["PLANT POT", "WATERING CAN", "BIRD FEEDER", "GARDEN TROWEL", "LANTERN"],
    "christmas":  ["CHRISTMAS STAR", "ADVENT CALENDAR", "XMAS BAUBLE", "SANTA STOCKING", "WREATH"],
    "stationery": ["NOTEBOOK", "PENCIL CASE", "GREETING CARD", "WRAPPING PAPER", "STICKER SET"],
    "bags":       ["SHOPPER BAG", "LUNCH BAG", "WASH BAG", "TOTE BAG", "PICNIC BAG"],
    "candles":    ["TEALIGHT HOLDER", "SCENTED CANDLE", "CANDLE PLATE", "INCENSE SET", "OIL BURNER"],
}
ADJ = ["VINTAGE", "RETRO", "PINK", "BLUE", "SPOTTY", "FLORAL", "RED", "IVORY", "HEART", "STRIPED"]

# product catalogue
products = []
code = 20000
for cat, nouns in CATEGORIES.items():
    for n in nouns:
        for a in rng.choice(ADJ, 6, replace=False):
            code += 1
            products.append((str(code), f"{a} {n}", cat, float(np.round(rng.uniform(0.5, 12), 2))))
prod = pd.DataFrame(products, columns=["StockCode", "Description", "Category", "Price"])

# customer archetypes: (share, orders, basket size, recency scale, favourite categories)
ARCH = {
    "champions":   (0.15, (18, 40), (12, 30), 15,  ["kitchen", "candles", "bags"]),
    "regulars":    (0.30, (5, 12),  (5, 12),  60,  ["garden", "kitchen", "stationery"]),
    "bulk_buyers": (0.10, (2, 6),   (60, 200), 90,  ["christmas", "stationery", "bags"]),
    "occasional":  (0.30, (1, 3),   (2, 8),   150, ["christmas", "garden", "candles"]),
    "lapsed":      (0.15, (1, 4),   (3, 10),  320, ["kitchen", "stationery"]),
}

end = pd.Timestamp("2011-12-09")
start = pd.Timestamp("2010-12-01")
rows, inv = [], 536000
n_cust = 1800
cust_ids = rng.permutation(np.arange(12347, 12347 + n_cust))
names = list(ARCH)
shares = np.array([ARCH[a][0] for a in names])
assign = rng.choice(names, n_cust, p=shares / shares.sum())

for cid, arch in zip(cust_ids, assign):
    _, (o_lo, o_hi), (b_lo, b_hi), rec_scale, fav = ARCH[arch]
    n_orders = rng.integers(o_lo, o_hi + 1)
    last = end - pd.Timedelta(days=float(min(rng.exponential(rec_scale), 360)))
    first = max(start, last - pd.Timedelta(days=int(rng.integers(0, 330))))
    dates = pd.to_datetime(np.sort(rng.uniform(first.value, last.value, n_orders)))
    pool = prod[prod.Category.isin(fav)]
    other = prod[~prod.Category.isin(fav)]
    for d in dates:
        inv += 1
        size = int(rng.integers(b_lo, b_hi + 1))
        n_items = min(size, 15)
        pick = pd.concat([pool.sample(min(len(pool), max(1, int(n_items * .8))), random_state=int(rng.integers(1e9))),
                          other.sample(max(1, int(n_items * .2)), random_state=int(rng.integers(1e9)))])
        for _, p in pick.iterrows():
            q = int(max(1, rng.poisson(max(1, size / n_items))))
            rows.append((str(inv), p.StockCode, p.Description, q, d, p.Price, cid, "United Kingdom"))
        if rng.random() < 0.04:  # a cancellation
            inv += 1
            p = pick.iloc[0]
            rows.append((f"C{inv}", p.StockCode, p.Description, -1, d + pd.Timedelta(days=2), p.Price, cid, "United Kingdom"))

df = pd.DataFrame(rows, columns=["InvoiceNo", "StockCode", "Description", "Quantity",
                                 "InvoiceDate", "UnitPrice", "CustomerID", "Country"])
# real-world noise: guest checkouts, non-product codes, bad prices
noise = df.sample(300, random_state=1).copy()
noise["CustomerID"] = np.nan
junk = df.sample(60, random_state=2).copy()
junk["StockCode"] = rng.choice(["POST", "D", "M", "BANK CHARGES"], len(junk))
junk["Description"] = "POSTAGE"
bad = df.sample(20, random_state=3).copy()
bad["UnitPrice"] = 0.0
df = pd.concat([df, noise, junk, bad], ignore_index=True).sample(frac=1, random_state=0)
df = df.sort_values("InvoiceDate").reset_index(drop=True)
df.to_csv("data/sample_online_retail.csv", index=False)
print(df.shape, "->", "data/sample_online_retail.csv")
