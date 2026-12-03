from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SQL_DIR = ROOT / "sql"

# view name -> (csv file, columns that must stay text, e.g. zip prefixes with leading zeros)
RAW_TABLES = {
    "raw_orders": ("olist_orders_dataset.csv", []),
    "raw_items": ("olist_order_items_dataset.csv", []),
    "raw_products": ("olist_products_dataset.csv", []),
    "raw_sellers": ("olist_sellers_dataset.csv", ["seller_zip_code_prefix"]),
    "raw_customers": ("olist_customers_dataset.csv", ["customer_zip_code_prefix"]),
    "raw_geo": ("olist_geolocation_dataset.csv", ["geolocation_zip_code_prefix"]),
    "raw_translation": ("product_category_name_translation.csv", []),
    "raw_reviews": ("olist_order_reviews_dataset.csv", []),
}

SQL_FILES = [
    "clean_orders.sql",
    "items_per_order.sql",
    "geo_distance.sql",
    "seller_history.sql",
    "base_features.sql",
    "shift_one_check.sql",
    "seller_history_v2.sql",
]

NUM_COLS = [
    "promised_days", "purchase_weekday", "purchase_hour", "purchase_month", "is_weekend",
    "is_black_friday_week", "is_xmas_rush", "distance_km", "same_state",
    "n_items", "n_sellers", "total_price", "total_freight", "freight_ratio",
    "total_weight_g", "total_volume_cm3",
    "seller_prior_orders", "seller_prior_late_rate", "seller_orders_30d",
    "route_known_orders", "route_prior_late_rate",
    "route_recent_orders_30d", "route_recent_late_rate_30d", "global_recent_late_rate_30d",
]
# route (410 levels) is not a model feature, route_prior_late_rate already carries that information
CAT_COLS = ["seller_state", "customer_state", "main_category"]
RARE_MIN = 200  # categories with fewer train orders become "other"
TARGET = "is_late"


def connect(raw_dir):
    import duckdb  # imported here so that the API image does not need duckdb

    raw_dir = Path(raw_dir)
    con = duckdb.connect()
    for name, (fname, text_cols) in RAW_TABLES.items():
        path = raw_dir / fname
        if not path.exists():
            continue
        types = ", ".join(f"'{c}': 'VARCHAR'" for c in text_cols)
        types = f", types={{{types}}}" if text_cols else ""
        con.execute(f"CREATE VIEW {name} AS SELECT * FROM read_csv('{path}', header=true{types})")
    return con


def run_sql(con):
    for f in SQL_FILES:
        con.execute((SQL_DIR / f).read_text())


def build_features(raw_dir):
    con = connect(raw_dir)
    run_sql(con)
    feats = con.execute("SELECT * FROM features").df()
    shift1 = con.execute("SELECT * FROM history_shift_one").df()
    return feats, shift1


def build_extra(raw_dir):
    # extra features of v2 (sql/07), one row per order
    con = connect(raw_dir)
    run_sql(con)
    return con.execute("SELECT * FROM features_v2_extra").df()


if __name__ == "__main__":
    out = ROOT / "data" / "processed"
    out.mkdir(parents=True, exist_ok=True)
    con = connect(ROOT / "data" / "raw")
    run_sql(con)
    feats = con.execute("SELECT * FROM features").df()
    feats.to_parquet(out / "features.parquet", index=False)
    con.execute("SELECT * FROM history_shift_one").df().to_parquet(out / "history_shift_one.parquet", index=False)
    con.execute("SELECT * FROM features_v2_extra").df().to_parquet(out / "features_v2_extra.parquet", index=False)
    print(feats.shape, feats[TARGET].mean())


def get_cat_levels(train):
    levels = {}
    for c in CAT_COLS:
        vc = train[c].value_counts()
        levels[c] = sorted(vc[vc >= RARE_MIN].index)
    return levels


def make_X(df, levels, num_cols=None):
    X = df[num_cols or NUM_COLS].copy()
    for c in CAT_COLS:
        s = df[c].where(df[c].isin(levels[c]), "other")
        X[c] = pd.Categorical(s, categories=levels[c] + ["other"])
    return X


CAL_COLS = ["purchase_weekday", "purchase_hour", "purchase_month"]

# v2: extra past-only features (sql/07) and the feature sets compared in notebook 6
V2_EXTRA = ["seller_handling_days", "route_median_days_90d", "seller_backlog_7d",
            "seller_recent_late_rate_90d", "promise_slack_days"]
# counts that only grow with time (or the month) can act as a clock, F2 leaves them out
PROXY_COLS = ["route_known_orders", "seller_prior_orders", "route_recent_orders_30d", "purchase_month"]
FEATURE_SETS = {
    "F0": NUM_COLS,
    "F1": NUM_COLS + V2_EXTRA,
    "F2": [c for c in NUM_COLS + V2_EXTRA if c not in PROXY_COLS],
    "F3": [c for c in NUM_COLS if c not in PROXY_COLS],
}


def lr_inputs(X):
    # logistic regression one-hot encodes the categories and the calendar columns, so they become strings
    X = X.copy()
    for c in CAL_COLS + CAT_COLS:
        if c in X:
            X[c] = X[c].astype(str)
    return X
