import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.append(str(Path(__file__).resolve().parents[1] / "src"))
from make_features import build_features, NUM_COLS, CAT_COLS  # noqa: E402
from predict import load_reference, order_features  # noqa: E402
from helpers import RAW_DIR  # noqa: E402

pytestmark = pytest.mark.skipif(not (RAW_DIR / "olist_orders_dataset.csv").exists(), reason="raw csv files not found")


def raw_order(order_id, orders, items, customers):
    o = orders.loc[order_id]
    c = customers.loc[o.customer_id]
    its = items[items.order_id == order_id].sort_values("order_item_id")
    return {
        "purchase_timestamp": o.order_purchase_timestamp,
        "estimated_delivery_date": o.order_estimated_delivery_date,
        "customer_zip_code_prefix": c.customer_zip_code_prefix,
        "customer_state": c.customer_state,
        "items": its[["product_id", "seller_id", "price", "freight_value"]].to_dict("records"),
    }


def test_predict_features_match_sql():
    # the python version used for one new order must give the same features as the sql table
    feats, _ = build_features(RAW_DIR)
    feats = feats.set_index("order_id")
    orders = pd.read_csv(RAW_DIR / "olist_orders_dataset.csv").set_index("order_id")
    items = pd.read_csv(RAW_DIR / "olist_order_items_dataset.csv")
    customers = pd.read_csv(RAW_DIR / "olist_customers_dataset.csv", dtype={"customer_zip_code_prefix": str}).set_index("customer_id")
    ref = load_reference()

    rng = np.random.default_rng(1)
    ids = list(rng.choice(feats.index, 40, replace=False))
    ids += list(feats.index[feats.n_sellers > 1][:3])        # multi seller orders
    ids += list(feats.index[feats.distance_km.isna()][:3])   # zip without geolocation
    ids += list(feats.index[feats.main_category == "unknown"][:3])
    for oid in ids:
        got = order_features(raw_order(oid, orders, items, customers), ref).iloc[0]
        want = feats.loc[oid]
        for c in NUM_COLS:
            if pd.isna(want[c]):
                assert pd.isna(got[c]), (oid, c)
            else:
                assert got[c] == pytest.approx(want[c], rel=1e-6, abs=1e-9), (oid, c)
        for c in CAT_COLS:
            assert got[c] == want[c], (oid, c)
