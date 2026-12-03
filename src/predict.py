import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parent))
from make_features import NUM_COLS, CAT_COLS, connect, run_sql, make_X, lr_inputs
from helpers import ROOT, RAW_DIR, haversine_km

K = 10  # smoothing, same as in sql/seller_history.sql


def load_reference(raw_dir=RAW_DIR):
    # TODO: this reruns all the sql on every call, a real service would keep the history tables updated
    # the tables built by the sql files are reused for the history (all past orders)
    con = connect(raw_dir)
    run_sql(con)
    ref = {
        "placed": con.execute("SELECT seller_id, purchase_ts FROM placed").df(),
        "outcomes": con.execute("SELECT delivered_ts, is_late, seller_id, route FROM outcomes").df(),
        "zip_geo": con.execute("SELECT zip, lat, lng FROM zip_geo").df().set_index("zip"),
        "sellers": con.execute("SELECT seller_id, seller_zip_code_prefix AS zip, seller_state AS state FROM raw_sellers").df().set_index("seller_id"),
        "products": con.execute("SELECT * FROM raw_products").df().set_index("product_id"),
        "translation": con.execute("SELECT * FROM raw_translation").df().set_index("product_category_name").product_category_name_english.to_dict(),
    }
    return ref


def basic_features(order, ref):
    # everything that comes from the order itself plus fixed lookups (sellers, products, zips)
    # order = raw fields known when the customer places the order
    ts = pd.Timestamp(order["purchase_timestamp"])
    est = pd.Timestamp(order["estimated_delivery_date"])
    items = pd.DataFrame(order["items"])

    # main item = most expensive, first one if tied (same rule as the sql)
    items["pos"] = range(len(items))
    items = items.sort_values(["price", "pos"], ascending=[False, True])
    main = items.iloc[0]
    seller = main["seller_id"]
    sel = ref["sellers"].loc[seller]
    cust_state = order["customer_state"]

    # products: category, weight, volume
    prod = ref["products"].reindex(items["product_id"])
    cat = prod["product_category_name"].iloc[0]
    if pd.isna(cat):
        category = "unknown"
    else:
        category = ref["translation"].get(cat, cat)
    weight = prod["product_weight_g"].values
    volume = (prod["product_length_cm"] * prod["product_height_cm"] * prod["product_width_cm"]).values
    total_price = items["price"].sum()
    total_freight = items["freight_value"].sum()

    # distance between seller zip and customer zip
    zg = ref["zip_geo"]
    cz = order["customer_zip_code_prefix"]
    if sel["zip"] in zg.index and cz in zg.index:
        distance = haversine_km(zg.loc[sel["zip"], "lat"], zg.loc[sel["zip"], "lng"], zg.loc[cz, "lat"], zg.loc[cz, "lng"])
    else:
        distance = np.nan

    row = {
        "promised_days": (est.normalize() - ts.normalize()).days,
        "purchase_weekday": ts.isoweekday(),
        "purchase_hour": ts.hour,
        "purchase_month": ts.month,
        "is_weekend": int(ts.isoweekday() >= 6),
        "is_black_friday_week": int(pd.Timestamp("2017-11-20") <= ts.normalize() <= pd.Timestamp("2017-11-26")),
        "is_xmas_rush": int(pd.Timestamp("2017-12-10") <= ts.normalize() <= pd.Timestamp("2017-12-24")),
        "distance_km": distance,
        "same_state": int(sel["state"] == cust_state),
        "n_items": len(items),
        "n_sellers": items["seller_id"].nunique(),
        "total_price": total_price,
        "total_freight": total_freight,
        "freight_ratio": total_freight / total_price if total_price > 0 else np.nan,
        # if one product has no dimensions the total is unknown
        "total_weight_g": np.nan if np.isnan(weight).any() else weight.sum(),
        "total_volume_cm3": np.nan if np.isnan(volume).any() else volume.sum(),
        "seller_state": sel["state"],
        "customer_state": cust_state,
        "main_category": category,
    }
    return row, seller, f"{sel['state']}>{cust_state}", ts


def history_features(seller, route, ts, ref):
    # history, only orders before this purchase time (outcome known = delivered before)
    placed = ref["placed"]
    mine_placed = placed[(placed.seller_id == seller) & (placed.purchase_ts < ts)]
    out = ref["outcomes"]
    known = out[out.delivered_ts < ts]
    g = known.is_late.mean() if len(known) else 0.1
    mine = known[known.seller_id == seller]
    r_all = known[known.route == route]
    recent = known[known.delivered_ts >= ts - pd.Timedelta(days=30)]
    r_recent = recent[recent.route == route]
    r_prior = (r_all.is_late.sum() + K * g) / (len(r_all) + K)

    return {
        "seller_prior_orders": len(mine_placed),
        "seller_prior_late_rate": (mine.is_late.sum() + K * g) / (len(mine) + K),
        "seller_orders_30d": int((mine_placed.purchase_ts >= ts - pd.Timedelta(days=30)).sum()),
        "route_known_orders": len(r_all),
        "route_prior_late_rate": r_prior,
        "route_recent_orders_30d": len(r_recent),
        "route_recent_late_rate_30d": (r_recent.is_late.sum() + K * r_prior) / (len(r_recent) + K),
        "global_recent_late_rate_30d": (recent.is_late.sum() + K * g) / (len(recent) + K),
    }


def order_features(order, ref):
    row, seller, route, ts = basic_features(order, ref)
    row.update(history_features(seller, route, ts, ref))
    return pd.DataFrame([row])


def load_model():
    info = json.load(open(ROOT / "models" / "model_info.json"))
    model = joblib.load(ROOT / "models" / "lr.joblib")
    return model, info


def score_order(order, ref=None, model_and_info=None):
    ref = ref or load_reference()
    model, info = model_and_info or load_model()
    return score_features(order_features(order, ref), model, info)


def score_features(feats, model, info):
    X = lr_inputs(make_X(feats, info["levels"]))
    p = float(model.predict_proba(X)[:, 1][0])
    return {"late_probability": round(p, 4), "flag_high_risk": p >= info["threshold"], "threshold": info["threshold"]}


if __name__ == "__main__":
    # example order, ids exist in the olist data. Put your own order in the same format.
    example = {
        "purchase_timestamp": "2018-06-12 14:30:00",
        "estimated_delivery_date": "2018-07-02",
        "customer_zip_code_prefix": "20021",
        "customer_state": "RJ",
        "items": [{"product_id": "aca2eb7d00ea1a7b8ebd4e68314663af", "seller_id": "955fee9216a65b617aa5c0531780ce60", "price": 69.9, "freight_value": 13.08}],
    }
    if len(sys.argv) > 1:
        example = json.load(open(sys.argv[1]))
    print(score_order(example))
