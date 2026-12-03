# compares the snapshot features (used by the API) with predict.py (full history) on a few real test orders.
# needs data/raw/. run: python src/compare_snapshot.py
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parent))
from helpers import ROOT, RAW_DIR, TEST_START, load_features, eval_probs
from make_features import make_X, lr_inputs
from predict import load_model, load_reference, order_features, score_features
from snapshot import load_snapshot, features_from_snapshot, snapshot_history


def raw_orders(ids):
    # the raw fields of some orders, in the format predict.py takes
    orders = pd.read_csv(RAW_DIR / "olist_orders_dataset.csv").set_index("order_id")
    items = pd.read_csv(RAW_DIR / "olist_order_items_dataset.csv")
    cust = pd.read_csv(RAW_DIR / "olist_customers_dataset.csv", dtype={"customer_zip_code_prefix": str}).set_index("customer_id")
    out = {}
    for oid in ids:
        o = orders.loc[oid]
        c = cust.loc[o.customer_id]
        its = items[items.order_id == oid].sort_values("order_item_id")
        out[oid] = {
            "order_id": oid,
            "purchase_timestamp": o.order_purchase_timestamp,
            "estimated_delivery_date": o.order_estimated_delivery_date[:10],
            "customer_zip_code_prefix": c.customer_zip_code_prefix,
            "customer_state": c.customer_state,
            "items": its[["product_id", "seller_id", "price", "freight_value"]].to_dict("records"),
        }
    return out


def different(a, b):
    # names of the features that are not equal in two one-row tables
    names = []
    for c in a.columns:
        x, y = a[c].iloc[0], b[c].iloc[0]
        if pd.isna(x) and pd.isna(y):
            continue
        same = np.isclose(x, y) if isinstance(x, (int, float, np.number)) else x == y
        if not same:
            names.append(c)
    return names


def compare(n=5, seed=42):
    model, info = load_model()
    ref = load_reference()
    snap = load_snapshot()
    feats = load_features()
    test = feats[feats.purchase_ts >= TEST_START]
    ids = np.random.default_rng(seed).choice(test.order_id, n, replace=False)

    rows = []
    for oid, order in raw_orders(ids).items():
        full = order_features(order, ref)
        from_snap = features_from_snapshot(order, snap)
        # same order, but pretend it was placed exactly at the snapshot time: now both see the same history
        at_date = dict(order, purchase_timestamp=str(snap["date"]))
        full_at = order_features(at_date, ref)
        snap_at = features_from_snapshot(at_date, snap)
        rows.append({
            "order": oid[:8],
            "purchase_date": order["purchase_timestamp"][:10],
            "predict_py": score_features(full, model, info)["late_probability"],
            "snapshot": score_features(from_snap, model, info)["late_probability"],
            "features_that_differ": different(full, from_snap),
            "differ_at_snapshot_time": different(full_at, snap_at),
        })
    return rows


def staleness_on_test():
    # how much does a snapshot that is never refreshed cost on the whole test set?
    # same orders and model, only the 8 history columns are taken from the snapshot
    model, info = load_model()
    snap = load_snapshot()
    feats = load_features()
    test = feats[feats.purchase_ts >= TEST_START].reset_index(drop=True)
    old = pd.DataFrame([snapshot_history(s, r, snap) for s, r in zip(test.seller_id, test.route)])
    stale = test.copy()
    stale[old.columns] = old

    out = {}
    month = test.purchase_ts.dt.strftime("%Y-%m")
    for name, table in [("history at purchase time", test), ("snapshot of " + str(snap["date"].date()), stale)]:
        p = model.predict_proba(lr_inputs(make_X(table, info["levels"])))[:, 1]
        res = {k: round(float(v), 4) for k, v in eval_probs(test.is_late, p).items()}
        res["mean_predicted"] = round(float(p.mean()), 4)
        res["flagged_share"] = round(float((p >= info["threshold"]).mean()), 4)
        res["by_month"] = {m: {k: round(float(v), 4) for k, v in eval_probs(test.is_late[month == m], p[month == m]).items()}
                           for m in sorted(month.unique())}
        out[name] = res
    return out


if __name__ == "__main__":
    rows = compare()
    stale = staleness_on_test()
    result = {"orders": rows, "whole_test_set": stale}
    (ROOT / "reports" / "results" / "snapshot_vs_predict.json").write_text(json.dumps(result, indent=1))
    for r in rows:
        print(r["order"], r["purchase_date"], "predict.py", r["predict_py"], "| snapshot", r["snapshot"])
        print("   differ:", ", ".join(r["features_that_differ"]) or "nothing")
        print("   differ when purchase time = snapshot time:", ", ".join(r["differ_at_snapshot_time"]) or "nothing")
    print()
    for name, r in stale.items():
        print(name, {k: v for k, v in r.items() if k != "by_month"})
        for m, v in r["by_month"].items():
            print("   ", m, v)
