import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.append(str(Path(__file__).resolve().parents[1] / "src"))
from helpers import RAW_DIR, TRAIN_END  # noqa: E402
from predict import load_reference, order_features  # noqa: E402
from snapshot import build_snapshot, save_snapshot, load_snapshot, features_from_snapshot  # noqa: E402
from make_fixture import write_fixture  # noqa: E402

DATE = pd.Timestamp("2018-04-01")


def new_order(seller, customer_zip, state, product="p1", when=DATE):
    return {
        "purchase_timestamp": str(when),
        "estimated_delivery_date": str((when + pd.Timedelta(days=15)).date()),
        "customer_zip_code_prefix": customer_zip,
        "customer_state": state,
        "items": [{"product_id": product, "seller_id": seller, "price": 80.0, "freight_value": 12.0}],
    }


ORDERS = [new_order("s1", "20000", "RJ"), new_order("s2", "01000", "SP", "p2"),
          new_order("s3", "30000", "MG", "p3"), new_order("s4", "20000", "RJ", "p2")]


def assert_same(a, b):
    pd.testing.assert_frame_equal(a[sorted(a.columns)], b[sorted(b.columns)], check_dtype=False)


@pytest.fixture(scope="module")
def raw(tmp_path_factory):
    folder = tmp_path_factory.mktemp("fixture_raw")
    write_fixture(folder)
    return folder


@pytest.fixture(scope="module")
def saved(raw, tmp_path_factory):
    # build, save and load again, like the real script and the API do
    folder = tmp_path_factory.mktemp("fixture_snapshot")
    save_snapshot(build_snapshot(raw, DATE), folder)
    return load_snapshot(folder)


def test_snapshot_matches_predict_at_snapshot_time(raw, saved):
    # for an order placed exactly at the snapshot time both versions see the same history
    ref = load_reference(raw)
    for order in ORDERS:
        assert_same(features_from_snapshot(order, saved), order_features(order, ref))


def test_snapshot_ignores_later_outcomes(raw, tmp_path):
    # move every delivery after the snapshot date far into the future, the snapshot must not change
    write_fixture(tmp_path)
    orders = pd.read_csv(tmp_path / "olist_orders_dataset.csv", parse_dates=["order_delivered_customer_date"])
    later = orders.order_delivered_customer_date >= DATE
    assert later.any()
    orders.loc[later, "order_delivered_customer_date"] += pd.Timedelta(days=100)
    orders.to_csv(tmp_path / "olist_orders_dataset.csv", index=False)

    before, after = build_snapshot(raw, DATE), build_snapshot(tmp_path, DATE)
    assert before["info"]["global"] == after["info"]["global"]
    pd.testing.assert_frame_equal(before["sellers"], after["sellers"])
    pd.testing.assert_frame_equal(before["routes"], after["routes"])


def test_snapshot_counts_by_hand(raw, saved):
    # count one seller directly from the csv files
    orders = pd.read_csv(raw / "olist_orders_dataset.csv", parse_dates=["order_purchase_timestamp", "order_delivered_customer_date"])
    items = pd.read_csv(raw / "olist_order_items_dataset.csv")
    main = items.sort_values(["order_id", "price", "order_item_id"], ascending=[True, False, True]).groupby("order_id").head(1)
    mine = orders.merge(main[["order_id", "seller_id"]]).query("seller_id == 's1'")
    row = saved["sellers"].loc["s1"]
    assert row.placed_orders == (mine.order_purchase_timestamp < DATE).sum()
    assert row.known_orders == (mine.order_delivered_customer_date < DATE).sum()


# ---------- real data ----------
needs_data = pytest.mark.skipif(not (RAW_DIR / "olist_orders_dataset.csv").exists(), reason="raw csv files not found")


@needs_data
def test_committed_snapshot_is_up_to_date():
    # the files in models/snapshot must be what the script builds from the raw data
    fresh, committed = build_snapshot(RAW_DIR, TRAIN_END), load_snapshot()
    assert fresh["info"] == committed["info"]
    for name in ["sellers", "routes", "products", "zip_geo"]:
        pd.testing.assert_frame_equal(fresh[name], committed[name], check_dtype=False, check_index_type=False)


@needs_data
def test_real_snapshot_matches_predict_at_snapshot_time():
    from compare_snapshot import raw_orders
    from helpers import load_features

    ref, snap = load_reference(), load_snapshot()
    feats = load_features() if (RAW_DIR.parent / "processed" / "features.parquet").exists() else None
    if feats is None:
        pytest.skip("run src/make_features.py first")
    ids = np.random.default_rng(7).choice(feats.order_id[feats.purchase_ts >= snap["date"]], 20, replace=False)
    for order in raw_orders(ids).values():
        order = dict(order, purchase_timestamp=str(snap["date"]))
        assert_same(features_from_snapshot(order, snap), order_features(order, ref))
