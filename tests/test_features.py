import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.append(str(Path(__file__).resolve().parents[1] / "src"))
from make_features import build_features, build_extra  # noqa: E402
from helpers import RAW_DIR  # noqa: E402

HISTORY_COLS = ["seller_prior_orders", "seller_orders_30d", "seller_prior_late_rate",
                "route_known_orders", "route_prior_late_rate", "route_recent_orders_30d",
                "route_recent_late_rate_30d", "global_recent_late_rate_30d"]

# ---------- tiny hand made dataset ----------
# columns: order_id, status, purchase, estimated, delivered, items [(seller, price)], customer zip
T = pd.Timestamp
ORDERS = [
    ("o1", "delivered", "2018-01-01 10:00", "2018-01-10", "2018-01-05 12:00", [("A", 100)]),
    ("o2", "delivered", "2018-01-02 10:00", "2018-01-10", "2018-01-12 09:00", [("A", 100)]),
    ("o3", "delivered", "2018-01-03 10:00", "2018-01-12", "2018-01-12 15:00", [("A", 100)]),  # same day as promised
    ("oc", "canceled", "2018-01-04 10:00", "2018-01-15", None, [("A", 100)]),
    ("o4", "delivered", "2018-01-06 10:00", "2018-01-18", "2018-01-20 10:00", [("A", 100)]),
    ("m1", "delivered", "2018-01-08 10:00", "2018-01-30", "2018-01-14 10:00", [("A", 10), ("B", 50)]),
    ("o5", "delivered", "2018-01-13 10:00", "2018-01-25", "2018-01-25 08:00", [("A", 100)]),
    ("o6", "delivered", "2018-01-21 10:00", "2018-02-01", "2018-02-05 10:00", [("A", 100)]),
    ("o7", "delivered", "2018-01-21 10:00", "2018-02-01", "2018-02-03 10:00", [("A", 100)]),  # same timestamp as o6
    ("b1", "delivered", "2018-01-01 08:00", "2018-01-03", "2018-01-04 10:00", [("B", 100)]),
    ("b2", "delivered", "2018-01-10 08:00", "2018-01-20", "2018-01-15 10:00", [("B", 100)]),
    ("nd", "delivered", "2018-01-09 08:00", "2018-01-20", None, [("A", 100)]),  # delivered but no date -> dropped
    # old order, delivered more than 30 days before o6: counts for all-time rates, not for the 30 day ones
    ("z1", "delivered", "2017-11-01 08:00", "2017-11-10", "2017-11-20 10:00", [("B", 100)]),
]


def write_mini_raw(folder, orders=ORDERS):
    folder.mkdir(exist_ok=True)
    rows, items, custs = [], [], []
    handling = {"A": 2, "B": 1}  # days from approval to carrier, by main seller
    for oid, status, pur, est, dlv, its in orders:
        approved = T(pur) + pd.Timedelta(hours=1)
        carrier = approved + pd.Timedelta(days=handling[max(its, key=lambda x: x[1])[0]])
        rows.append(dict(order_id=oid, customer_id="c_" + oid, order_status=status,
                         order_purchase_timestamp=pur + ":00", order_approved_at=str(approved),
                         order_delivered_carrier_date=None if dlv is None else str(carrier),
                         order_delivered_customer_date=None if dlv is None else dlv + ":00",
                         order_estimated_delivery_date=est + " 00:00:00"))
        custs.append(dict(customer_id="c_" + oid, customer_unique_id="u_" + oid,
                          customer_zip_code_prefix="30000", customer_city="x", customer_state="MG"))
        for k, (s, price) in enumerate(its, 1):
            items.append(dict(order_id=oid, order_item_id=k, product_id="p1", seller_id=s,
                              shipping_limit_date="2018-01-01 00:00:00", price=price, freight_value=10))
    pd.DataFrame(rows).to_csv(folder / "olist_orders_dataset.csv", index=False)
    pd.DataFrame(items).to_csv(folder / "olist_order_items_dataset.csv", index=False)
    pd.DataFrame(custs).to_csv(folder / "olist_customers_dataset.csv", index=False)
    pd.DataFrame([dict(seller_id="A", seller_zip_code_prefix="01000", seller_city="sp", seller_state="SP"),
                  dict(seller_id="B", seller_zip_code_prefix="20000", seller_city="rio", seller_state="RJ")]
                 ).to_csv(folder / "olist_sellers_dataset.csv", index=False)
    pd.DataFrame([dict(product_id="p1", product_category_name="beleza_saude", product_name_lenght=10,
                       product_description_lenght=10, product_photos_qty=1, product_weight_g=500,
                       product_length_cm=10, product_height_cm=10, product_width_cm=10)]
                 ).to_csv(folder / "olist_products_dataset.csv", index=False)
    pd.DataFrame([dict(product_category_name="beleza_saude", product_category_name_english="health_beauty")]
                 ).to_csv(folder / "product_category_name_translation.csv", index=False)
    # several rows per zip prefix, like the real file, plus one point outside brazil
    geo = [("01000", -23.5, -46.6), ("01000", -23.7, -46.8), ("01000", 40.0, -3.0),
           ("20000", -22.9, -43.2), ("30000", -19.9, -43.9)]
    pd.DataFrame([dict(geolocation_zip_code_prefix=z, geolocation_lat=a, geolocation_lng=b,
                       geolocation_city="x", geolocation_state="x") for z, a, b in geo]
                 ).to_csv(folder / "olist_geolocation_dataset.csv", index=False)


def reference_history(orders, row):
    # slow and simple version of the history features, loops over all orders
    oid, status, pur, est, dlv, its = row
    pur = T(pur)
    main_seller = lambda o: max(o[5], key=lambda x: x[1])[0]
    route = lambda o: {"A": "SP", "B": "RJ"}[main_seller(o)] + ">MG"
    seller = main_seller(row)
    placed = [o for o in orders if main_seller(o) == seller and T(o[2]) < pur]
    delivered = [o for o in orders if o[1] == "delivered" and o[4] is not None and T(o[4]) < pur]
    recent = [o for o in delivered if T(o[4]) > pur - pd.Timedelta(days=30)]
    is_late = lambda o: int(T(o[4]).normalize() > T(o[3]))
    g = np.mean([is_late(o) for o in delivered]) if delivered else 0.1
    mine = [o for o in delivered if main_seller(o) == seller]
    late = sum(is_late(o) for o in mine)
    same_route = [o for o in delivered if route(o) == route(row)]
    r_prior = (sum(is_late(o) for o in same_route) + 10 * g) / (len(same_route) + 10)
    r_recent = [o for o in recent if route(o) == route(row)]
    g_recent = (sum(is_late(o) for o in recent) + 10 * g) / (len(recent) + 10)
    return {
        "seller_prior_orders": len(placed),
        "seller_orders_30d": len([o for o in placed if T(o[2]) >= pur - pd.Timedelta(days=30)]),
        "seller_prior_late_rate": (late + 10 * g) / (len(mine) + 10),
        "route_known_orders": len(same_route),
        "route_prior_late_rate": r_prior,
        "route_recent_orders_30d": len(r_recent),
        "route_recent_late_rate_30d": (sum(is_late(o) for o in r_recent) + 10 * r_prior) / (len(r_recent) + 10),
        "global_recent_late_rate_30d": g_recent,
    }


V2_COLS = ["seller_handling_days", "route_median_days_90d", "seller_backlog_7d",
           "seller_recent_late_rate_90d", "promise_slack_days"]


def reference_v2(orders, row, hist):
    # slow version of the v2 features. hist = the v1 reference values of the same order
    oid, status, pur, est, dlv, its = row
    pur = T(pur)
    main_seller = lambda o: max(o[5], key=lambda x: x[1])[0]
    route = lambda o: {"A": "SP", "B": "RJ"}[main_seller(o)] + ">MG"
    handling = {"A": 2.0, "B": 1.0}
    seller = main_seller(row)
    known = [o for o in orders if o[1] == "delivered" and o[4] is not None and T(o[4]) < pur]
    is_late = lambda o: int(T(o[4]).normalize() > T(o[3]))
    days = lambda o: (T(o[4]).normalize() - T(o[2]).normalize()).days
    g_mean = np.mean([handling[main_seller(o)] for o in known]) if known else 3.0
    mine = [o for o in known if main_seller(o) == seller]
    same_route = [o for o in known if route(o) == route(row)]
    if same_route:
        t0 = max(T(o[4]) for o in same_route)
        med = float(np.median([days(o) for o in same_route if T(o[4]) >= t0 - pd.Timedelta(days=90)]))
    else:
        med = np.nan
    old = [o for o in mine if T(o[4]) < pur - pd.Timedelta(days=90)]
    promised = (T(est).normalize() - pur.normalize()).days
    placed7 = [o for o in orders if main_seller(o) == seller and pur - pd.Timedelta(days=7) <= T(o[2]) < pur]
    return {
        "seller_handling_days": (sum(handling[seller] for _ in mine) + 10 * g_mean) / (len(mine) + 10),
        "route_median_days_90d": med,
        "seller_backlog_7d": len(placed7),
        "seller_recent_late_rate_90d": (sum(is_late(o) for o in mine) - sum(is_late(o) for o in old) + 10 * hist["seller_prior_late_rate"])
                                       / (len(mine) - len(old) + 10),
        "promise_slack_days": promised - med,
    }


@pytest.fixture(scope="module")
def mini_extra(tmp_path_factory):
    folder = tmp_path_factory.mktemp("mini_raw_v2")
    write_mini_raw(folder)
    return build_extra(folder).set_index("order_id")


def test_mini_v2_by_hand(mini, mini_extra):
    # o6: seller A, 21 Jan 10:00
    # backlog: nothing was placed by seller A between 14 Jan 10:00 and 21 Jan 10:00 (o5 is 13 Jan)
    assert mini_extra.loc["o6", "seller_backlog_7d"] == 0
    # o5 (13 Jan 10:00): o4 (6 Jan 10:00, exactly 7 days before) and the order without date (9 Jan) -> 2
    assert mini_extra.loc["o5", "seller_backlog_7d"] == 2
    # handling: seller A delivered o1..o4, 2 days each -> sum 8, n 4. all sellers: 4 orders of 1 day, 4 of 2 days -> mean 1.5
    assert mini_extra.loc["o6", "seller_handling_days"] == pytest.approx((8 + 10 * 1.5) / (4 + 10))
    # route SP>MG delivered before 21 Jan: o1 4 days, o2 10 days, o3 9 days, o4 14 days -> median 9.5
    assert mini_extra.loc["o6", "route_median_days_90d"] == pytest.approx(9.5)
    assert mini_extra.loc["o6", "promise_slack_days"] == pytest.approx(11 - 9.5)
    # seller late rate in the last 90 days: 2 late of 4, long run rate 0.5 -> (2 + 5) / 14
    assert mini_extra.loc["o6", "seller_recent_late_rate_90d"] == pytest.approx(0.5)
    # very first order of a route: no median yet
    assert np.isnan(mini_extra.loc["o1", "route_median_days_90d"])


def test_mini_v2_matches_reference(mini, mini_extra):
    for row in ORDERS:
        if row[0] not in mini.index:
            continue
        hist = reference_history(ORDERS, row)
        ref = reference_v2(ORDERS, row, hist)
        for k, v in ref.items():
            got = mini_extra.loc[row[0], k]
            if pd.isna(v):
                assert pd.isna(got), (row[0], k)
            else:
                assert got == pytest.approx(v), (row[0], k)


@pytest.fixture(scope="module")
def mini(tmp_path_factory):
    folder = tmp_path_factory.mktemp("mini_raw")
    write_mini_raw(folder)
    feats, shift1 = build_features(folder)
    return feats.set_index("order_id")


def test_mini_one_row_per_order(mini):
    assert mini.index.is_unique
    # canceled order and the delivered order without a date are dropped
    assert set(mini.index) == {"o1", "o2", "o3", "o4", "m1", "o5", "o6", "o7", "b1", "b2", "z1"}


def test_mini_target(mini):
    assert mini.loc["o1", "is_late"] == 0
    assert mini.loc["o2", "is_late"] == 1
    assert mini.loc["o2", "days_late"] == 2
    # arrived on the promised day at 15:00, counts as on time but the literal rule says late
    assert mini.loc["o3", "is_late"] == 0
    assert mini.loc["o3", "is_late_literal"] == 1
    assert mini.loc["b2", "is_late"] == 0


def test_mini_multi_seller_order(mini):
    assert mini.loc["m1", "n_sellers"] == 2
    assert mini.loc["m1", "n_items"] == 2
    assert mini.loc["m1", "seller_id"] == "B"  # most expensive item


def test_mini_history_by_hand(mini):
    # o4: o1, o2, o3 and the canceled order were placed before it (canceled orders still count as volume)
    assert mini.loc["o4", "seller_prior_orders"] == 4
    assert mini.loc["o4", "seller_orders_30d"] == 4
    # o6 and o7 have the same timestamp, they must not count each other
    # (o1, o2, o3, canceled, o4, nd, o5 = 7, the order without a delivery date was still placed)
    assert mini.loc["o6", "seller_prior_orders"] == 7
    assert mini.loc["o7", "seller_prior_orders"] == 7
    # o6: by 21 Jan only o1, o2, o3, o4 are delivered for seller A (2 late).
    # all sellers: z1(late) b1(late) o1 b2 m1 o2(late) o3 o4(late) = 8 orders, 4 late
    expected = (2 + 10 * 4 / 8) / (4 + 10)
    assert mini.loc["o6", "seller_prior_late_rate"] == pytest.approx(expected)
    # last 30 days only: z1 (delivered 20 Nov) is out, 7 orders and 3 late are left
    assert mini.loc["o6", "global_recent_late_rate_30d"] == pytest.approx((3 + 10 * 4 / 8) / (7 + 10))
    # o4 was placed on 6 Jan, only o1 was delivered for seller A at that time
    # o5's lateness (o5 is later) and o2's lateness (delivered 12 Jan) are not known yet
    g = 2 / 3  # z1 late, b1 late, o1 not late
    assert mini.loc["o4", "seller_prior_late_rate"] == pytest.approx((0 + 10 * g) / (1 + 10))


def test_mini_history_matches_reference(mini):
    for row in ORDERS:
        if row[0] not in mini.index:
            continue
        ref = reference_history(ORDERS, row)
        for k, v in ref.items():
            assert mini.loc[row[0], k] == pytest.approx(v), (row[0], k)


def test_mini_future_outcome_does_not_change_past_features(tmp_path):
    # change the outcome of o6 / o7 (delivered after everything else). Earlier orders must not change.
    changed = []
    for o in ORDERS:
        if o[0] in ("o6", "o7"):
            o = (*o[:4], "2018-03-30 10:00", o[5])
        changed.append(o)
    write_mini_raw(tmp_path, changed)
    after, _ = build_features(tmp_path)
    before = pd.DataFrame()
    base = tmp_path.parent / "base_raw"
    write_mini_raw(base)
    before, _ = build_features(base)
    a = after.set_index("order_id").loc[["o1", "o2", "o3", "o4", "m1", "o5", "b1", "b2", "z1"], HISTORY_COLS]
    b = before.set_index("order_id").loc[a.index, HISTORY_COLS]
    pd.testing.assert_frame_equal(a, b)


# ---------- real data ----------
needs_data = pytest.mark.skipif(not (RAW_DIR / "olist_orders_dataset.csv").exists(),
                                reason="raw csv files not found in data/raw")


@pytest.fixture(scope="module")
def real():
    feats, _ = build_features(RAW_DIR)
    return feats.set_index("order_id")


@needs_data
def test_real_unique_rows(real):
    orders = pd.read_csv(RAW_DIR / "olist_orders_dataset.csv")
    ok = orders[(orders.order_status == "delivered") & orders.order_delivered_customer_date.notna()]
    assert real.index.is_unique
    assert len(real) == len(ok)  # every delivered order with a date has items, so none lost


@needs_data
def test_real_target_hand_checked(real):
    # checked by eye in olist_orders_dataset.csv
    assert real.loc["e481f51cbdc54678b7cc49136f2d6af7", "is_late"] == 0  # delivered 10 Oct, promised 18 Oct
    assert real.loc["c3bc950aed66e7b8176ffb5223639f03", "is_late"] == 1  # delivered 17 Apr, promised 16 Apr
    assert real.loc["c3bc950aed66e7b8176ffb5223639f03", "days_late"] == 1
    assert real.loc["1b3190b2dfa9d789e1f14c05b647a14a", "days_late"] == 188  # delivered 19 Sep, promised 15 Mar
    # delivered 14 Dec 08:03, promised 14 Dec -> on time by calendar day
    assert real.loc["c776863a93dc0740c6e7d78104b21413", "is_late"] == 0
    assert real.loc["c776863a93dc0740c6e7d78104b21413", "is_late_literal"] == 1
    # 5 items from 2 sellers -> still one row
    assert real.loc["14b01335f19b97fce1437168032ae388", "n_items"] == 5
    assert real.loc["14b01335f19b97fce1437168032ae388", "n_sellers"] == 2


@needs_data
def test_real_target_matches_pandas(real):
    o = pd.read_csv(RAW_DIR / "olist_orders_dataset.csv", parse_dates=[
        "order_delivered_customer_date", "order_estimated_delivery_date"]).set_index("order_id")
    o = o.loc[real.index]
    expected = (o.order_delivered_customer_date.dt.normalize() > o.order_estimated_delivery_date).astype(int)
    assert (expected.values == real["is_late"].values).all()


@needs_data
def test_real_history_does_not_use_future(real, tmp_path):
    # push every delivery that happens after T 100 days later. at time T none of these outcomes were known,
    # so features of orders purchased before T must stay the same
    cut = pd.Timestamp("2017-12-01")
    for f in RAW_DIR.glob("*.csv"):
        if f.name != "olist_orders_dataset.csv":
            (tmp_path / f.name).symlink_to(f)
    o = pd.read_csv(RAW_DIR / "olist_orders_dataset.csv")
    d = pd.to_datetime(o["order_delivered_customer_date"])
    later = d >= cut
    o.loc[later, "order_delivered_customer_date"] = (d[later] + pd.Timedelta(days=100)).dt.strftime("%Y-%m-%d %H:%M:%S")
    o.to_csv(tmp_path / "olist_orders_dataset.csv", index=False)
    changed, _ = build_features(tmp_path)
    changed = changed.set_index("order_id")
    early = real.index[real["purchase_ts"] < cut]
    pd.testing.assert_frame_equal(real.loc[early, HISTORY_COLS], changed.loc[early, HISTORY_COLS])
    # the v2 features too
    extra_real = build_extra(RAW_DIR).set_index("order_id")
    extra_changed = build_extra(tmp_path).set_index("order_id")
    pd.testing.assert_frame_equal(extra_real.loc[early], extra_changed.loc[early])
    # sanity check: the later orders did change, so the test can fail
    late_rows = real.index[real["purchase_ts"] >= cut + pd.Timedelta(days=200)]
    assert (real.loc[late_rows, "seller_prior_late_rate"] != changed.loc[late_rows, "seller_prior_late_rate"]).any()


@needs_data
def test_real_history_matches_slow_reference(real):
    # recompute seller history by brute force for 200 random orders
    rng = np.random.default_rng(0)
    pick = rng.choice(real.index, 200, replace=False)
    d = real.reset_index()
    for oid in pick:
        r = real.loc[oid]
        known = d[(d.delivered_ts < r.purchase_ts)]
        g = known.is_late.mean() if len(known) else 0.1
        mine = known[known.seller_id == r.seller_id]
        expected = (mine.is_late.sum() + 10 * g) / (len(mine) + 10)
        assert r.seller_prior_late_rate == pytest.approx(expected)
        # same for the route and the last 30 days
        route = known[known.route == r.route]
        r_prior = (route.is_late.sum() + 10 * g) / (len(route) + 10)
        assert r.route_prior_late_rate == pytest.approx(r_prior)
        recent = known[known.delivered_ts > r.purchase_ts - pd.Timedelta(days=30)]
        r_recent = recent[recent.route == r.route]
        assert r.route_recent_orders_30d == len(r_recent)
        assert r.route_recent_late_rate_30d == pytest.approx((r_recent.is_late.sum() + 10 * r_prior) / (len(r_recent) + 10))
        assert r.global_recent_late_rate_30d == pytest.approx((recent.is_late.sum() + 10 * g) / (len(recent) + 10))


@needs_data
def test_real_v2_matches_slow_reference(real):
    # brute force for 100 random orders: handling time, route median, backlog, recent seller late rate
    extra = build_extra(RAW_DIR).set_index("order_id")
    raw = pd.read_csv(RAW_DIR / "olist_orders_dataset.csv", parse_dates=["order_approved_at", "order_delivered_carrier_date"]).set_index("order_id")
    d = real.join(raw[["order_approved_at", "order_delivered_carrier_date"]])
    hand = (d.order_delivered_carrier_date - d.order_approved_at).dt.total_seconds() / 86400
    d["handling"] = hand.where(hand >= 0).clip(upper=30)
    placed = pd.read_csv(RAW_DIR / "olist_order_items_dataset.csv")
    all_orders = pd.read_csv(RAW_DIR / "olist_orders_dataset.csv", parse_dates=["order_purchase_timestamp"]).set_index("order_id")
    # main seller of every order (most expensive item, first one if tied)
    main = placed.sort_values(["order_id", "price", "order_item_id"], ascending=[True, False, True]).groupby("order_id").head(1).set_index("order_id")
    all_orders["seller_id"] = main.seller_id
    all_orders = all_orders.dropna(subset=["seller_id"])
    rng = np.random.default_rng(3)
    for oid in rng.choice(real.index, 100, replace=False):
        r = d.loc[oid]
        known = d[d.delivered_ts < r.purchase_ts]
        g_mean = known.handling.mean() if known.handling.count() else 3.0  # start value of the sql
        mine = known[known.seller_id == r.seller_id]
        expected = (mine.handling.sum() + 10 * g_mean) / (mine.handling.count() + 10)
        assert extra.loc[oid, "seller_handling_days"] == pytest.approx(expected)
        route = known[known.route == r.route]
        if len(route):
            t0 = route.delivered_ts.max()
            med = route[route.delivered_ts >= t0 - pd.Timedelta(days=90)].delivery_days.median()
            assert extra.loc[oid, "route_median_days_90d"] == pytest.approx(med)
        else:
            assert pd.isna(extra.loc[oid, "route_median_days_90d"])
        s = all_orders[(all_orders.seller_id == r.seller_id) & (all_orders.order_purchase_timestamp >= r.purchase_ts - pd.Timedelta(days=7))
                       & (all_orders.order_purchase_timestamp < r.purchase_ts)]
        assert extra.loc[oid, "seller_backlog_7d"] == len(s)
        old = mine[mine.delivered_ts < r.purchase_ts - pd.Timedelta(days=90)]
        n90 = len(mine) - len(old)
        late90 = mine.is_late.sum() - old.is_late.sum()
        assert extra.loc[oid, "seller_recent_late_rate_90d"] == pytest.approx((late90 + 10 * r.seller_prior_late_rate) / (n90 + 10))
