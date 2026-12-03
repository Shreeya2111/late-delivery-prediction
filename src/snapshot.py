# history snapshot used by the API.
# predict.py reads all the raw csv files to count past orders. A service cannot do that for every request,
# and the Kaggle data is not in git or in the docker image. So the counts are computed once, as of one date,
# and saved in small files. This is a very small version of a feature store: features are precomputed and
# would be refreshed regularly (for example every night). Between refreshes they get stale.
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.append(str(Path(__file__).resolve().parent))
from helpers import ROOT, RAW_DIR, TRAIN_END
from predict import K, load_reference, basic_features

SNAPSHOT_DIR = ROOT / "models" / "snapshot"


def build_snapshot(raw_dir=RAW_DIR, snapshot_date=TRAIN_END):
    # same "past only" rules as predict.py, with the snapshot date in place of the purchase time
    date = pd.Timestamp(snapshot_date)
    month_before = date - pd.Timedelta(days=30)
    ref = load_reference(raw_dir)

    placed = ref["placed"][ref["placed"].purchase_ts < date]
    known = ref["outcomes"][ref["outcomes"].delivered_ts < date]
    recent = known[known.delivered_ts >= month_before]

    sellers = ref["sellers"].copy()  # zip and state of every seller
    counts = {
        "placed_orders": placed.groupby("seller_id").size(),
        "placed_orders_30d": placed[placed.purchase_ts >= month_before].groupby("seller_id").size(),
        "known_orders": known.groupby("seller_id").size(),
        "known_late": known.groupby("seller_id").is_late.sum(),
    }
    for col, values in counts.items():
        sellers[col] = values.reindex(sellers.index).fillna(0).astype(int)

    routes = pd.DataFrame({
        "known_orders": known.groupby("route").size(),
        "known_late": known.groupby("route").is_late.sum(),
        "recent_orders": recent.groupby("route").size(),
        "recent_late": recent.groupby("route").is_late.sum(),
    }).fillna(0).astype(int)

    product_cols = ["product_category_name", "product_weight_g", "product_length_cm",
                    "product_height_cm", "product_width_cm"]
    info = {
        "snapshot_date": str(date),
        "global": {"known_orders": int(len(known)), "known_late": int(known.is_late.sum()),
                   "recent_orders": int(len(recent)), "recent_late": int(recent.is_late.sum())},
        "translation": ref["translation"],
    }
    # sorted so that rebuilding gives the same files
    return {
        "sellers": sellers.sort_index(),
        "routes": routes.sort_index(),
        "products": ref["products"][product_cols].sort_index(),
        "zip_geo": ref["zip_geo"].sort_index(),
        "info": info,
    }


def save_snapshot(snap, folder=SNAPSHOT_DIR):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for name in ["sellers", "routes", "products", "zip_geo"]:
        snap[name].to_parquet(folder / f"{name}.parquet")
    (folder / "info.json").write_text(json.dumps(snap["info"], indent=1, sort_keys=True))


def load_snapshot(folder=SNAPSHOT_DIR):
    folder = Path(folder)
    snap = {name: pd.read_parquet(folder / f"{name}.parquet") for name in ["sellers", "routes", "products", "zip_geo"]}
    snap["info"] = json.loads((folder / "info.json").read_text())
    snap["translation"] = snap["info"]["translation"]
    snap["date"] = pd.Timestamp(snap["info"]["snapshot_date"])
    return snap


def snapshot_history(seller, route, snap):
    # same formulas as history_features in predict.py, but from the saved counts
    s = snap["sellers"].loc[seller]
    g_counts = snap["info"]["global"]
    g = g_counts["known_late"] / g_counts["known_orders"] if g_counts["known_orders"] else 0.1
    if route in snap["routes"].index:
        r = snap["routes"].loc[route]
    else:
        r = {"known_orders": 0, "known_late": 0, "recent_orders": 0, "recent_late": 0}
    r_prior = (r["known_late"] + K * g) / (r["known_orders"] + K)
    return {
        "seller_prior_orders": int(s["placed_orders"]),
        "seller_prior_late_rate": (s["known_late"] + K * g) / (s["known_orders"] + K),
        "seller_orders_30d": int(s["placed_orders_30d"]),
        "route_known_orders": int(r["known_orders"]),
        "route_prior_late_rate": r_prior,
        "route_recent_orders_30d": int(r["recent_orders"]),
        "route_recent_late_rate_30d": (r["recent_late"] + K * r_prior) / (r["recent_orders"] + K),
        "global_recent_late_rate_30d": (g_counts["recent_late"] + K * g) / (g_counts["recent_orders"] + K),
    }


def features_from_snapshot(order, snap):
    row, seller, route, _ = basic_features(order, snap)
    row.update(snapshot_history(seller, route, snap))
    return pd.DataFrame([row])


if __name__ == "__main__":
    snap = build_snapshot()
    save_snapshot(snap)
    size = sum(f.stat().st_size for f in SNAPSHOT_DIR.iterdir())
    print("snapshot date", snap["info"]["snapshot_date"], "| sellers", len(snap["sellers"]), "| routes", len(snap["routes"]),
          "| products", len(snap["products"]), "| zips", len(snap["zip_geo"]), f"| {size / 1e6:.2f} MB")
