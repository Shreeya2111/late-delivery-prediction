# writes a small made up copy of the raw csv files (same file and column names as the Kaggle data).
# used by tests that must also run on GitHub, where the real data is not available.
# can also be run by hand: python tests/make_fixture.py some_folder
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SELLERS = [("s1", "01000", "SP"), ("s2", "20000", "RJ"), ("s3", "30000", "MG"), ("s4", "01000", "SP")]
CUSTOMERS = [("01000", "SP"), ("20000", "RJ"), ("30000", "MG")]
PRODUCTS = [("p1", "beleza_saude", 500, 10), ("p2", "brinquedos", 1500, 20), ("p3", None, 200, 15)]
GEO = {"01000": (-23.5, -46.6), "20000": (-22.9, -43.2), "30000": (-19.9, -43.9)}


def write_fixture(folder, n_orders=300, seed=42):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    orders, items, customers = [], [], []
    for i in range(n_orders):
        oid = f"o{i:04d}"
        purchase = pd.Timestamp("2018-01-01") + pd.Timedelta(hours=int(rng.integers(0, 150 * 24)))
        approved = purchase + pd.Timedelta(hours=1)
        carrier = approved + pd.Timedelta(days=int(rng.integers(1, 4)))
        delivered = purchase + pd.Timedelta(days=int(rng.integers(3, 30)))
        estimated = purchase.normalize() + pd.Timedelta(days=int(rng.integers(10, 25)))
        status = "canceled" if i % 29 == 0 else "delivered"
        zip_code, state = CUSTOMERS[int(rng.integers(len(CUSTOMERS)))]
        orders.append(dict(order_id=oid, customer_id="c" + oid, order_status=status,
                           order_purchase_timestamp=purchase, order_approved_at=approved,
                           order_delivered_carrier_date=carrier if status == "delivered" else None,
                           order_delivered_customer_date=delivered if status == "delivered" else None,
                           order_estimated_delivery_date=estimated))
        customers.append(dict(customer_id="c" + oid, customer_unique_id="u" + oid,
                              customer_zip_code_prefix=zip_code, customer_city="x", customer_state=state))
        for k in range(1, 2 + int(rng.random() < 0.2)):
            items.append(dict(order_id=oid, order_item_id=k, product_id=PRODUCTS[int(rng.integers(len(PRODUCTS)))][0],
                              seller_id=SELLERS[int(rng.integers(len(SELLERS)))][0], shipping_limit_date="2018-01-01",
                              price=float(rng.integers(20, 300)), freight_value=float(rng.integers(5, 40))))

    def save(rows, name):
        pd.DataFrame(rows).to_csv(folder / name, index=False)

    save(orders, "olist_orders_dataset.csv")
    save(items, "olist_order_items_dataset.csv")
    save(customers, "olist_customers_dataset.csv")
    save([dict(seller_id=s, seller_zip_code_prefix=z, seller_city="x", seller_state=st) for s, z, st in SELLERS],
         "olist_sellers_dataset.csv")
    save([dict(product_id=p, product_category_name=c, product_name_lenght=10, product_description_lenght=10,
               product_photos_qty=1, product_weight_g=w, product_length_cm=side, product_height_cm=side,
               product_width_cm=side) for p, c, w, side in PRODUCTS], "olist_products_dataset.csv")
    save([dict(product_category_name="beleza_saude", product_category_name_english="health_beauty"),
          dict(product_category_name="brinquedos", product_category_name_english="toys")],
         "product_category_name_translation.csv")
    save([dict(geolocation_zip_code_prefix=z, geolocation_lat=a, geolocation_lng=b, geolocation_city="x",
               geolocation_state="x") for z, (a, b) in GEO.items()], "olist_geolocation_dataset.csv")


if __name__ == "__main__":
    write_fixture(sys.argv[1])
