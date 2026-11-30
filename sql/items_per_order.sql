-- item level table with product info and english category
CREATE OR REPLACE TABLE items_enriched AS
SELECT
    i.order_id,
    i.order_item_id,
    i.seller_id,
    i.price,
    i.freight_value,
    p.product_weight_g,
    p.product_length_cm * p.product_height_cm * p.product_width_cm AS volume_cm3,
    -- missing category -> 'unknown', no translation -> keep the portuguese name
    COALESCE(t.product_category_name_english, p.product_category_name, 'unknown') AS category
FROM raw_items i
LEFT JOIN raw_products p ON i.product_id = p.product_id
LEFT JOIN raw_translation t ON p.product_category_name = t.product_category_name;

-- main seller / category = the most expensive item of the order
CREATE OR REPLACE TABLE order_main AS
SELECT order_id, seller_id AS main_seller_id, category AS main_category
FROM (
    SELECT order_id, seller_id, category,
           ROW_NUMBER() OVER (PARTITION BY order_id ORDER BY price DESC, order_item_id) AS rn
    FROM items_enriched
)
WHERE rn = 1;

CREATE OR REPLACE TABLE order_items_agg AS
SELECT
    order_id,
    COUNT(*) AS n_items,
    COUNT(DISTINCT seller_id) AS n_sellers,
    SUM(price) AS total_price,
    SUM(freight_value) AS total_freight,
    SUM(freight_value) / NULLIF(SUM(price), 0) AS freight_ratio,
    -- if one product has no dimensions the total is unknown, not a partial sum
    CASE WHEN COUNT(product_weight_g) < COUNT(*) THEN NULL ELSE SUM(product_weight_g) END AS total_weight_g,
    CASE WHEN COUNT(volume_cm3) < COUNT(*) THEN NULL ELSE SUM(volume_cm3) END AS total_volume_cm3
FROM items_enriched
GROUP BY order_id;
