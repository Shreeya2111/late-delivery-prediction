-- geolocation has many rows per zip prefix, take the median point per prefix
-- (a few points are outside Brazil, drop those first)
CREATE OR REPLACE TABLE zip_geo AS
SELECT
    geolocation_zip_code_prefix AS zip,
    MEDIAN(geolocation_lat) AS lat,
    MEDIAN(geolocation_lng) AS lng
FROM raw_geo
WHERE geolocation_lat BETWEEN -34 AND 6
  AND geolocation_lng BETWEEN -74 AND -34
GROUP BY geolocation_zip_code_prefix;

CREATE OR REPLACE TABLE order_geo AS
SELECT
    m.order_id,
    s.seller_state,
    s.seller_zip_code_prefix AS seller_zip,
    c.customer_state,
    c.customer_zip_code_prefix AS customer_zip,
    s.seller_state = c.customer_state AS same_state,
    -- haversine, earth radius 6371 km
    2 * 6371 * ASIN(SQRT(
        POW(SIN(RADIANS(gc.lat - gs.lat) / 2), 2)
        + COS(RADIANS(gs.lat)) * COS(RADIANS(gc.lat)) * POW(SIN(RADIANS(gc.lng - gs.lng) / 2), 2)
    )) AS distance_km
FROM order_main m
JOIN raw_sellers s ON m.main_seller_id = s.seller_id
JOIN raw_orders o ON m.order_id = o.order_id
JOIN raw_customers c ON o.customer_id = c.customer_id
LEFT JOIN zip_geo gs ON s.seller_zip_code_prefix = gs.zip
LEFT JOIN zip_geo gc ON c.customer_zip_code_prefix = gc.zip;
