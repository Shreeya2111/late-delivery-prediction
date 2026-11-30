-- final table, one row per order
CREATE OR REPLACE TABLE features AS
SELECT
    c.order_id,
    c.purchase_ts,
    c.estimated_ts,
    -- columns below are NOT features, only for target / analysis
    c.delivered_ts,
    c.is_late,
    c.is_late_literal,
    c.days_late,
    c.delivery_days,
    m.main_seller_id AS seller_id,

    -- promise and calendar (all known when the order is placed)
    date_diff('day', CAST(c.purchase_ts AS DATE), CAST(c.estimated_ts AS DATE)) AS promised_days,
    isodow(c.purchase_ts) AS purchase_weekday,
    hour(c.purchase_ts) AS purchase_hour,
    month(c.purchase_ts) AS purchase_month,
    CAST(isodow(c.purchase_ts) >= 6 AS INTEGER) AS is_weekend,
    -- TODO: a real holiday calendar (carnival, mother's day...), I only flagged the two I could think of
    -- black friday 2017 was 24 Nov, I take the week around it
    CAST(CAST(c.purchase_ts AS DATE) BETWEEN DATE '2017-11-20' AND DATE '2017-11-26' AS INTEGER) AS is_black_friday_week,
    CAST(CAST(c.purchase_ts AS DATE) BETWEEN DATE '2017-12-10' AND DATE '2017-12-24' AS INTEGER) AS is_xmas_rush,

    -- geography
    g.distance_km,
    CAST(g.same_state AS INTEGER) AS same_state,
    g.seller_state,
    g.customer_state,
    g.seller_state || '>' || g.customer_state AS route,

    -- basket
    a.n_items,
    a.n_sellers,
    a.total_price,
    a.total_freight,
    a.freight_ratio,
    a.total_weight_g,
    a.total_volume_cm3,
    m.main_category,

    -- history (past orders only, see seller_history.sql)
    h.seller_prior_orders,
    h.seller_prior_late_rate,
    h.seller_orders_30d,
    h.route_known_orders,
    h.route_prior_late_rate,
    h.route_recent_orders_30d,
    h.route_recent_late_rate_30d,
    h.global_recent_late_rate_30d
FROM orders_clean c
JOIN order_main m ON c.order_id = m.order_id
JOIN order_items_agg a ON c.order_id = a.order_id
JOIN order_geo g ON c.order_id = g.order_id
JOIN history h ON c.order_id = h.order_id
ORDER BY c.purchase_ts, c.order_id;
