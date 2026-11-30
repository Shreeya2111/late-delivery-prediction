-- seller / route history. Only past information goes in here, otherwise this leaks the future.
-- two kinds of "past":
--   * volume features: an order that was placed earlier is known at purchase time (any status)
--   * late rate: an earlier order only counts once it was DELIVERED before this purchase time,
--     because before that we do not know if it was late

CREATE OR REPLACE TABLE placed AS
SELECT o.order_id,
       o.order_purchase_timestamp AS purchase_ts,
       m.main_seller_id AS seller_id,
       g.seller_state || '>' || g.customer_state AS route
FROM raw_orders o
JOIN order_main m ON o.order_id = m.order_id
JOIN order_geo g ON o.order_id = g.order_id;

-- frame ends 1 microsecond before the current row, so same-timestamp orders are not counted
CREATE OR REPLACE TABLE seller_volume AS
SELECT order_id,
       COUNT(*) OVER (PARTITION BY seller_id ORDER BY purchase_ts
           RANGE BETWEEN UNBOUNDED PRECEDING AND INTERVAL 1 MICROSECOND PRECEDING) AS seller_prior_orders,
       COUNT(*) OVER (PARTITION BY seller_id ORDER BY purchase_ts
           RANGE BETWEEN INTERVAL 30 DAYS PRECEDING AND INTERVAL 1 MICROSECOND PRECEDING) AS seller_orders_30d
FROM placed;

-- outcomes known at delivery time
CREATE OR REPLACE TABLE outcomes AS
SELECT c.delivered_ts, c.is_late, m.main_seller_id AS seller_id,
       g.seller_state || '>' || g.customer_state AS route
FROM orders_clean c
JOIN order_main m ON c.order_id = m.order_id
JOIN order_geo g ON c.order_id = g.order_id;

-- running totals ordered by delivery time (ties share the same running total)
CREATE OR REPLACE TABLE seller_cum AS
SELECT seller_id, delivered_ts, COUNT(*) OVER w AS cum_n, SUM(is_late) OVER w AS cum_late
FROM outcomes
WINDOW w AS (PARTITION BY seller_id ORDER BY delivered_ts);

CREATE OR REPLACE TABLE route_cum AS
SELECT route, delivered_ts, COUNT(*) OVER w AS cum_n, SUM(is_late) OVER w AS cum_late
FROM outcomes
WINDOW w AS (PARTITION BY route ORDER BY delivered_ts);

CREATE OR REPLACE TABLE global_cum AS
SELECT delivered_ts, COUNT(*) OVER w AS cum_n, SUM(is_late) OVER w AS cum_late
FROM outcomes
WINDOW w AS (ORDER BY delivered_ts);

-- ASOF join: for each order take the latest running total with delivered_ts before the purchase time
-- smoothing: (late + 10 * overall rate) / (n + 10), the overall rate is also past only
-- "30d" columns: running total now minus running total 30 days ago = deliveries in the last 30 days
CREATE OR REPLACE TABLE history AS
WITH joined AS (
    SELECT p.order_id,
           v.seller_prior_orders,
           v.seller_orders_30d,
           COALESCE(sc.cum_n, 0) AS seller_known_orders,
           COALESCE(sc.cum_late, 0) AS seller_known_late,
           COALESCE(rc.cum_n, 0) AS route_known_orders,
           COALESCE(rc.cum_late, 0) AS route_known_late,
           COALESCE(rc.cum_n, 0) - COALESCE(rc30.cum_n, 0) AS route_recent_n,
           COALESCE(rc.cum_late, 0) - COALESCE(rc30.cum_late, 0) AS route_recent_late,
           COALESCE(gc.cum_n, 0) - COALESCE(gc30.cum_n, 0) AS global_recent_n,
           COALESCE(gc.cum_late, 0) - COALESCE(gc30.cum_late, 0) AS global_recent_late,
           -- 0.1 is an arbitrary start value, only used for the first few orders in 2016
           COALESCE(gc.cum_late * 1.0 / gc.cum_n, 0.1) AS global_prior_late_rate
    FROM placed p
    JOIN seller_volume v ON p.order_id = v.order_id
    ASOF LEFT JOIN seller_cum sc ON p.seller_id = sc.seller_id AND p.purchase_ts > sc.delivered_ts
    ASOF LEFT JOIN route_cum rc ON p.route = rc.route AND p.purchase_ts > rc.delivered_ts
    ASOF LEFT JOIN route_cum rc30 ON p.route = rc30.route AND p.purchase_ts - INTERVAL 30 DAYS > rc30.delivered_ts
    ASOF LEFT JOIN global_cum gc ON p.purchase_ts > gc.delivered_ts
    ASOF LEFT JOIN global_cum gc30 ON p.purchase_ts - INTERVAL 30 DAYS > gc30.delivered_ts
),
rates AS (
    SELECT *,
           (route_known_late + 10 * global_prior_late_rate) / (route_known_orders + 10) AS route_prior_late_rate
    FROM joined
)
SELECT order_id,
       seller_prior_orders,
       seller_orders_30d,
       seller_known_orders,
       (seller_known_late + 10 * global_prior_late_rate) / (seller_known_orders + 10) AS seller_prior_late_rate,
       route_known_orders,
       route_prior_late_rate,
       route_recent_n AS route_recent_orders_30d,
       -- recent route rate is pulled towards the route's own long run rate
       (route_recent_late + 10 * route_prior_late_rate) / (route_recent_n + 10) AS route_recent_late_rate_30d,
       (global_recent_late + 10 * global_prior_late_rate) / (global_recent_n + 10) AS global_recent_late_rate_30d,
       global_prior_late_rate
FROM rates;
