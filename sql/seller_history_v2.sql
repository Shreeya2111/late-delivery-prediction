-- extra history features for v2. same rule as seller_history.sql: only orders DELIVERED before this purchase time.

-- handling time = approval -> carrier pick up, in days. negative or missing values are treated as unknown, long ones are capped
CREATE OR REPLACE TABLE outcomes_v2 AS
SELECT c.delivered_ts, c.is_late, c.delivery_days,
       m.main_seller_id AS seller_id,
       g.seller_state || '>' || g.customer_state AS route,
       CASE WHEN o.order_approved_at IS NULL OR o.order_delivered_carrier_date IS NULL THEN NULL
            WHEN o.order_delivered_carrier_date < o.order_approved_at THEN NULL
            ELSE LEAST(date_diff('second', o.order_approved_at, o.order_delivered_carrier_date) / 86400.0, 30) END AS handling_days
FROM orders_clean c
JOIN raw_orders o ON c.order_id = o.order_id
JOIN order_main m ON c.order_id = m.order_id
JOIN order_geo g ON c.order_id = g.order_id;

-- running totals by delivery time
CREATE OR REPLACE TABLE seller_handling_cum AS
SELECT seller_id, delivered_ts,
       SUM(handling_days) OVER w AS cum_sum, COUNT(handling_days) OVER w AS cum_n
FROM outcomes_v2
WINDOW w AS (PARTITION BY seller_id ORDER BY delivered_ts);

CREATE OR REPLACE TABLE global_handling_cum AS
SELECT delivered_ts, SUM(handling_days) OVER w AS cum_sum, COUNT(handling_days) OVER w AS cum_n
FROM outcomes_v2
WINDOW w AS (ORDER BY delivered_ts);

-- median delivery time of the route over the 90 days before the last delivery that happened before the purchase
CREATE OR REPLACE TABLE route_median90 AS
SELECT route, delivered_ts,
       CAST(MEDIAN(delivery_days) OVER w AS DOUBLE) AS med90
FROM outcomes_v2
WINDOW w AS (PARTITION BY route ORDER BY delivered_ts RANGE BETWEEN INTERVAL 90 DAYS PRECEDING AND CURRENT ROW);

-- seller backlog = orders placed in the 7 days before (any status, known at purchase time)
CREATE OR REPLACE TABLE seller_backlog AS
SELECT order_id,
       COUNT(*) OVER (PARTITION BY seller_id ORDER BY purchase_ts
           RANGE BETWEEN INTERVAL 7 DAYS PRECEDING AND INTERVAL 1 MICROSECOND PRECEDING) AS seller_backlog_7d
FROM placed;

CREATE OR REPLACE TABLE history_v2_raw AS
SELECT f.order_id,
       f.promised_days,
       b.seller_backlog_7d,
       -- smoothed average handling time of the seller, pulled towards the overall average
       -- 3 days is an arbitrary start value for the first few orders in 2016
       (COALESCE(sh.cum_sum, 0) + 10 * COALESCE(gh.cum_sum / NULLIF(gh.cum_n, 0), 3.0)) / (COALESCE(sh.cum_n, 0) + 10) AS seller_handling_days,
       rm.med90 AS route_median_days_90d,
       -- seller late rate over the last 90 days of known deliveries, pulled towards the long run rate of the seller
       (COALESCE(sc.cum_late, 0) - COALESCE(sc90.cum_late, 0) + 10 * h.seller_prior_late_rate)
           / (COALESCE(sc.cum_n, 0) - COALESCE(sc90.cum_n, 0) + 10) AS seller_recent_late_rate_90d
FROM features f
JOIN history h ON f.order_id = h.order_id
JOIN placed p ON f.order_id = p.order_id
JOIN seller_backlog b ON f.order_id = b.order_id
ASOF LEFT JOIN seller_handling_cum sh ON p.seller_id = sh.seller_id AND p.purchase_ts > sh.delivered_ts
ASOF LEFT JOIN global_handling_cum gh ON p.purchase_ts > gh.delivered_ts
ASOF LEFT JOIN route_median90 rm ON p.route = rm.route AND p.purchase_ts > rm.delivered_ts
ASOF LEFT JOIN seller_cum sc ON p.seller_id = sc.seller_id AND p.purchase_ts > sc.delivered_ts
ASOF LEFT JOIN seller_cum sc90 ON p.seller_id = sc90.seller_id AND p.purchase_ts - INTERVAL 90 DAYS > sc90.delivered_ts;

CREATE OR REPLACE TABLE features_v2_extra AS
SELECT order_id, seller_handling_days, route_median_days_90d, seller_backlog_7d, seller_recent_late_rate_90d,
       -- how much room the promise leaves compared with what the route normally needs
       promised_days - route_median_days_90d AS promise_slack_days
FROM history_v2_raw
ORDER BY order_id;
