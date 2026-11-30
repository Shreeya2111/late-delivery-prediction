-- one row per delivered order with valid dates
-- the promised date is a date at 00:00, so I compare calendar days.
-- delivered on the promised day counts as on time (the literal timestamp rule gave 1,292 extra late orders)
CREATE OR REPLACE TABLE orders_clean AS
SELECT
    order_id,
    customer_id,
    order_purchase_timestamp AS purchase_ts,
    order_delivered_customer_date AS delivered_ts,
    order_estimated_delivery_date AS estimated_ts,
    CAST(CAST(order_delivered_customer_date AS DATE) > CAST(order_estimated_delivery_date AS DATE) AS INTEGER) AS is_late,
    CAST(order_delivered_customer_date > order_estimated_delivery_date AS INTEGER) AS is_late_literal,
    GREATEST(date_diff('day', CAST(order_estimated_delivery_date AS DATE), CAST(order_delivered_customer_date AS DATE)), 0) AS days_late,
    date_diff('day', CAST(order_purchase_timestamp AS DATE), CAST(order_delivered_customer_date AS DATE)) AS delivery_days
FROM raw_orders
WHERE order_status = 'delivered'
  AND order_purchase_timestamp IS NOT NULL
  AND order_delivered_customer_date IS NOT NULL
  AND order_estimated_delivery_date IS NOT NULL
  AND order_delivered_customer_date >= order_purchase_timestamp
  -- need at least one item, otherwise no seller / price
  AND order_id IN (SELECT order_id FROM raw_items);
