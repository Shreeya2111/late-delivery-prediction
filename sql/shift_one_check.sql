-- only for comparison, NOT used in the final features.
-- the simple "shifted by one" version: seller late rate over earlier PURCHASED orders.
-- the earlier order may still be on its way, so its lateness was not known yet (small leak).
CREATE OR REPLACE TABLE history_shift_one AS
SELECT
    f.order_id,
    (COALESCE(SUM(f.is_late) OVER w, 0) + 10 * h.global_prior_late_rate)
        / (COUNT(*) OVER w + 10) AS seller_prior_late_rate_shift1
FROM features f
JOIN history h ON f.order_id = h.order_id
WINDOW w AS (PARTITION BY f.seller_id ORDER BY f.purchase_ts, f.order_id
             ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING);
