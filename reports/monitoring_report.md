# Monitoring report

A replay of historical Olist months, one month at a time. It is not a live system. Only delivered orders are in the data. Written by `monitoring/monitor.py`, where the flag rules are listed at the top.

Rules: PSI up to 0.10 ok, up to 0.20 warning, above that alert. Late rate and calibration gap: up to 2 points ok, up to 3 warning, above that alert.

Score and feature flags are available when the orders arrive. Late rate, calibration, PR-AUC and ROC-AUC have to wait for delivery: the last column of the outcome tables says how many days after purchase 95% of that month's orders had arrived (for the last months this is too low, because orders still on the way when the data ends are not in it).

## Backtest: same recipe trained before 2018, replayed on Jan-May 2018

- score PSI alert: 2018-01, 2018-02, 2018-03, 2018-04
- order feature PSI alert: none
- history feature PSI alert: 2018-01, 2018-02, 2018-03, 2018-04, 2018-05
- late rate alert: 2018-02, 2018-03
- calibration alert: 2018-01, 2018-02, 2018-03, 2018-04

### Flags

| month | score PSI | order features | history features | late rate | calibration |
|---|---|---|---|---|---|
| 2018-01 | alert | ok | alert | ok | alert |
| 2018-02 | alert | ok | alert | alert | alert |
| 2018-03 | alert | warning | alert | alert | alert |
| 2018-04 | alert | ok | alert | ok | alert |
| 2018-05 | ok | warning | alert | ok | ok |

### Outcomes

| month | orders | late rate | training | avg predicted | PR-AUC | lift | ROC-AUC | days to label 95% |
|---|---|---|---|---|---|---|---|---|
| 2018-01 | 7,069 | 5.7% | 5.7% | 10.0% | 0.121 | 2.12 | 0.689 | 32 |
| 2018-02 | 6,555 | 14.1% | 5.7% | 6.8% | 0.271 | 1.92 | 0.710 | 39 |
| 2018-03 | 7,003 | 19.0% | 5.7% | 9.4% | 0.298 | 1.57 | 0.659 | 39 |
| 2018-04 | 6,798 | 4.5% | 5.7% | 17.9% | 0.121 | 2.68 | 0.750 | 27 |
| 2018-05 | 6,749 | 6.6% | 5.7% | 6.4% | 0.132 | 2.01 | 0.690 | 26 |

### PSI values

| month | score | promised_days | distance_km | freight_ratio | total_price | seller_prior_late_rate | global_recent_late_rate_30d | route_known_orders |
|---|---|---|---|---|---|---|---|---|
| 2018-01 | 0.41 | 0.10 | 0.01 | 0.00 | 0.01 | 1.56 | 8.28 | 0.54 |
| 2018-02 | 0.25 | 0.04 | 0.00 | 0.01 | 0.01 | 1.15 | 6.72 | 1.20 |
| 2018-03 | 0.80 | 0.14 | 0.01 | 0.01 | 0.01 | 1.51 | 8.28 | 0.68 |
| 2018-04 | 1.83 | 0.04 | 0.02 | 0.01 | 0.01 | 3.00 | 8.28 | 0.71 |
| 2018-05 | 0.02 | 0.19 | 0.03 | 0.02 | 0.01 | 3.31 | 8.28 | 0.74 |

## Deployed v1 model, months after its training period

- score PSI alert: 2018-07, 2018-08
- order feature PSI alert: 2018-05 (18-31), 2018-06, 2018-07, 2018-08
- history feature PSI alert: 2018-05 (18-31), 2018-06, 2018-07, 2018-08
- late rate alert: 2018-06, 2018-07
- calibration alert: 2018-05 (18-31), 2018-06, 2018-07, 2018-08

### Flags

| month | score PSI | order features | history features | late rate | calibration |
|---|---|---|---|---|---|
| 2018-05 (18-31) | ok | alert | alert | warning | alert |
| 2018-06 | ok | alert | alert | alert | alert |
| 2018-07 | alert | alert | alert | alert | alert |
| 2018-08 | alert | alert | alert | ok | alert |

### Outcomes

| month | orders | late rate | training | avg predicted | PR-AUC | lift | ROC-AUC | days to label 95% |
|---|---|---|---|---|---|---|---|---|
| 2018-05 (18-31) | 2,029 | 5.0% | 7.6% | 8.0% | 0.139 | 2.79 | 0.759 | 24 |
| 2018-06 | 6,096 | 1.2% | 7.6% | 7.0% | 0.048 | 4.13 | 0.758 | 20 |
| 2018-07 | 6,156 | 3.4% | 7.6% | 15.3% | 0.090 | 2.65 | 0.669 | 21 |
| 2018-08 | 6,351 | 6.2% | 7.6% | 18.3% | 0.127 | 2.05 | 0.683 | 16 |

### PSI values

| month | score | promised_days | distance_km | freight_ratio | total_price | seller_prior_late_rate | global_recent_late_rate_30d | route_known_orders |
|---|---|---|---|---|---|---|---|---|
| 2018-05 (18-31) | 0.06 | 0.39 | 0.08 | 0.01 | 0.01 | 1.58 | 7.12 | 1.45 |
| 2018-06 | 0.01 | 0.29 | 0.01 | 0.01 | 0.01 | 1.67 | 6.81 | 1.15 |
| 2018-07 | 0.64 | 0.37 | 0.01 | 0.02 | 0.01 | 1.37 | 3.70 | 1.11 |
| 2018-08 | 1.24 | 1.36 | 0.05 | 0.01 | 0.01 | 0.94 | 2.66 | 0.70 |

## Reading the flags

The history features (past counts and recent rates) are above the PSI line in every month, because counts only grow and the recent rate takes very few values inside one month. As alarms they are useless in this form.

![late rate](figures/monitor_late_rate.png)

![psi](figures/monitor_psi.png)

## What happens when an alert fires
Nothing is automatic. This is the order I would work in:
1. Investigate. Which flag, which month, which segment (state, route, seller)? Is it one week or the whole month?
2. Check the data pipeline first: missing or duplicated orders, a changed column or unit, a late or stale
   history snapshot, a new category that the model treats as "other".
3. If the data is right and the world changed, retrain the same recipe on a recent window.
4. Recalibrate on the latest labelled weeks and choose the threshold again. In my v2 work, calibrating on the
   previous month made things worse, so this has to be checked and not assumed.
5. Before releasing, compare the new model with the current one on the most recent labelled period that was
   not used for training. Release only if it is better by a rule written down in advance, and keep the old
   model so I can go back to it.
No automatic retraining is built.
