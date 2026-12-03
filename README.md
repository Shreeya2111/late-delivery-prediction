# Predicting late deliveries (Olist)

[![tests](../../actions/workflows/tests.yml/badge.svg)](../../actions/workflows/tests.yml)

For this project I wanted to see how well I can predict, at the moment a customer places an order, whether it will arrive after the date that was promised to them. My second question was how much a late delivery hurts the review score.

What I found, in short:
- Late orders get much worse reviews: 2.27 stars on average against 4.29 for orders that arrive on time.
- Predicting lateness at purchase time is hard. My best model gets a PR-AUC of 0.102 on the last three months, a random guess gets 0.036. It is okay for ranking orders by risk, but not much more than that.
- My first experiment looked a lot better (PR-AUC 0.387), but that was leakage and not skill. I kept it in the notebook to show the difference.

## Data
I used the [Olist Brazilian E-Commerce dataset](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce) from Kaggle (about 100k orders from 2016 to 2018). Download it and put the 9 csv files in `data/raw/`. They are not in the repo.

Data: Olist Brazilian E-Commerce Public Dataset (Kaggle), licensed CC BY-NC-SA 4.0. The files in `models/snapshot/` are aggregates and lookup tables derived from it and are shared under the same licence, for non-commercial use.

## What I did
First I checked the data (`notebooks/1_cleaning_and_checks.ipynb`): duplicate zip prefixes, missing dates, orders with several sellers, untranslated categories, several reviews per order, very long delivery times. I kept only delivered orders with valid dates, which leaves 96,470 orders.

The target is `is_late`: the order arrived on a day after the promised day. The promised date is stored as a date at 00:00, so if I compared timestamps, 1,292 orders that arrived on the promised day would count as late. I compare calendar days instead. That gives 6.77% late orders (8.11% with the timestamp rule).

The features are built with DuckDB SQL (files in `sql/`), one row per order, and only use things I know when the order is placed: promised days, weekday/hour/month, Black Friday and Christmas flags, distance between seller and customer (haversine on zip prefix medians), same state, basket info (items, price, freight, weight, volume, main category) and the history of the seller and the route.

Then EDA and the review impact (`2_eda`), models (`4_models`), SHAP and recommendations (`5_shap_and_business`). The models are a majority baseline, logistic regression, LightGBM (random search with time-series CV) and a PyTorch MLP with embeddings and early stopping.

## How I avoided leakage
- I only use information from purchase time. Approval, carrier and delivery dates are not features.
- The past late rate of a seller (or route) only uses orders that were already delivered before this order was placed. An order from yesterday has no known outcome yet. It is done with SQL window functions and an ASOF join in `sql/seller_history.sql`, and the rate is smoothed towards the overall rate (also from the past only).
- The test set is a time split: train on purchases before 2018-05-18, test on purchases from 2018-06-01. There is a 14 day gap because labels are only known after delivery. Tuning and the threshold use time-series CV inside the training part.
- The tests in `tests/` check one row per order, the target on orders I checked by hand, a slow brute-force version of the history features, and that pushing all deliveries after a date 100 days later does not change the features of earlier orders.

The leakage experiment, with the same LightGBM settings in every row:

| setup | PR-AUC | ROC-AUC | base rate |
|---|---|---|---|
| random split + seller late rate over all data (leaky) | 0.387 | 0.848 | 0.068 |
| random split + past-only seller rate | 0.326 | 0.811 | 0.068 |
| time split + seller late rate over all data (leaky) | 0.134 | 0.758 | 0.036 |
| time split + "shifted by one" seller rate | 0.064 | 0.645 | 0.036 |
| time split + past-only seller rate (correct) | 0.061 | 0.611 | 0.036 |

Most of the jump comes from the random split (orders from the same weeks end up in both train and test), the rest from the seller rate that includes the future.

## Results
Test set: 18,603 orders from June to August 2018, 672 of them late, base rate 3.6%.

| model | PR-AUC | ROC-AUC | Brier |
|---|---|---|---|
| majority baseline | 0.036 | 0.500 | 0.036 |
| logistic regression (final) | 0.102 | 0.737 | 0.052 |
| LightGBM (tuned) | 0.049 | 0.523 | 0.038 |
| MLP with embeddings (3 seeds averaged) | 0.067 | 0.647 | 0.047 |

I have to be honest about how I picked the final model. Before looking at the test set I had decided to take the model with the best time-series CV score. That rule picked LightGBM (CV PR-AUC 0.230 against 0.219 for logistic regression), but on the test months LightGBM is close to random. So I switched to logistic regression after I had seen the test results. That means its test score is a bit optimistic, because it is the best of three on the same data. All three are in the table.

The MLP did not beat the others. I think this is not unusual for tabular data with about 75k rows, but I did not run an experiment to prove why. All models over-predict on the test months (average predicted probability between 0.07 and 0.14 when only 3.6% were late), because the late rate was 7.6% in training. So I would only trust the scores for ranking.

I also tried a threshold with a made-up cost of 5 for a missed late order and 1 for a false alarm. The threshold from cross-validation (0.115) flags 44% of the test orders and costs more than flagging nobody. With 3:1 the threshold (0.45) flags 3.4% with precision 17% and recall 16%, which is still not better than doing nothing. So the model is not good enough for a flag-and-act rule with these costs.

### Why CV and the test set disagreed
![drift](reports/figures/drift_check.png)

The late rate jumps between 1% and 19% from month to month. The CV folds (Jan to May 2018) include the Feb/Mar 2018 spike, the test months are calm. The promised window got shorter in the test months (median 21 days against 24), but if the relation between promised days and lateness from training had still held, the test late rate would have been 7.0% and not 3.6%. Deliveries also got faster (median 7 days against 11). I do not know what caused any of this. LightGBM's ranking even flipped in August (ROC-AUC 0.38).

![reviews](reports/figures/reviews_late_vs_ontime.png)
![pr and calibration](reports/figures/pr_calibration.png)
![shap](reports/figures/shap_top_features.png)
![simulation](reports/figures/promise_extension_sim.png)

## Impact on reviews
The mean review score is 4.29 for on-time orders and 2.27 for late ones, and 1-2 star reviews are 9.3% against 62.4%. I also ran an OLS of the review score on lateness with controls (price, freight ratio, promised days, items, weight, state, category, month). Being late goes with -2.0 points (95% CI -2.04 to -1.96, 95,808 orders). Orders 1-3 days late are about 1.0 point lower, 4-7 days about 2.2 lower, and after about a week it does not get worse.
The review comparison uses the 95,824 modelled orders that have a review, and the regression uses 95,808 of them because 16 orders have no product weight, which is one of the controls.
This is only an association. Late orders may also differ in things I cannot see (damaged goods, bad seller service), and only customers who wrote a review are in the data.

## What drives lateness
From SHAP on the logistic regression: short promised windows (10 days or less) push the risk up the most, then distance between seller and customer, and the destination states RJ, BA and ES (SP and MG push it down). Seller and route history matter too. The biggest features by size are counts that grow with time (route order counts, month), which I read as stand-ins for time and not as real business drivers.

## Recommendations
1. Make the promise longer only for the riskiest orders. In the test months the top 10% by predicted risk held 31.5% of the late orders (212 of 672). Adding 5 days to their promise would have avoided 137 late orders (20%) for +0.5 days on the average promise. At the same average added time, a change for everyone avoids fewer orders (141 against 190 at +1 day on average), but at +2 days on average the change for everyone is as good or better. This assumes customers do not buy less when the promise is longer, which I could not measure.
2. Look at the shortest promises (10 days or less). They were late in 11.6% of the test orders. I did not simulate a change, so this is something to test.
3. Fix delays of 4 days or more first. Their review penalty (about -2.2 and worse) is more than twice the one for 1-3 days (about -1.0). This is from the observational estimate.
4. Watch segments over time instead of keeping a fixed blacklist. The route SP>RJ has 8.5% of the orders but 17.6% of the late ones over the whole period, yet 63% of its late orders (since June 2017) are in three months (Nov 2017, Feb and Mar 2018). Sellers and routes that were the worst in the training period were not worse than average in the test months (rank correlation of their late rates about 0).

## Second try (v2): it does not beat v1
After v1 I tried to improve the model (`notebooks/6_second_try.ipynb`, `sql/seller_history_v2.sql`, `src/walk_forward.py`). v1 is untouched and v2 is next to it.

For v2 I froze the test window (June to August 2018) and made every choice with walk-forward validation on the months before it: train on everything earlier (same 14 day gap) and predict Jan, Feb, Mar, Apr and May 1-17 2018. I wrote the decision rule in the notebook before running anything. The metric is the mean over those months of lift (PR-AUC divided by that month's base rate), and a change is only kept if it is at least 0.10 better and better in at least 3 of the 5 months. I scored the test window once, at the end. One thing I cannot undo: I had already seen the test results of v1 when I designed v2, so the ideas were not blind.

Walk-forward validation, mean lift (v1 logistic regression = 2.415):

| idea | result | decision |
|---|---|---|
| 5 new past-only features (seller handling time, route median delivery time over 90 days, seller backlog over 7 days, seller late rate over 90 days, promise slack = promised days minus route median days) | 2.523 (+0.108, better in 4 of 5 months) | adopted |
| remove the time-proxy columns (route order counts, month) | 2.368 | rejected (costs 0.155) |
| delivery-time regression (LightGBM or ridge on log delivery days, risk = predicted days minus promised days) | 1.930 and about 2.02 | rejected, much worse than direct classification |
| LightGBM instead of logistic regression | 2.383 | rejected |
| last 3 or 6 months only, or recency weights | 2.58 to 2.61 | rejected (below the +0.10 bar) |
| Platt or isotonic recalibration from the previous month | Brier 0.108 vs 0.098 without | rejected (worse in every month) |

So v2 is logistic regression with the v1 features plus the 5 new ones, no weights and no recalibration. Its walk-forward mean lift is 2.523 against 2.415 for v1.

The single test result:

| model | PR-AUC | ROC-AUC | Brier | lift |
|---|---|---|---|---|
| majority baseline | 0.036 | 0.500 | 0.036 | 1.00 |
| v1 logistic regression | 0.102 | 0.737 | 0.052 | 2.82 |
| v2 logistic regression | 0.080 | 0.713 | 0.041 | 2.21 |

The paired bootstrap difference of PR-AUC (v2 minus v1) is -0.022 (95% interval -0.031 to -0.015).

![v2](reports/figures/v2_validation_vs_test.png)

What I take from it:
- v2 is worse than v1 on the test months. In validation it looked a bit better (+0.108 lift, which is small compared with how much lift changes from month to month), on the test window it was worse. I do not know the exact reason. All validation months are from the first half of 2018, which has the late-rate spike, and the test months are calm.
- The lower Brier score of v2 is only because it predicts lower probabilities on average (0.089 against 0.136, observed 0.036). It does not rank better.
- The top 10% of test orders by v2 hold 162 of the 672 late orders (v1: 212). Adding 5 days to their promise avoids 86 late orders (v1: 137), and at the same average added time it is no better than a change for everyone. The cost threshold (5:1) still costs more than flagging nobody (4,753 against 3,360).
- SHAP: the top features are still mostly time proxies (route order counts and month, 41.5% together). The first real business driver is the new promise slack: orders promised at most 4 days longer than the route usually needs were 12.6% late, orders with more than 18 days of slack 0.6%.
- The recommendations, the review impact and the drift findings from above still hold. I keep v1 as the model to use and v2 as an attempt that did not work out.

## Serving and monitoring
After the analysis I wrapped the v1 model in a small service, added tests that run on GitHub, and wrote a simple monitor. The model and the results above did not change.

The API (`api/app.py`, FastAPI) has two endpoints. `GET /health` returns the status, the model version and the snapshot date. `POST /predict` takes the same raw fields as `src/predict.py` (plus an optional `order_id`) and returns the late probability, the high-risk flag and the model version. Bad input gets a 422 with the field and the problem. The model is loaded once at startup.

```
pip install -r requirements-api.txt
uvicorn app:app --app-dir api                 # http://127.0.0.1:8000

curl http://127.0.0.1:8000/health
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d @api/example_order.json
```
With Docker:
```
docker build -t late-delivery-api .
docker run --rm -p 8000:8000 late-delivery-api
# then the same two curl commands
```
If port 8000 is busy, run it with `-p 8001:8000` and use `localhost:8001` instead. `/docs` (for example `http://localhost:8000/docs`) is a page where `/predict` can be tried in the browser.
I built and ran the Docker image, and it gives the same score for the example order (0.2227) as the API without Docker.

Each prediction is written as one line to `logs/predictions.jsonl` (time, a summary of the inputs, score, model version), so it can be joined with the real delivery date later. Inside Docker that file disappears with the container unless it is copied out (`docker cp`).

The history snapshot. `src/predict.py` reads all the raw files to count past orders, which a service cannot do for every request, and the raw data is not in git or in the image. So `src/snapshot.py` saves the seller and route counts as of the end of the training period (2018-05-18), plus the product, seller and zip lookups, to `models/snapshot/` (about 1.9 MB). This is how I would serve it for real: features precomputed in a store and refreshed regularly. These files are derived from the Kaggle dataset, so its licence applies to them too. Orders dated before the snapshot are rejected, because the snapshot would contain their future.

`python src/compare_snapshot.py` checks it against `predict.py`. On 5 test orders only the 8 history features differ, and when the purchase time is set to the snapshot time nothing differs. But a snapshot that is never refreshed changes the predictions a lot. On the whole test set, with the same model:

| history used | PR-AUC | ROC-AUC | average score | share above threshold |
|---|---|---|---|---|
| as of each purchase (the results above) | 0.102 | 0.737 | 0.136 | 44% |
| snapshot of 2018-05-18 | 0.091 | 0.706 | 0.066 | 16% |

So the test results above do not describe the API with an old snapshot. The snapshot would need frequent refreshing, or the threshold would have to be chosen again on snapshot features.

CI (`.github/workflows/tests.yml`) runs on every push and pull request: it installs `requirements-test.txt` and runs pytest, and a second job builds the Docker image, starts it and calls both endpoints. The Kaggle files are not on GitHub, so the 9 tests that need them are skipped there. The other 32 use hand made data, a synthetic copy of the raw files (`tests/make_fixture.py`) or the committed model and snapshot. With the data in `data/raw/` all 41 run.

The workflow runs green on GitHub (both jobs: the tests and the Docker build with the two endpoint checks).

Monitoring (`monitoring/monitor.py`, `notebooks/7_monitoring.ipynb`, report in `reports/monitoring_report.md`) replays months one at a time. It is a replay of old data, not a live system. Per month it computes the late rate against training, the average score against the late rate, PSI of the scores and of some features, and PR-AUC / ROC-AUC once the orders are delivered. The thresholds are written at the top of the script. To see whether it would have caught the spring 2018 spike, I trained the same recipe only on orders before 2018 (v1 itself saw those months in training).

![monitor](reports/figures/monitor_late_rate.png)

- The late rate alert fired in February and March 2018 and in no other month from January to May. So the spike is caught, but only after delivery: 95% of February's orders had arrived 39 days after purchase.
- The earlier signals were not specific. Score PSI and calibration were on alert from January (when the late rate was still at the training level) to April, and the PSI of promise, distance, freight ratio and price never reached alert.
- For the v1 model after training, `promised_days` PSI was on alert from the first month, which is the shorter promise window found earlier. Calibration was on alert in every month, and the late rate in June and July.
- PSI on the history features was on alert in every month of both runs. Past counts only grow and the 30 day late rate takes few values within a month, so these alarms say nothing in this form.

When an alert fires I would investigate, check the data pipeline, retrain on a recent window, recalibrate, and compare the new model with the old one before releasing it. Details are in the report. None of this is automatic.

Limits of this part: the monitor is a replay on a few months, it raises many alarms and I did not tune the thresholds afterwards; the snapshot is static; there is no authentication, rate limiting or HTTPS; one process on one machine; the log is a local file.

## Limitations
- The final model is only moderately useful (lift 2.8 on the test months) and its probabilities are not calibrated for those months.
- I chose the final model after seeing the test set (see above), and I designed v2 after seeing the test results of v1.
- The test set is only three months and the late rate moves a lot, so one more month could change which model looks best.
- The review impact and the promise simulation are observational or based on assumptions, not causal. I do not know the cause of the drift.
- Only delivered orders are in the data, zip prefix centers are approximate, there is no carrier, weather or holiday data, and it is only 2016 to 2018.
- Some features are time proxies (counts of past orders) and may not work in other periods.

## What I would do next
- Retrain on a rolling window and recalibrate on the latest weeks.
- Add a holiday/event calendar and carrier capacity, and try to predict days late instead of yes/no.
- Run a real experiment on promise lengths to see the effect on conversion and reviews.
- Use cross-validation for the MLP too, not only the test set.

## How to run
```
pip install -r requirements.txt      # tested with Python 3.13
# put the Kaggle csv files into data/raw/
./run_all.sh                          # features, snapshot, tests, all notebooks (about 25 minutes)
python -m pytest tests                # 41 tests, 9 of them are skipped without data/raw/
python src/predict.py                 # scores an example order, or: python src/predict.py my_order.json
```
`src/predict.py` takes the raw fields of one new order (purchase time, promised date, customer zip and state, items with product id, seller id, price, freight) and gives back the late probability and a high-risk flag. The history features come from the past orders in `data/raw/`. It uses the v1 model.

All seeds are fixed (42) and the library versions are pinned in `requirements.txt`. I reran the whole pipeline from the raw files in a fresh copy of the repo and the v1 results files (audit_counts, eda_numbers, model_results, business_numbers) came out identical. In the v2 results only the ridge regression numbers in the validation tables moved, in the third decimal (mean lift 2.0171, 2.0178 and 2.0173 in three runs, so I show it as about 2.02), probably because of multi-threaded linear algebra. No decision and no test number changed. After adding the service and monitoring I ran everything again the same way: the snapshot files, the monitoring numbers and the snapshot comparison came out identical, and the same ridge numbers moved in the fourth decimal.

## Layout
```
data/raw/        kaggle csv files (not in git)
sql/             duckdb feature queries (the order they run in is in src/make_features.py)
notebooks/       1_cleaning_and_checks, 2_eda, 3_making_features, 4_models, 5_shap_and_business, 6_second_try, 7_monitoring
src/             make_features.py, helpers.py, walk_forward.py (v2), predict.py, snapshot.py, compare_snapshot.py
api/             app.py (FastAPI) and an example request
monitoring/      monitor.py
tests/           pytest checks and the synthetic data script
.github/         CI workflow
Dockerfile       API image, uses requirements-api.txt
reports/         figures/ and results/ (json files with the numbers used here)
models/          saved logistic regression and LightGBM, snapshot/ for the API
```
