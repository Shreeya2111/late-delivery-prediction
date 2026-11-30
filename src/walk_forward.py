import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from make_features import CAL_COLS, CAT_COLS, FEATURE_SETS, get_cat_levels, lr_inputs, make_X
from helpers import GAP_DAYS, SEED

# conservative lightgbm, the config that won the cv in v1
LGB_PARAMS = dict(n_estimators=200, learning_rate=0.03, num_leaves=15, min_child_samples=50,
                  colsample_bytree=0.6, reg_lambda=10, subsample=0.8, subsample_freq=1,
                  random_state=SEED, deterministic=True, force_row_wise=True, n_jobs=8, verbose=-1)

# skewed columns get a log1p for the linear models
LOG_COLS = ["promised_days", "distance_km", "total_price", "total_freight", "freight_ratio", "total_weight_g",
            "total_volume_cm3", "seller_prior_orders", "seller_orders_30d", "route_known_orders",
            "route_recent_orders_30d", "seller_handling_days", "route_median_days_90d", "seller_backlog_7d"]


def make_preprocessor(cols):
    log_cols = [c for c in cols if c in LOG_COLS]
    other = [c for c in cols if c not in LOG_COLS + CAL_COLS + CAT_COLS]
    cats = CAT_COLS + [c for c in cols if c in CAL_COLS]
    parts = []
    if log_cols:
        parts.append(("log", Pipeline([("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
                                       ("imp", SimpleImputer(strategy="median", add_indicator=True)),
                                       ("sc", StandardScaler())]), log_cols))
    parts.append(("num", Pipeline([("imp", SimpleImputer(strategy="median", add_indicator=True)),
                                   ("sc", StandardScaler())]), other))
    parts.append(("cat", OneHotEncoder(handle_unknown="ignore"), cats))
    return ColumnTransformer(parts)


def fit_model(spec, train):
    # spec is a plain dict: model, features, optional window_months / half_life_months
    cols = FEATURE_SETS[spec["features"]]
    levels = get_cat_levels(train)
    X = make_X(train, levels, cols)
    kind = spec["model"]
    w = None
    if spec.get("half_life_months"):
        age_days = (train.purchase_ts.max() - train.purchase_ts).dt.total_seconds() / 86400
        w = 0.5 ** (age_days / (spec["half_life_months"] * 30.44)).values
    y = train.is_late.values
    if kind == "lr":
        m = Pipeline([("prep", make_preprocessor(cols)), ("m", LogisticRegression(C=0.1, max_iter=2000))])
        m.fit(lr_inputs(X), y, m__sample_weight=w)
    elif kind == "lgbm":
        m = lgb.LGBMClassifier(**LGB_PARAMS).fit(X, y, sample_weight=w)
    elif kind == "reg_lgbm":
        m = lgb.LGBMRegressor(**LGB_PARAMS).fit(X, np.log1p(train.delivery_days.values), sample_weight=w)
    elif kind == "reg_ridge":
        m = Pipeline([("prep", make_preprocessor(cols)), ("m", Ridge(alpha=10))])
        m.fit(lr_inputs(X), np.log1p(train.delivery_days.values), m__sample_weight=w)
    else:
        raise ValueError(kind)
    return {"spec": spec, "model": m, "levels": levels, "cols": cols}


def risk_score(fitted, frame):
    # classifiers: probability of late. regressors: predicted delivery days minus the promised days
    spec, m = fitted["spec"], fitted["model"]
    X = make_X(frame, fitted["levels"], fitted["cols"])
    kind = spec["model"]
    if kind == "lr":
        return m.predict_proba(lr_inputs(X))[:, 1]
    if kind == "lgbm":
        return m.predict_proba(X)[:, 1]
    pred = m.predict(X) if kind == "reg_lgbm" else m.predict(lr_inputs(X))
    return np.expm1(pred) - frame.promised_days.values


def fit_score(spec, train, frame, cutoff=None):
    # optional training window: only the last window_months before the cutoff
    if spec.get("window_months"):
        start = cutoff - pd.DateOffset(months=spec["window_months"])
        train = train[train.purchase_ts >= start]
    return risk_score(fit_model(spec, train), frame)


def walk_forward(spec, dev, folds):
    # one entry per validation month: train on everything before (with the gap), predict the month
    out = []
    for tr, va in folds:
        ev = dev.loc[va]
        month_start = ev.purchase_ts.min().to_period("M").start_time
        cutoff = month_start - pd.Timedelta(days=GAP_DAYS)
        s = fit_score(spec, dev.loc[tr], ev, cutoff)
        out.append({"month": str(month_start.to_period("M")), "y": ev.is_late.values, "score": s,
                    "gap_true": (ev.delivery_days - ev.promised_days).values})
    return out


def month_table(wf):
    rows = []
    for w in wf:
        base = w["y"].mean()
        pr = average_precision_score(w["y"], w["score"])
        rows.append({"month": w["month"], "orders": len(w["y"]), "base_rate": base, "pr_auc": pr,
                     "roc_auc": roc_auc_score(w["y"], w["score"]), "lift": pr / base})
    return pd.DataFrame(rows)


def compare(inc, chal):
    # the decision rule of notebook 6: mean lift at least 0.10 higher and better in at least 3 months
    d = chal.lift.values - inc.lift.values
    return {"mean_lift_diff": d.mean(), "months_better": int((d > 0).sum()), "n_months": len(d),
            "adopt": bool(d.mean() >= 0.10 and (d > 0).sum() >= 3)}


# ---- calibration ----
def calib_input(spec, score):
    if spec["model"] in ("lr", "lgbm"):
        p = np.clip(score, 1e-6, 1 - 1e-6)
        return np.log(p / (1 - p))
    return score  # regression score is already on a free scale


def fit_calibrator(spec, score, y, method):
    x = calib_input(spec, score)
    if method == "platt":
        est = LogisticRegression(C=1e6, max_iter=1000).fit(x.reshape(-1, 1), y)
    else:
        est = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(x, y)
    return {"spec": spec, "method": method, "est": est}


def apply_calibrator(cal, score):
    x = calib_input(cal["spec"], score)
    if cal["method"] == "platt":
        return cal["est"].predict_proba(x.reshape(-1, 1))[:, 1]
    return cal["est"].predict(x)


def ece(y, p, bins=10):
    q = pd.qcut(p, bins, duplicates="drop")
    g = pd.DataFrame({"y": y, "p": p, "q": q}).groupby("q", observed=True).agg(y=("y", "mean"), p=("p", "mean"), n=("y", "size"))
    return float((abs(g.y - g.p) * g.n).sum() / g.n.sum())


def calibration_walk_forward(spec, wf, method):
    # the calibrator for a month is fitted on the walk-forward predictions of the month before
    rows = []
    for i in range(1, len(wf)):
        prev, cur = wf[i - 1], wf[i]
        if method == "none":
            p = cur["score"]
        else:
            p = apply_calibrator(fit_calibrator(spec, prev["score"], prev["y"], method), cur["score"])
        rows.append({"month": cur["month"], "brier": brier_score_loss(cur["y"], p), "ece": ece(cur["y"], p),
                     "mean_pred": p.mean(), "observed": cur["y"].mean()})
    return pd.DataFrame(rows)
