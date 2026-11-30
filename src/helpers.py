import random
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROC_DIR = ROOT / "data" / "processed"
FIG_DIR = ROOT / "reports" / "figures"

SEED = 42

# time split: test = last 3 months. 14 day gap before the test period because
# the label of an order is only known once it is delivered (median delivery is ~10 days)
TEST_START = pd.Timestamp("2018-06-01")
GAP_DAYS = 14
TRAIN_END = TEST_START - pd.Timedelta(days=GAP_DAYS)


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)


def load_features():
    return pd.read_parquet(PROC_DIR / "features.parquet")


def load_features_v2():
    # v1 feature table plus the extra v2 columns
    extra = pd.read_parquet(PROC_DIR / "features_v2_extra.parquet")
    return pd.read_parquet(PROC_DIR / "features.parquet").merge(extra, on="order_id")


def time_split(df):
    train = df[df["purchase_ts"] < TRAIN_END]
    test = df[df["purchase_ts"] >= TEST_START]
    return train, test


def time_folds(train, n_folds=5, gap_days=GAP_DAYS):
    # expanding window. validation windows are 1 month (the last one is shorter, it ends at TRAIN_END)
    # the training part stops gap_days before the validation start
    ends = pd.to_datetime(["2018-01-01", "2018-02-01", "2018-03-01", "2018-04-01", "2018-05-01", "2018-06-01"])
    ends = list(ends[-(n_folds + 1):])
    folds = []
    for start, end in zip(ends[:-1], ends[1:]):
        tr_idx = train.index[train["purchase_ts"] < start - pd.Timedelta(days=gap_days)]
        va_idx = train.index[(train["purchase_ts"] >= start) & (train["purchase_ts"] < end)]
        folds.append((tr_idx, va_idx))
    return folds


def eval_probs(y, p):
    return {
        "pr_auc": average_precision_score(y, p),
        "roc_auc": roc_auc_score(y, p),
        "brier": brier_score_loss(y, p),
    }


def haversine_km(lat1, lng1, lat2, lng2):
    lat1, lng1, lat2, lng2 = map(np.radians, [lat1, lng1, lat2, lng2])
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lng2 - lng1) / 2) ** 2
    return 2 * 6371 * np.arcsin(np.sqrt(a))


def cost_at_threshold(y, p, t, cost_fn, cost_fp):
    pred = p >= t
    fn = ((~pred) & (y == 1)).sum()
    fp = (pred & (y == 0)).sum()
    return fn * cost_fn + fp * cost_fp
