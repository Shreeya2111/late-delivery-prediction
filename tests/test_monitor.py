import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.append(str(Path(__file__).resolve().parents[1] / "monitoring"))
from monitor import psi, psi_from_shares, flag, worst, month_report  # noqa: E402


def test_psi_by_hand():
    # (0.4-0.5)ln(0.4/0.5) + 0 + (0.3-0.2)ln(0.3/0.2) = 0.02231 + 0.04055
    assert psi_from_shares([0.5, 0.3, 0.2], [0.4, 0.3, 0.3]) == pytest.approx(0.06286, abs=1e-5)


def test_psi_same_and_shifted_data():
    rng = np.random.default_rng(0)
    a = rng.normal(0, 1, 20000)
    assert psi(a, a) == pytest.approx(0)
    assert psi(a, rng.normal(0, 1, 5000)) < 0.01
    assert psi(a, rng.normal(1, 1, 5000)) > 0.2


def test_psi_counts_missing_values():
    a = np.arange(1000.0)
    b = a.copy()
    b[:300] = np.nan
    assert psi(a, b) > 0.2


def test_flag_rules():
    assert [flag(v, 0.10, 0.20) for v in [0.05, 0.10, 0.15, 0.20, 0.21]] == ["ok", "ok", "warning", "warning", "alert"]
    assert worst(["ok", "alert", "warning"]) == "alert"


def test_month_report_flags_a_higher_late_rate():
    # made up month: same inputs as the reference, late rate 5% -> 15%, model still predicts 5%
    rng = np.random.default_rng(1)

    def frame(n, late_rate):
        cols = ["promised_days", "distance_km", "freight_ratio", "total_price", "seller_prior_late_rate",
                "global_recent_late_rate_30d", "route_known_orders"]
        df = pd.DataFrame({c: rng.normal(10, 2, n) for c in cols})
        df["is_late"] = (np.arange(n) < n * late_rate).astype(int)
        df["purchase_ts"] = pd.Timestamp("2018-03-05")
        df["delivery_days"] = 10
        return df

    ref, month = frame(20000, 0.05), frame(5000, 0.15)
    row = month_report("2018-03", month, ref, np.full(len(ref), 0.05), np.full(len(month), 0.05))
    assert row["flag_late_rate"] == "alert"
    assert row["flag_calibration"] == "alert"
    assert row["flag_score_psi"] == "ok"
    assert row["flag_order_features"] == "ok"
