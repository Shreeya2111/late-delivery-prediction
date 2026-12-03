# monthly monitoring of the v1 model, by replaying historical months one at a time as if they were arriving.
# this is not a live system. run from the repo folder: python monitoring/monitor.py
#
# FLAG RULES (fixed here, per month)
#   PSI of the scores and of input features against the training period:
#       below 0.10 ok, 0.10 to 0.20 warning, above 0.20 alert.
#       0.10 and 0.25 are the usual rule of thumb in credit scoring (scorecard monitoring), I use 0.20
#       as the alert line, which is a bit stricter. It is a convention, not a statistical test.
#   late rate minus training late rate (absolute difference):
#   calibration gap = average predicted probability minus actual late rate (absolute):
#       up to 2 points ok, 2 to 3 points warning, above 3 points alert.
#       These two tolerances are my own choice, there is no standard. With about 6,000 orders a month
#       the sampling noise of a late rate is only about 0.3 points.
#   PR-AUC and ROC-AUC are reported but not flagged.
#
# input flags can be computed as soon as the orders arrive. late rate, calibration, PR-AUC and ROC-AUC need
# labels, which only exist after delivery.
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.append(str(Path(__file__).resolve().parents[1] / "src"))
from helpers import ROOT, FIG_DIR, GAP_DAYS, TRAIN_END, eval_probs, load_features  # noqa: E402
from predict import load_model  # noqa: E402
from make_features import make_X, lr_inputs  # noqa: E402
from walk_forward import fit_model, risk_score  # noqa: E402

PSI_WARN, PSI_ALERT = 0.10, 0.20
RATE_WARN, RATE_ALERT = 0.02, 0.03

# features of the order itself, and features built from past orders (these move with time by construction)
ORDER_FEATURES = ["promised_days", "distance_km", "freight_ratio", "total_price"]
HISTORY_FEATURES = ["seller_prior_late_rate", "global_recent_late_rate_30d", "route_known_orders"]

BACKTEST_START = pd.Timestamp("2018-01-01")
LEVELS = ["ok", "warning", "alert"]


def psi_from_shares(expected, actual):
    # population stability index: sum over bins of (actual share - expected share) * ln(actual / expected)
    e = np.clip(np.asarray(expected, float), 1e-4, None)  # an empty bin would give log(0)
    a = np.clip(np.asarray(actual, float), 1e-4, None)
    return float(np.sum((a - e) * np.log(a / e)))


def psi(reference, current, bins=10):
    # bins are the deciles of the reference values, missing values get their own bin
    reference, current = np.asarray(reference, float), np.asarray(current, float)
    edges = np.unique(np.nanquantile(reference, np.linspace(0, 1, bins + 1)[1:-1]))

    def shares(x):
        idx = np.searchsorted(edges, x, side="left")
        idx[np.isnan(x)] = len(edges) + 1
        return np.bincount(idx, minlength=len(edges) + 2) / len(x)

    return psi_from_shares(shares(reference), shares(current))


def flag(value, warn, alert):
    if value > alert:
        return "alert"
    if value > warn:
        return "warning"
    return "ok"


def worst(flags):
    return max(flags, key=LEVELS.index)


def month_report(name, month, ref, ref_scores, scores):
    base_rate = float(ref.is_late.mean())
    late_rate = float(month.is_late.mean())
    gap = float(scores.mean()) - late_rate
    m = eval_probs(month.is_late, scores)

    row = {"month": name, "orders": len(month), "late_rate": late_rate, "train_late_rate": base_rate,
           "mean_predicted": float(scores.mean()), "calibration_gap": gap,
           "pr_auc": float(m["pr_auc"]), "roc_auc": float(m["roc_auc"]), "lift": float(m["pr_auc"]) / late_rate,
           # 95% of the month's orders had arrived (had a label) within this many days of purchase
           "label_wait_days": float(month.delivery_days.quantile(0.95)),
           "psi_score": psi(ref_scores, scores)}
    for f in ORDER_FEATURES + HISTORY_FEATURES:
        row["psi_" + f] = psi(ref[f], month[f])

    row["flag_score_psi"] = flag(row["psi_score"], PSI_WARN, PSI_ALERT)
    row["flag_order_features"] = worst([flag(row["psi_" + f], PSI_WARN, PSI_ALERT) for f in ORDER_FEATURES])
    row["flag_history_features"] = worst([flag(row["psi_" + f], PSI_WARN, PSI_ALERT) for f in HISTORY_FEATURES])
    row["flag_late_rate"] = flag(abs(late_rate - base_rate), RATE_WARN, RATE_ALERT)
    row["flag_calibration"] = flag(abs(gap), RATE_WARN, RATE_ALERT)
    return row


def replay(df, score, ref, months):
    # months: list of (label, start, end). one month at a time, nothing from later months is used
    ref_scores = score(ref)
    rows = []
    for label, start, end in months:
        month = df[(df.purchase_ts >= start) & (df.purchase_ts < end)]
        rows.append(month_report(label, month, ref, ref_scores, score(month)))
    return pd.DataFrame(rows)


def month_list(first, last):
    return [(str(m), m.start_time, (m + 1).start_time) for m in pd.period_range(first, last, freq="M")]


def run_deployed(df):
    # the saved v1 model, months after its training period
    model, info = load_model()

    def score(frame):
        return model.predict_proba(lr_inputs(make_X(frame, info["levels"])))[:, 1]

    ref = df[df.purchase_ts < TRAIN_END]
    months = [("2018-05 (18-31)", TRAIN_END, pd.Timestamp("2018-06-01"))] + month_list("2018-06", "2018-08")
    return replay(df, score, ref, months)


def run_backtest(df):
    # v1 saw the spring months in training, so it cannot be used to monitor them. here the same recipe
    # (same features and settings) is trained only on orders before 2018, as if it had been deployed then
    ref = df[df.purchase_ts < BACKTEST_START - pd.Timedelta(days=GAP_DAYS)]
    fitted = fit_model({"model": "lr", "features": "F0"}, ref)
    return replay(df, lambda frame: risk_score(fitted, frame), ref, month_list("2018-01", "2018-05"))


def figure_late_rate(backtest, deployed):
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    for ax, table, title in [(axes[0], backtest, "backtest: trained before 2018"), (axes[1], deployed, "v1 after its training period")]:
        x = range(len(table))
        ax.plot(x, 100 * table.late_rate, marker="o", lw=2, color="#2a78d6", label="actual late rate")
        ax.plot(x, 100 * table.mean_predicted, marker="o", lw=2, color="#eb6834", label="average predicted")
        ax.axhline(100 * table.train_late_rate.iloc[0], color="gray", ls="--", lw=1, label="training late rate")
        ax.set_xticks(list(x), [m.replace(" (18-31)", "\n18-31") for m in table.month], fontsize=8)
        ax.set_title(title, fontsize=10)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("%")
    axes[0].set_ylim(0)
    axes[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "monitor_late_rate.png", dpi=120)
    plt.close(fig)


def figure_psi(backtest, deployed):
    cols = ["psi_score"] + ["psi_" + f for f in ORDER_FEATURES + HISTORY_FEATURES]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True, gridspec_kw={"width_ratios": [len(backtest), len(deployed)]})
    for ax, table, title in [(axes[0], backtest, "backtest"), (axes[1], deployed, "after training (v1)")]:
        values = table[cols].values.T
        ax.imshow(values, cmap="Blues", vmin=0, vmax=0.5, aspect="auto")
        for i in range(values.shape[0]):
            for j in range(values.shape[1]):
                mark = " !" if values[i, j] > PSI_ALERT else ""
                ax.text(j, i, f"{values[i, j]:.2f}{mark}", ha="center", va="center", fontsize=8,
                        color="white" if values[i, j] > 0.3 else "black")
        ax.set_xticks(range(len(table)), [m.replace(" (18-31)", "\n18-31") for m in table.month], fontsize=8)
        ax.set_title(title, fontsize=10)
    axes[0].set_yticks(range(len(cols)), [c.replace("psi_", "") for c in cols], fontsize=8)
    fig.suptitle("PSI against the training period (! = above 0.20)", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "monitor_psi.png", dpi=120)
    plt.close(fig)


def md_table(table, columns):
    # columns: list of (header, column name, format)
    lines = ["| " + " | ".join(h for h, _, _ in columns) + " |", "|" + "---|" * len(columns)]
    for _, r in table.iterrows():
        lines.append("| " + " | ".join(fmt.format(r[c]) for _, c, fmt in columns) + " |")
    return "\n".join(lines)


FLAG_COLS = [("month", "month", "{}"), ("score PSI", "flag_score_psi", "{}"), ("order features", "flag_order_features", "{}"),
             ("history features", "flag_history_features", "{}"), ("late rate", "flag_late_rate", "{}"),
             ("calibration", "flag_calibration", "{}")]
OUTCOME_COLS = [("month", "month", "{}"), ("orders", "orders", "{:,}"), ("late rate", "late_rate", "{:.1%}"),
                ("training", "train_late_rate", "{:.1%}"), ("avg predicted", "mean_predicted", "{:.1%}"),
                ("PR-AUC", "pr_auc", "{:.3f}"), ("lift", "lift", "{:.2f}"), ("ROC-AUC", "roc_auc", "{:.3f}"),
                ("days to label 95%", "label_wait_days", "{:.0f}")]
PSI_COLS = [("month", "month", "{}"), ("score", "psi_score", "{:.2f}")] + \
           [(f, "psi_" + f, "{:.2f}") for f in ORDER_FEATURES + HISTORY_FEATURES]

WHEN_ALERT = """## What happens when an alert fires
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
"""


def months_with(table, column):
    return ", ".join(table.month[table[column] == "alert"]) or "none"


def summary(table):
    return "\n".join(f"- {name} alert: {months_with(table, col)}" for name, col, _ in
                     [("score PSI", "flag_score_psi", ""), ("order feature PSI", "flag_order_features", ""),
                      ("history feature PSI", "flag_history_features", ""), ("late rate", "flag_late_rate", ""),
                      ("calibration", "flag_calibration", "")])


def write_report(backtest, deployed):
    parts = [
        "# Monitoring report",
        "A replay of historical Olist months, one month at a time. It is not a live system. Only delivered orders "
        "are in the data. Written by `monitoring/monitor.py`, where the flag rules are listed at the top.",
        f"Rules: PSI up to {PSI_WARN:.2f} ok, up to {PSI_ALERT:.2f} warning, above that alert. Late rate and "
        f"calibration gap: up to {RATE_WARN * 100:.0f} points ok, up to {RATE_ALERT * 100:.0f} warning, above that alert.",
        "Score and feature flags are available when the orders arrive. Late rate, calibration, PR-AUC and ROC-AUC "
        "have to wait for delivery: the last column of the outcome tables says how many days after purchase 95% "
        "of that month's orders had arrived (for the last months this is too low, because orders still on the "
        "way when the data ends are not in it).",
    ]
    for title, table in [("Backtest: same recipe trained before 2018, replayed on Jan-May 2018", backtest),
                         ("Deployed v1 model, months after its training period", deployed)]:
        parts += [f"## {title}", summary(table), "### Flags", md_table(table, FLAG_COLS), "### Outcomes", md_table(table, OUTCOME_COLS),
                  "### PSI values", md_table(table, PSI_COLS)]
    parts += ["## Reading the flags",
              "The history features (past counts and recent rates) are above the PSI line in every month, because "
              "counts only grow and the recent rate takes very few values inside one month. As alarms they are "
              "useless in this form.",
              "![late rate](figures/monitor_late_rate.png)", "![psi](figures/monitor_psi.png)", WHEN_ALERT]
    (ROOT / "reports" / "monitoring_report.md").write_text("\n\n".join(parts))


def run():
    df = load_features()
    backtest, deployed = run_backtest(df), run_deployed(df)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    figure_late_rate(backtest, deployed)
    figure_psi(backtest, deployed)
    write_report(backtest, deployed)
    numbers = {name: json.loads(t.round(4).to_json(orient="records")) for name, t in [("backtest", backtest), ("deployed", deployed)]}
    (ROOT / "reports" / "results" / "monitoring_numbers.json").write_text(json.dumps(numbers, indent=1))
    return backtest, deployed


if __name__ == "__main__":
    run()
    print((ROOT / "reports" / "monitoring_report.md").read_text().split("![late rate]")[0])
