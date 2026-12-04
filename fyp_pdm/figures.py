"""Build every figure in the report from the files in results/tables.   python -m fyp_pdm.figures

Colour rules: gray = context, blue = the thing being argued for, orange = failures / second series.
Text is always ink-coloured, never series-coloured. The 3-colour set was checked with a
colour-blind-safety validator (all pairs pass).
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve

from .config import DATA_PATH, RESULTS_DIR, TARGET
from .data import load_dataset

BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
GRAY, GRAY_LIGHT = "#9a9892", "#cfcec8"
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e6e5e0", "#fcfcfb"

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "font.size": 9.5, "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2,
    "ytick.color": INK2, "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": 0.8, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
})

T = RESULTS_DIR / "tables"
F = RESULTS_DIR / "figures"

NICE = {
    "Rotational speed [rpm]": "Rotational speed", "temp_diff_K": "Temperature difference (ΔT)",
    "strain_minNm": "Tool strain (wear × torque)", "power_W": "Mechanical power",
    "Tool wear [min]": "Tool wear", "type_code": "Product type", "Torque [Nm]": "Torque",
    "Air temperature [K]": "Air temperature", "Process temperature [K]": "Process temperature",
}


def title(fig, text, sub=None):
    fig.text(0.012, 0.975, text, fontsize=12, fontweight="bold", va="top", ha="left")
    if sub:
        fig.text(0.012, 0.925, sub, fontsize=9, color=INK2, va="top", ha="left")


def save(fig, name):
    F.mkdir(parents=True, exist_ok=True)
    fig.savefig(F / name, dpi=200)
    plt.close(fig)
    print("  wrote", name)


def fig_failure_modes():
    q = json.loads((T / "data_quality.json").read_text())
    counts = dict(q["failures_by_mode_with_label_1"])
    counts["no mode flag"] = q["failure_without_any_mode_flag"]
    items = sorted(counts.items(), key=lambda kv: kv[1])
    labels = {"HDF": "Heat dissipation (HDF)", "OSF": "Overstrain (OSF)", "PWF": "Power (PWF)",
              "TWF": "Tool wear (TWF)", "RNF": "Random (RNF)", "no mode flag": "No mode flag"}
    fig, ax = plt.subplots(figsize=(7.2, 3.3))
    fig.subplots_adjust(top=0.78, left=0.25, right=0.95, bottom=0.18)
    ys = np.arange(len(items))
    ax.barh(ys, [v for _, v in items], height=0.5, color=BLUE)
    for y, (_, v) in zip(ys, items):
        ax.text(v + 2, y, f"{v}", va="center", fontsize=9, color=INK)
    ax.set_yticks(ys, [labels[k] for k, _ in items])
    ax.set_xlabel("Rows labelled 'failure' that carry the flag")
    ax.xaxis.grid(True); ax.set_xlim(0, 135)
    title(fig, "The 339 failure rows come from three main causes",
          "10,000 rows, 3.39 % failures. Some rows carry more than one flag, so the bars add to more than 339.")
    save(fig, "fig01_failure_modes.png")


def fig_speed_torque(df):
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    fig.subplots_adjust(top=0.84, left=0.09, right=0.97, bottom=0.12)
    ok, bad = df[df[TARGET] == 0], df[df[TARGET] == 1]
    ax.scatter(ok["Rotational speed [rpm]"], ok["Torque [Nm]"], s=5, color=GRAY_LIGHT, linewidths=0,
               label=f"Normal ({len(ok):,})")
    ax.scatter(bad["Rotational speed [rpm]"], bad["Torque [Nm]"], s=18, color=ORANGE,
               edgecolors=SURFACE, linewidths=0.6, label=f"Failure ({len(bad)})")
    n = np.linspace(1150, 2950, 200)
    for power, dy in ((9000, 3.5), (3500, -5.5)):
        torque = power * 60 / (2 * np.pi * n)
        ax.plot(n, torque, color=INK2, lw=1.2)
        i = 150
        ax.text(n[i], torque[i] + dy, f"{power:,} W", fontsize=8.5, color=INK2, ha="center")
    ax.set_xlim(1100, 3000); ax.set_ylim(0, 82)
    ax.set_xlabel("Rotational speed (rpm)"); ax.set_ylabel("Torque (Nm)")
    ax.yaxis.grid(True)
    ax.legend(loc="upper right", frameon=False, markerscale=1.4)
    title(fig, "Failures cluster at low speed with high torque, and at high speed with low torque",
          "Each dot is one machine record. Power = torque × speed, so a fixed power is a curve.")
    save(fig, "fig02_speed_torque.png")


def fig_threshold(h):
    s = pd.read_csv(T / "threshold_sweep_validation.csv")
    fig, ax = plt.subplots(figsize=(7.2, 3.9))
    fig.subplots_adjust(top=0.77, left=0.09, right=0.97, bottom=0.15)
    for col, color, label in (("f1", BLUE, "F1"), ("precision", ORANGE, "Precision"), ("recall", AQUA, "Recall")):
        ax.plot(s["threshold"], s[col], color=color, lw=2, label=label)
    thr, warn = h["threshold_tuned"], h["warn_threshold"]
    for x, text in ((warn, f"WARNING from {warn:.2f}"), (thr, f"CRITICAL from {thr:.2f}")):
        ax.axvline(x, color=INK2, lw=1)
        ax.text(x + 0.01, 0.06, text, fontsize=8.5, color=INK2, rotation=90, va="bottom")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.02)
    ax.set_xlabel("Decision threshold on the predicted failure probability (validation set)")
    ax.set_ylabel("Failure-class score"); ax.yaxis.grid(True)
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.0), frameon=False, ncol=3)
    title(fig, "F1 stays between 0.84 and 0.88 for any threshold from 0.30 to 0.70",
          "Random Forest with physics features, validation set (68 failures).")
    save(fig, "fig03_threshold_sweep.png")


def fig_config_comparison():
    s = pd.read_csv(T / "summary_5splits_test.csv")
    s = s[s["threshold_rule"] == "tuned on validation"].set_index("config")
    order = ["RF physics", "RF physics + balanced", "RF raw", "RF raw + balanced",
             "LR raw", "LR physics", "Majority baseline"]
    fig, ax = plt.subplots(figsize=(7.2, 3.9))
    fig.subplots_adjust(top=0.80, left=0.24, right=0.95, bottom=0.15)
    ys = np.arange(len(order))[::-1]
    means = [s.loc[c, "f1_mean"] for c in order]; sds = [s.loc[c, "f1_std"] for c in order]
    colors = [BLUE if c == "RF physics" else GRAY for c in order]
    ax.barh(ys, means, height=0.55, color=colors, xerr=sds, error_kw=dict(ecolor=INK2, lw=1, capsize=2.5))
    for y, m, sd in zip(ys, means, sds):
        ax.text(m + sd + 0.015, y, f"{m:.3f} ± {sd:.3f}", va="center", fontsize=9, color=INK)
    ax.set_yticks(ys, order); ax.set_xlim(0, 1.15)
    ax.set_xlabel("Failure-class F1 on the test set (mean ± SD over 5 random splits)")
    ax.xaxis.grid(True)
    title(fig, "Physics features lift the Random Forest from F1 0.72 to 0.87",
          "Class weighting ('balanced') made both Random Forests slightly worse. Threshold tuned on validation data.")
    save(fig, "fig04_config_comparison.png")


def fig_pr_curves(h):
    p = pd.read_csv(T / "test_predictions_seed42.csv")
    y = p[TARGET].to_numpy()
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    fig.subplots_adjust(top=0.84, left=0.11, right=0.97, bottom=0.12)
    series = (("RF raw", GRAY, "Random Forest, raw features"),
              ("RF physics + balanced", ORANGE, "Random Forest, physics features, balanced"),
              ("RF physics", BLUE, "Random Forest, physics features"))
    for key, color, label in series:
        pr, rc, _ = precision_recall_curve(y, p[f"p::{key}"])
        ap = average_precision_score(y, p[f"p::{key}"])
        ax.plot(rc, pr, color=color, lw=2, label=f"{label} (AP {ap:.2f})")
    thr = h["threshold_tuned"]
    pred = p["p::RF physics"].to_numpy() >= thr
    prec, rec = (y[pred] == 1).mean(), (pred & (y == 1)).sum() / (y == 1).sum()
    ax.scatter([rec], [prec], s=70, color=BLUE, edgecolors=SURFACE, linewidths=2, zorder=5,
               label=f"Chosen operating point (threshold {thr:.2f})")
    ax.axhline(y.mean(), color=GRAY, lw=1)
    ax.text(0.02, y.mean() + 0.015, f"no skill = failure rate {y.mean():.3f}", fontsize=8.5, color=INK2)
    ax.set_xlim(0, 1.01); ax.set_ylim(0, 1.03)
    ax.set_xlabel("Recall (share of real failures caught)"); ax.set_ylabel("Precision (share of alerts that are real)")
    ax.yaxis.grid(True); ax.legend(loc="lower left", bbox_to_anchor=(0.0, 0.08), frameon=False, fontsize=8.5)
    title(fig, "Precision–recall curves on the test set (68 failures)",
          "AP = average precision, the area under each curve.")
    save(fig, "fig05_pr_curves.png")


def fig_confusion(h):
    m = h["test_tuned"]
    cm = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]])
    frac = cm / cm.sum(axis=1, keepdims=True)
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("b", ["#cde2fb", "#256abf", "#0d366b"])
    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    fig.subplots_adjust(top=0.80, left=0.22, right=0.95, bottom=0.17)
    ax.imshow(frac, cmap=cmap, vmin=0, vmax=1)
    for i in range(2):
        for j in range(2):
            col = "white" if frac[i, j] > 0.5 else INK
            ax.text(j, i, f"{cm[i, j]:,}\n({frac[i, j]*100:.1f} % of row)", ha="center", va="center", color=col, fontsize=10)
    ax.set_xticks([0, 1], ["Normal", "Failure alert"]); ax.set_yticks([0, 1], ["Normal", "Failure"])
    ax.set_xlabel("Model output (threshold %.2f)" % h["threshold_tuned"]); ax.set_ylabel("Actual")
    for s_ in ax.spines.values():
        s_.set_visible(False)
    ax.tick_params(length=0)
    title(fig, "Test-set confusion matrix", f"{m['fn']} of {m['fn']+m['tp']} failures missed, {m['fp']} false alarms.")
    save(fig, "fig06_confusion_matrix.png")


def fig_mode_recall(h):
    pooled = h["per_mode_pooled_5splits"]
    order = ["PWF", "OSF", "HDF", "TWF", "RNF", "no flag"]
    labels = {"PWF": "Power (PWF)", "OSF": "Overstrain (OSF)", "HDF": "Heat dissipation (HDF)",
              "TWF": "Tool wear (TWF)", "RNF": "Random (RNF)", "no flag": "No mode flag"}
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    fig.subplots_adjust(top=0.79, left=0.25, right=0.93, bottom=0.15)
    ys = np.arange(len(order))[::-1]
    for y, k in zip(ys, order):
        r = pooled[k]
        ax.barh(y, r["recall"], height=0.5, color=BLUE)
        ax.text(r["recall"] + 0.015, y, f"{r['recall']*100:.0f} %  ({r['caught']} of {r['events']})", va="center", fontsize=9)
    ax.set_yticks(ys, [labels[k] for k in order]); ax.set_xlim(0, 1.25)
    ax.set_xlabel("Recall: share of failures of that type that raised an alert"); ax.xaxis.grid(True)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0], ["0", "25 %", "50 %", "75 %", "100 %"])
    title(fig, "Power, overstrain and heat failures are caught; tool-wear failures are not",
          "Events pooled over the 5 test sets (a row can appear in more than one). Final model, own threshold per split.")
    save(fig, "fig07_recall_by_failure_mode.png")


def fig_importance():
    imp = pd.read_csv(T / "feature_importance.csv").sort_values("permutation_mean")
    engineered = {"power_W", "temp_diff_K", "strain_minNm"}
    fig, ax = plt.subplots(figsize=(7.2, 3.9))
    fig.subplots_adjust(top=0.80, left=0.30, right=0.95, bottom=0.15)
    ys = np.arange(len(imp))
    cols = [BLUE if f in engineered else GRAY for f in imp["feature"]]
    ax.barh(ys, imp["permutation_mean"], height=0.55, color=cols, xerr=imp["permutation_std"],
            error_kw=dict(ecolor=INK2, lw=1, capsize=2.5))
    ax.set_yticks(ys, [NICE[f] for f in imp["feature"]]); ax.xaxis.grid(True)
    ax.set_xlabel("Drop in average precision when the feature is shuffled (validation set)")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=BLUE, label="Engineered (physics) feature"),
                       Patch(color=GRAY, label="Original sensor value")], loc="lower right", frameon=False)
    title(fig, "Speed and the three physics features carry most of the signal",
          "Torque looks unimportant because power and strain already contain it (correlated features share credit).")
    save(fig, "fig08_feature_importance.png")


def fig_ablation():
    s = pd.read_csv(T / "summary_5splits_test.csv")
    s = s[s["threshold_rule"] == "tuned on validation"].set_index("config")
    order = [("RF raw", "Raw features only"), ("RF raw + power", "+ power"), ("RF raw + dT", "+ temperature difference"),
             ("RF raw + strain", "+ tool strain"), ("RF physics", "+ all three")]
    fig, ax = plt.subplots(figsize=(7.2, 3.5))
    fig.subplots_adjust(top=0.79, left=0.25, right=0.95, bottom=0.15)
    ys = np.arange(len(order))[::-1]
    for y, (c, lab) in zip(ys, order):
        m, sd = s.loc[c, "f1_mean"], s.loc[c, "f1_std"]
        ax.barh(y, m, height=0.5, color=BLUE if c == "RF physics" else GRAY, xerr=sd,
                error_kw=dict(ecolor=INK2, lw=1, capsize=2.5))
        ax.text(m + sd + 0.015, y, f"{m:.3f} ± {sd:.3f}", va="center", fontsize=9)
    ax.set_yticks(ys, [lab for _, lab in order]); ax.set_xlim(0, 1.1); ax.xaxis.grid(True)
    ax.set_xlabel("Failure-class F1 on the test set (mean ± SD over 5 splits)")
    title(fig, "Each feature adds a little; all three together add a lot",
          "The three features match the dataset's three main failure rules: power band, cooling and overstrain.")
    save(fig, "fig09_feature_ablation.png")


def main():
    h = json.loads((T / "headline.json").read_text())
    df = load_dataset(DATA_PATH)
    print("Drawing figures...")
    fig_failure_modes(); fig_speed_torque(df); fig_threshold(h); fig_config_comparison()
    fig_pr_curves(h); fig_confusion(h); fig_mode_recall(h); fig_importance(); fig_ablation()


if __name__ == "__main__":
    main()
