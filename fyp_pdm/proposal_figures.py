"""Figures for the FYP1 proposal (new title).   python -m fyp_pdm.proposal_figures

Needs: python -m fyp_pdm.compare_algorithms  and  python -m fyp_pdm.train_modified_rf  first.
Also redraws fig01 (failure modes) and fig02 (speed vs torque) from figures.py.
Same palette and rules as figures.py (gray = context, blue = the chosen method, orange = failures).
"""
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch
from sklearn.metrics import average_precision_score, precision_recall_curve

from .config import TARGET
from .data import data_quality_report, load_dataset
from .figures import (BLUE, F, GRAY, GRAY_LIGHT, GRID, INK, INK2, NICE, ORANGE, SURFACE, T,
                      fig_failure_modes, fig_speed_torque, save, title)
from .features import add_features

SENS = ["Air temperature [K]", "Process temperature [K]", "Rotational speed [rpm]", "Torque [Nm]", "Tool wear [min]"]
SHORT = {"Air temperature [K]": "Air temp. (K)", "Process temperature [K]": "Process temp. (K)",
         "Rotational speed [rpm]": "Speed (rpm)", "Torque [Nm]": "Torque (Nm)", "Tool wear [min]": "Tool wear (min)"}


def fig_correlation(df):
    cols = ["type_code", *SENS, TARGET]
    names = ["Type", *[SHORT[c] for c in SENS], "Failure"]
    c = df[cols].corr().to_numpy()
    fig, ax = plt.subplots(figsize=(6.6, 5.6))
    fig.subplots_adjust(top=0.84, left=0.22, right=0.97, bottom=0.2)
    cmap = plt.matplotlib.colors.LinearSegmentedColormap.from_list("d", ["#2a78d6", "#f0efec", "#eb6834"])
    ax.imshow(c, cmap=cmap, vmin=-1, vmax=1)
    for i in range(len(cols)):
        for j in range(len(cols)):
            ax.text(j, i, f"{c[i, j]:.2f}", ha="center", va="center", fontsize=8.5,
                    color="white" if abs(c[i, j]) > 0.6 else INK)
    ax.set_xticks(range(len(cols)), names, rotation=45, ha="right"); ax.set_yticks(range(len(cols)), names)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    title(fig, "Speed and torque are strongly linked (\u22120.88); failure links most to torque",
          "Pearson correlation, all 10,000 records. Orange = positive, blue = negative.")
    save(fig, "p03_correlation.png")


def fig_boxplots(df):
    fig, axes = plt.subplots(1, 5, figsize=(9.6, 4.0))
    fig.subplots_adjust(top=0.74, left=0.05, right=0.99, bottom=0.12, wspace=0.45)
    for ax, col in zip(axes, SENS):
        b = ax.boxplot([df.loc[df[TARGET] == 0, col], df.loc[df[TARGET] == 1, col]], widths=0.5,
                       patch_artist=True, medianprops=dict(color=INK, lw=1.2),
                       flierprops=dict(marker="o", markersize=2, markerfacecolor=GRAY, markeredgecolor="none"))
        for patch, colr in zip(b["boxes"], [GRAY_LIGHT, ORANGE]):
            patch.set_facecolor(colr); patch.set_edgecolor(INK2)
        ax.set_xticks([1, 2], ["Normal", "Failure"]); ax.set_title(SHORT[col], fontsize=9.5, color=INK)
        ax.yaxis.grid(True)
    title(fig, "Failures run at higher torque, lower speed and higher tool wear",
          "Box = middle 50 % of records, line = median, dots = outliers (kept on purpose).")
    save(fig, "p04_boxplots.png")


def fig_algorithms():
    s = pd.read_csv(T / "algorithm_comparison_summary.csv")
    s = s[s["stage"] == "1 algorithm"].sort_values("f1_mean")
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    fig.subplots_adjust(top=0.82, left=0.33, right=0.95, bottom=0.12)
    ys = np.arange(len(s))
    cols = [BLUE if m == "Random Forest" else GRAY for m in s["method"]]
    ax.barh(ys, s["f1_mean"], height=0.55, color=cols, xerr=s["f1_std"], error_kw=dict(ecolor=INK2, lw=1, capsize=2.5))
    for y, m, sd in zip(ys, s["f1_mean"], s["f1_std"]):
        ax.text(m + sd + 0.015, y, f"{m:.3f}", va="center", fontsize=9)
    ax.set_yticks(ys, s["method"]); ax.set_xlim(0, 0.95); ax.xaxis.grid(True)
    ax.set_xlabel("Failure-class F1 on the test sets (mean ± SD, 5 splits)")
    title(fig, "Random Forest gives the best F1 of ten methods on the same data",
          "Default settings, six cleaned inputs. The two unsupervised methods are at the bottom.")
    save(fig, "p05_algorithm_comparison.png")


def fig_modified_steps():
    s = pd.read_csv(T / "algorithm_comparison_summary.csv")
    s = s[s["stage"] == "2 modified RF"].set_index("method")
    rows = [("M0 Standard RF (defaults, raw inputs, threshold 0.5)", "Standard Random Forest"),
            ("M1 + feature engineering", "+ feature engineering"),
            ("M2 + hyper-parameter tuning (grid search, 5-fold CV)", "+ hyper-parameter tuning"),
            ("M3 + decision threshold tuned on validation = MODIFIED RF", "+ threshold = modified RF"),
            ("Alt: RF + class weights (balanced)", "Alternative: class weights"),
            ("Alt: hybrid SMOTE + RF", "Hybrid: SMOTE + RF"),
            ("Alt: hybrid k-means + RF (cluster distances as extra inputs)", "Hybrid: k-means + RF")]
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    fig.subplots_adjust(top=0.8, left=0.31, right=0.95, bottom=0.13)
    ys = np.arange(len(rows))[::-1]
    for y, (key, lab) in zip(ys, rows):
        m, sd = s.loc[key, "f1_mean"], s.loc[key, "f1_std"]
        ax.barh(y, m, height=0.55, color=BLUE if key.startswith("M3") else GRAY, xerr=sd,
                error_kw=dict(ecolor=INK2, lw=1, capsize=2.5))
        ax.text(m + sd + 0.015, y, f"{m:.3f}", va="center", fontsize=9)
    ax.axhline(2.5, color=GRID, lw=1)
    ax.set_yticks(ys, [lab for _, lab in rows]); ax.set_xlim(0, 1.05); ax.xaxis.grid(True)
    ax.set_xlabel("Failure-class F1 on the test sets (mean ± SD, 5 splits)")
    title(fig, "The three modifications lift F1 from 0.69 to 0.88; the hybrids do not beat it",
          "Top four bars add one modification at a time. Bottom three are the alternatives tested.")
    save(fig, "p06_modified_rf_steps.png")


def fig_pr(h):
    p = pd.read_csv(T / "modified_rf_test_predictions_seed42.csv"); y = p[TARGET].to_numpy()
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    fig.subplots_adjust(top=0.84, left=0.11, right=0.97, bottom=0.12)
    for col, colr, lab in (("p_standard_rf", GRAY, "Standard Random Forest"), ("p_modified_rf", BLUE, "Modified Random Forest")):
        pr, rc, _ = precision_recall_curve(y, p[col])
        ax.plot(rc, pr, color=colr, lw=2, label=f"{lab} (AP {average_precision_score(y, p[col]):.2f})")
    m = h["test_seed42"]
    ax.scatter([m["recall"]], [m["precision"]], s=70, color=BLUE, edgecolors=SURFACE, linewidths=2, zorder=5,
               label=f"Chosen threshold {h['threshold']:.2f}")
    ax.axhline(y.mean(), color=GRAY, lw=1)
    ax.text(0.02, y.mean() + 0.015, f"no skill = failure rate {y.mean():.3f}", fontsize=8.5, color=INK2)
    ax.set_xlim(0, 1.01); ax.set_ylim(0, 1.03); ax.yaxis.grid(True)
    ax.set_xlabel("Recall (share of real failures caught)"); ax.set_ylabel("Precision (share of alerts that are real)")
    ax.legend(loc="lower left", bbox_to_anchor=(0, 0.08), frameon=False, fontsize=8.5)
    title(fig, "The modified Random Forest keeps high precision to a higher recall",
          "Test set of 2,000 records with 68 failures (main split). AP = average precision.")
    save(fig, "p07_pr_curves.png")


def fig_confusion(h):
    m = h["test_seed42"]; cm = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]])
    frac = cm / cm.sum(axis=1, keepdims=True)
    cmap = plt.matplotlib.colors.LinearSegmentedColormap.from_list("b", ["#cde2fb", "#256abf", "#0d366b"])
    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    fig.subplots_adjust(top=0.80, left=0.22, right=0.95, bottom=0.17)
    ax.imshow(frac, cmap=cmap, vmin=0, vmax=1)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]:,}\n({frac[i, j]*100:.1f} % of row)", ha="center", va="center",
                    color="white" if frac[i, j] > 0.5 else INK, fontsize=10)
    ax.set_xticks([0, 1], ["Normal", "Failure alert"]); ax.set_yticks([0, 1], ["Normal", "Failure"])
    ax.set_xlabel(f"Modified Random Forest output (threshold {h['threshold']:.2f})"); ax.set_ylabel("Actual")
    ax.tick_params(length=0)
    for s_ in ax.spines.values():
        s_.set_visible(False)
    title(fig, "Test-set confusion matrix", f"{m['fn']} of {m['fn'] + m['tp']} failures missed, {m['fp']} false alarms.")
    save(fig, "p08_confusion_matrix.png")


def fig_modes(h):
    pooled = h["per_mode_pooled_5_splits"]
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
    ax.set_yticks(ys, [labels[k] for k in order]); ax.set_xlim(0, 1.25); ax.xaxis.grid(True)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0], ["0", "25 %", "50 %", "75 %", "100 %"])
    ax.set_xlabel("Recall: share of failures of that type that raised an alert")
    title(fig, "Power, overstrain and heat failures are caught; tool-wear failures are not",
          "Modified Random Forest, events pooled over 5 test sets (a row can appear in more than one).")
    save(fig, "p09_recall_by_mode.png")


def fig_importance():
    imp = pd.read_csv(T / "modified_rf_importance.csv").sort_values("permutation_mean")
    eng = {"power_W", "temp_diff_K", "strain_minNm"}
    fig, ax = plt.subplots(figsize=(7.2, 3.9))
    fig.subplots_adjust(top=0.80, left=0.30, right=0.95, bottom=0.15)
    ys = np.arange(len(imp))
    ax.barh(ys, imp["permutation_mean"], height=0.55, color=[BLUE if f in eng else GRAY for f in imp["feature"]],
            xerr=imp["permutation_std"], error_kw=dict(ecolor=INK2, lw=1, capsize=2.5))
    ax.set_yticks(ys, [NICE[f] for f in imp["feature"]]); ax.xaxis.grid(True)
    ax.set_xlabel("Drop in average precision when the input is shuffled (validation set)")
    ax.legend(handles=[Patch(color=BLUE, label="Engineered feature"), Patch(color=GRAY, label="Original sensor value")],
              loc="lower right", frameon=False)
    title(fig, "The engineered features are among the most useful inputs",
          "Permutation importance of the modified Random Forest. Correlated inputs share credit.")
    save(fig, "p10_importance.png")


def fig_gantt():
    fyp1 = [("Title and supervisor meetings", 1, 2), ("Data collection", 2, 3), ("Literature review", 3, 8),
            ("Data cleaning", 4, 5), ("Data analysis (EDA)", 5, 7), ("Model development (first version)", 7, 10),
            ("Performance evaluation", 9, 11), ("Proposal report", 10, 13)]
    fyp2 = [("Model development (final)", 1, 4), ("Performance evaluation", 5, 7), ("Deployment: app / dashboard", 8, 11),
            ("System testing", 10, 11), ("Final report", 11, 13)]
    fig, axes = plt.subplots(2, 1, figsize=(8.4, 6.2), gridspec_kw={"height_ratios": [len(fyp1) + 1, len(fyp2) + 1]})
    fig.subplots_adjust(top=0.83, left=0.3, right=0.97, bottom=0.08, hspace=0.5)
    for ax, tasks, name, mile in ((axes[0], fyp1, "FYP1 (this semester)", "Proposal defence"),
                                  (axes[1], fyp2, "FYP2 (semester 2)", "Demo and viva")):
        rows = [*tasks, (mile, 14, 14)]
        ys = np.arange(len(rows))[::-1]
        for y, (lab, a, b) in zip(ys, rows):
            if a == b:
                ax.scatter([a], [y], marker="D", s=70, color=ORANGE, zorder=3)
            else:
                ax.barh(y, b - a + 1, left=a - 0.5, height=0.55, color=BLUE)
        ax.set_yticks(ys, [r[0] for r in rows]); ax.set_xlim(0.4, 14.6); ax.set_xticks(range(1, 15))
        ax.xaxis.grid(True); ax.set_axisbelow(True); ax.set_title(name, loc="left", fontsize=10, color=INK, fontweight="bold")
    axes[1].set_xlabel("Week of semester")
    title(fig, "Project plan: data and first model in FYP1, final model and app in FYP2",
          "Following the supervisor's pipeline. Week numbers assume 14-week semesters; adjust to the UTM calendar.")
    save(fig, "p11_gantt.png")


def main():
    h = json.loads((T / "modified_rf_headline.json").read_text())
    raw = load_dataset()
    df = add_features(raw)
    if not (T / "data_quality.json").exists():  # Figure 4.1 reads it; experiments.py also writes it
        (T / "data_quality.json").write_text(json.dumps(data_quality_report(raw), indent=2))
    print("Drawing proposal figures...")
    fig_failure_modes(); fig_speed_torque(raw)
    fig_correlation(df); fig_boxplots(df); fig_algorithms(); fig_modified_steps()
    fig_pr(h); fig_confusion(h); fig_modes(h); fig_importance(); fig_gantt()


if __name__ == "__main__":
    main()
