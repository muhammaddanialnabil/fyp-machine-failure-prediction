"""Figures for the class-imbalance study.   python -m fyp_pdm.imbalance_figures
Reads results/imbalance/ (written by imbalance_study.py) and writes results/figures/imb_*.png
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler
from matplotlib.patches import FancyBboxPatch
from sklearn.metrics import precision_recall_curve

from .config import RESULTS_DIR, TARGET
from .data import load_dataset, make_split
from .features import FEATURE_SETS, add_features

IMB = RESULTS_DIR / "imbalance"; FIG = RESULTS_DIR / "figures"
C = {"S1 Imbalanced": "#257de0", "S2 Undersampled 50:50": "#f47230", "S3 SMOTE 50:50": "#00b894"}
SHORT = {"S1 Imbalanced": "S1 Imbalanced\n(no balancing)", "S2 Undersampled 50:50": "S2 Undersampled\n50:50",
         "S3 SMOTE 50:50": "S3 SMOTE\n50:50"}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": INK2,
                     "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False})


def save(fig, name):
    fig.savefig(FIG / name, dpi=200, bbox_inches="tight"); plt.close(fig); print("wrote", name)


def class_counts():
    d = pd.read_csv(IMB / "training_class_counts.csv").query("seed == 42")
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    x = np.arange(len(d)); w = 0.36
    ax.bar(x - w / 2 - 0.01, d["normal"], w, color="#9c9c9c", label="Normal (0)")
    for i, (s, f) in enumerate(zip(d["scenario"], d["failure"])):
        ax.bar(i + w / 2 + 0.01, f, w, color=C[s], label="Failure (1)" if i == 0 else None)
    for i, r in enumerate(d.itertuples()):
        tot = r.normal + r.failure
        ax.text(i - w / 2, r.normal + 80, f"{r.normal:,}\n({100*r.normal/tot:.1f} %)", ha="center", fontsize=8.5, color=INK)
        ax.text(i + w / 2, r.failure + 80, f"{r.failure:,}\n({100*r.failure/tot:.1f} %)", ha="center", fontsize=8.5, color=INK)
    ax.set_xticks(x, [SHORT[s] for s in d["scenario"]]); ax.set_ylabel("Training records")
    ax.set_ylim(0, d["normal"].max() * 1.25); ax.yaxis.grid(True, color=GRID); ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper center", ncol=2)
    ax.set_title("Training data seen by the model in each scenario (split seed 42)", fontsize=11, color=INK)
    save(fig, "imb_01_class_counts.png")


def accuracy_vs_f1():
    s = pd.read_csv(IMB / "summary_mean_5splits.csv")
    s = s[s["model"] == "Tuned RF (t = 0.5)"].set_index("scenario")
    mets = [("accuracy", "Accuracy\n(real test)"), ("accuracy_5050_test", "Accuracy\n(50:50 test)"),
            ("precision", "Precision"), ("recall", "Recall"), ("f1", "F1-score")]
    fig, ax = plt.subplots(figsize=(8.5, 3.8)); w = 0.26
    for j, sc in enumerate(C):
        vals = [s.loc[sc, m] for m, _ in mets]
        xs = np.arange(len(mets)) + (j - 1) * (w + 0.01)
        ax.bar(xs, vals, w, color=C[sc], label=sc)
        for xx, v in zip(xs, vals):
            ax.text(xx, v + 0.015, f"{v:.2f}", ha="center", fontsize=7.5, color=INK)
    ax.set_xticks(np.arange(len(mets)), [l for _, l in mets]); ax.set_ylim(0, 1.12)
    ax.set_ylabel("Score (mean of 5 test sets)"); ax.yaxis.grid(True, color=GRID); ax.set_axisbelow(True)
    ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.13))
    save(fig, "imb_02_accuracy_vs_f1.png")


def confusion():
    r = pd.read_csv(IMB / "all_runs.csv").query("seed == 42 and model == 'Tuned RF (t = 0.5)'").set_index("scenario")
    fig, axs = plt.subplots(1, 3, figsize=(11.5, 3.5)); fig.subplots_adjust(wspace=0.5)
    for ax, sc in zip(axs, C):
        m = np.array([[r.loc[sc, "tn"], r.loc[sc, "fp"]], [r.loc[sc, "fn"], r.loc[sc, "tp"]]])
        ax.imshow(m, cmap="Blues", vmin=0, vmax=80)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{m[i, j]:,}", ha="center", va="center", fontsize=13,
                        color="white" if m[i, j] > 50 else INK)
        ax.set_xticks([0, 1], ["Normal", "Failure"]); ax.set_yticks([0, 1], ["Normal", "Failure"])
        ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
        ax.set_title(f"{sc}\nF1 {r.loc[sc,'f1']:.3f}, accuracy {r.loc[sc,'accuracy']:.3f}", fontsize=9.5, color=INK)
        for sp in ax.spines.values(): sp.set_visible(False)
    fig.suptitle("Tuned Random Forest on the real test set (2,000 records, 68 failures, threshold 0.5)", fontsize=10.5, y=1.04)
    save(fig, "imb_03_confusion_matrices.png")


def pr_curves():
    cur = json.loads((IMB / "curves_seed42.json").read_text())
    fig, ax = plt.subplots(figsize=(6, 4.4))
    for sc, d in cur.items():
        p, r, t = precision_recall_curve(d["y"], d["p"])
        ap = np.sum((r[:-1] - r[1:]) * p[:-1])
        ax.plot(r, p, color=C[sc], lw=2, label=f"{sc} (PR-AUC {ap:.3f})")
        pr = np.asarray(d["p"]) >= 0.5; y = np.asarray(d["y"])
        ax.plot((pr & (y == 1)).sum() / y.sum(), (pr & (y == 1)).sum() / max(pr.sum(), 1), "o", ms=8,
                color=C[sc], mec="white", mew=2)
    ax.axhline(np.mean(cur["S1 Imbalanced"]["y"]), color=INK2, lw=1, ls="--")
    ax.text(0.02, 0.06, "No-skill line (3.4 % failures)", color=INK2, fontsize=8)
    ax.set_xlabel("Recall (share of failures caught)"); ax.set_ylabel("Precision (share of alarms that are real)")
    ax.set_xlim(0, 1.01); ax.set_ylim(0, 1.03); ax.grid(True, color=GRID); ax.legend(frameon=False, fontsize=8.5, loc="lower left", bbox_to_anchor=(0, 0.1))
    ax.set_title("Precision-recall curves, tuned RF, test seed 42\n(dot = default threshold 0.5)", fontsize=10, color=INK)
    save(fig, "imb_04_pr_curves.png")


def f1_heatmap():
    s = pd.read_csv(IMB / "summary_mean_5splits.csv")
    order = ["Tuned RF (tuned threshold)", "Tuned RF (t = 0.5)", "Random Forest (default)", "Gradient Boosting",
             "Decision Tree", "Neural Network (MLP)", "SVM (RBF)", "KNN", "Logistic Regression", "Naive Bayes"]
    piv = s.pivot(index="model", columns="scenario", values="f1").loc[order, list(C)]
    fig, ax = plt.subplots(figsize=(7.2, 5.2))
    ax.imshow(piv.values, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            v = piv.values[i, j]; best = j == int(np.argmax(piv.values[i]))
            ax.text(j, i, f"{v:.3f}", ha="center", va="center", fontsize=9.5, fontweight="bold" if best else "normal",
                    color="white" if v > 0.6 else INK)
    ax.set_xticks(range(3), [SHORT[c] for c in piv.columns]); ax.set_yticks(range(len(order)), order)
    ax.xaxis.tick_top()
    for sp in ax.spines.values(): sp.set_visible(False)
    ax.set_title("Failure-class F1 (mean of 5 test sets). Bold = best scenario for that model", fontsize=10, color=INK, pad=38)
    save(fig, "imb_05_f1_heatmap_all_models.png")


def accuracy_trap():
    s = pd.read_csv(IMB / "summary_mean_5splits.csv").set_index(["model", "scenario"])
    models = ["Random Forest (default)", "Decision Tree", "KNN", "SVM (RBF)", "Neural Network (MLP)",
              "Logistic Regression", "Naive Bayes", "Gradient Boosting", "Tuned RF (t = 0.5)"]
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, met, ttl in ((axs[0], "accuracy", "Accuracy on the real test set"), (axs[1], "f1", "Failure-class F1")):
        y = np.arange(len(models)); h = 0.26
        for j, sc in enumerate(C):
            ax.barh(y + (j - 1) * (h + 0.01), [s.loc[(m, sc), met] for m in models], h, color=C[sc], label=sc)
        ax.set_yticks(y, models); ax.invert_yaxis(); ax.set_xlim(0, 1); ax.xaxis.grid(True, color=GRID)
        ax.set_axisbelow(True); ax.set_title(ttl, fontsize=10.5, color=INK)
    axs[0].axvline(0.966, color=INK, lw=1, ls="--")
    axs[0].text(0.95, len(models) - 0.35, "always 'normal' = 96.6 %", ha="right", va="top", fontsize=8, color=INK)
    h, l = axs[1].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, fontsize=9, loc="lower center", ncol=3, bbox_to_anchor=(0.55, -0.06))
    save(fig, "imb_06_accuracy_vs_f1_all_models.png")


def smote_illustration():
    df = add_features(load_dataset()); y = df[TARGET].to_numpy(); tr, _, _ = make_split(y, 42)
    cols = ["Rotational speed [rpm]", "Torque [Nm]"]; X = df.loc[tr, FEATURE_SETS["physics"]]; yt = y[tr]
    Xs, ys = SMOTE(random_state=42).fit_resample(X, yt); syn = Xs.iloc[len(X):]
    Xu, yu = RandomUnderSampler(random_state=42).fit_resample(X, yt)
    fig, axs = plt.subplots(1, 3, figsize=(12, 3.9), sharex=True, sharey=True)
    panels = [("S1 Imbalanced: 5,797 normal, 203 failure", X[yt == 0], X[yt == 1], None),
              ("S2 Undersampled: 203 normal, 203 failure", Xu[yu == 0], Xu[yu == 1], None),
              ("S3 SMOTE: 5,797 normal, 5,797 failure", X[yt == 0], X[yt == 1], syn)]
    for ax, (t, n, f, s) in zip(axs, panels):
        ax.scatter(n[cols[0]], n[cols[1]], s=4, color="#c4c4c4", label="Normal", rasterized=True)
        ax.scatter(f[cols[0]], f[cols[1]], s=10, color="#ec4647", label="Real failure")
        if s is not None:
            ax.scatter(s[cols[0]], s[cols[1]], s=3, color="#00b894", alpha=0.35, label="Synthetic failure (SMOTE)", rasterized=True)
        ax.set_title(t, fontsize=9.5, color=INK); ax.set_xlabel("Rotational speed [rpm]")
        ax.legend(frameon=False, fontsize=7.5, loc="upper right", markerscale=2)
    axs[0].set_ylabel("Torque [Nm]")
    save(fig, "imb_07_resampling_illustration.png")


def box(ax, x, y, w, h, text, fc, ec=INK, fs=8.5, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc=fc, ec=ec, lw=1.2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=INK, fontweight="bold" if bold else "normal", wrap=True)


def arrow(ax, x1, y1, x2, y2):
    ax.annotate("", (x2, y2), (x1, y1), arrowprops=dict(arrowstyle="-|>", color=INK2, lw=1.3))


def study_flowchart():
    fig, ax = plt.subplots(figsize=(11, 5.6)); ax.set_xlim(0, 11); ax.set_ylim(0, 5.6); ax.axis("off")
    box(ax, 0.2, 4.4, 2.2, 0.9, "AI4I 2020 dataset\n10,000 records\n(339 failures, 3.4 %)", "#cce3fd", bold=True)
    arrow(ax, 2.4, 4.85, 2.9, 4.85)
    box(ax, 2.8, 4.4, 2.8, 0.9, "Stratified split, 5 seeds\nTrain 6,000 | Val 2,000\nTest 2,000", "#f3f3f3")
    arrow(ax, 4.2, 4.4, 4.2, 3.95)
    box(ax, 2.9, 3.15, 2.6, 0.8, "Training set only\n5,797 normal : 203 failure", "#f3f3f3")
    for i, (sc, txt) in enumerate([("S1 Imbalanced", "S1  No balancing\n5,797 : 203"),
                                   ("S2 Undersampled 50:50", "S2  Random undersampling\n203 : 203"),
                                   ("S3 SMOTE 50:50", "S3  SMOTE oversampling\n5,797 : 5,797")]):
        x = 0.4 + i * 3.6
        arrow(ax, 4.2, 3.15, x + 1.4, 2.65)
        box(ax, x, 1.85, 2.8, 0.8, txt, C[sc] + "33", ec=C[sc], bold=True)
        arrow(ax, x + 1.4, 1.85, x + 1.4, 1.45)
        box(ax, x, 0.65, 2.8, 0.8, "8 baseline models + tuned RF\n(grid search, 5-fold CV,\nbalancing inside each fold)", "#ffffff", fs=8)
    box(ax, 6.2, 4.4, 4.6, 0.9, "Validation & test sets keep the REAL 3.4 % failure rate\n(never balanced, never seen in training)", "#fde2d4", ec="#f47230")
    arrow(ax, 5.6, 4.85, 6.2, 4.85)
    box(ax, 1.5, 0.0, 8.0, 0.45, "Same real test set for all: accuracy, 50:50-test accuracy, precision, recall, F1, PR-AUC", "#cce3fd", fs=8.5)
    for i in range(3):
        arrow(ax, 1.8 + i * 3.6, 0.65, 5.5, 0.45)
    save(fig, "imb_00_study_flowchart.png")


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    study_flowchart(); class_counts(); accuracy_vs_f1(); confusion(); pr_curves(); f1_heatmap(); accuracy_trap(); smote_illustration()


if __name__ == "__main__":
    main()
