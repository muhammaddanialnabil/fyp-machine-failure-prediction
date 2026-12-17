"""Figures and tables for the fair ten-model comparison.   python -m fyp_pdm.fair_figures

Reads results/fair/*.csv written by fair_comparison.py and writes results/fair/figures/*.png
plus results/fair/tables_*.csv used in the report.
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch, Patch

from .figures import BLUE, ORANGE, AQUA, GRAY, GRAY_LIGHT, INK, INK2, GRID, SURFACE, title
from .fair_comparison import OUT

plt.rcParams["font.family"] = "DejaVu Sans"
FIG = OUT / "figures"
RAW, ENG = "raw (6 inputs)", "engineered (9 inputs)"
SHORT = {"Random Forest": "Random Forest", "Gradient boosting": "Gradient boosting", "Decision tree": "Decision tree",
         "KNN": "KNN", "SVM (RBF)": "SVM (RBF)", "Neural network (MLP)": "Neural network (MLP)",
         "Logistic regression": "Logistic regression", "Naive Bayes": "Naive Bayes", "k-means": "k-means",
         "Isolation Forest": "Isolation Forest"}


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / name, dpi=200)
    plt.close(fig)
    print("  wrote", name)


def load():
    runs = pd.read_csv(OUT / "fair_all_runs.csv")
    runs["inputs"] = runs["inputs"].str.strip()
    return runs


def summary(runs):
    g = runs.groupby(["inputs", "setting", "method"])
    s = g.agg(f1_mean=("f1", "mean"), f1_std=("f1", "std"), precision=("precision", "mean"),
              recall=("recall", "mean"), pr_auc=("pr_auc", "mean"), mcc=("mcc", "mean"),
              bal_acc=("balanced_accuracy", "mean"), accuracy=("accuracy", "mean"),
              fp=("fp", "sum"), fn=("fn", "sum"), tp=("tp", "sum"),
              search_s=("search_seconds", "mean"), ms=("predict_ms_per_record", "mean"), n=("seed", "nunique"))
    return s.reset_index()


def fig_main_bars(s):
    """Tuned F1, 10 models, raw vs engineered inputs, mean ± SD over splits."""
    t = s[s.setting == "tuned"]
    order = t[t.inputs == ENG].sort_values("f1_mean")["method"].tolist()
    fig, ax = plt.subplots(figsize=(8.6, 5.4))
    fig.subplots_adjust(left=0.25, right=0.97, top=0.84, bottom=0.11)
    y = np.arange(len(order))
    for off, inp, col, lab in [(-0.19, RAW, GRAY_LIGHT, "6 raw inputs"), (0.19, ENG, BLUE, "9 inputs (+ engineered)")]:
        d = t[t.inputs == inp].set_index("method").loc[order]
        cols = [col] * len(order)
        ax.barh(y + off, d["f1_mean"], height=0.36, color=cols, xerr=d["f1_std"],
                error_kw=dict(ecolor=INK2, lw=0.9, capsize=2), label=lab)
        for yi, v, sd in zip(y + off, d["f1_mean"], d["f1_std"].fillna(0)):
            ax.text(v + sd + 0.015, yi, f"{v:.3f}", va="center", fontsize=7.6, color=INK2)
    ax.set_yticks(y, [SHORT[m] for m in order])
    ax.set_xlim(0, 1.08); ax.set_xticks(np.arange(0, 1.01, 0.2)); ax.set_xlabel("Failure-class F1 on the test set (mean ± SD, 5 splits)")
    ax.grid(axis="x"); ax.legend(loc="lower right", frameon=False, fontsize=8.5)
    title(fig, "Every model tuned with the same 36-setting budget",
          "Same splits, same inputs, same CV and threshold rule. Engineered inputs lift almost every model.")
    save(fig, "fair_01_tuned_f1_bars.png")


def fig_heatmap(s):
    cols = [(RAW, "default"), (RAW, "tuned"), (ENG, "default"), (ENG, "tuned")]
    labs = ["6 inputs\ndefault", "6 inputs\ntuned", "9 inputs\ndefault", "9 inputs\ntuned"]
    order = s[(s.inputs == ENG) & (s.setting == "tuned")].sort_values("f1_mean", ascending=False)["method"].tolist()
    M = np.array([[s[(s.inputs == i) & (s.setting == st) & (s.method == m)]["f1_mean"].iloc[0] for i, st in cols]
                  for m in order])
    fig, ax = plt.subplots(figsize=(7.4, 5.9))
    fig.subplots_adjust(left=0.27, right=0.97, top=0.78, bottom=0.03)
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("b", ["#f4f3ef", "#9cc3f0", "#2a78d6", "#0d366b"])
    ax.imshow(M, cmap=cmap, vmin=0, vmax=1, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, f"{M[i, j]:.3f}", ha="center", va="center", fontsize=9,
                    color="white" if M[i, j] > 0.6 else INK, fontweight="bold" if j == 3 and i == 0 else None)
    ax.set_xticks(range(4), labs); ax.set_yticks(range(len(order)), [SHORT[m] for m in order])
    ax.tick_params(length=0); [sp.set_visible(False) for sp in ax.spines.values()]
    ax.xaxis.tick_top()
    title(fig, "F1 of each model: defaults vs tuned, raw vs engineered inputs",
          "Mean over five splits. Tuning moves most models a little, the engineered inputs move them a lot.")
    save(fig, "fair_02_f1_heatmap.png")


def fig_per_split(runs):
    t = runs[(runs.setting == "tuned") & (runs.inputs == ENG)]
    top = t.groupby("method")["f1"].mean().sort_values(ascending=False).index[:5].tolist()
    seeds = sorted(t.seed.unique(), key=lambda x: [42, 1, 2, 3, 4].index(x) if x in [42, 1, 2, 3, 4] else 99)
    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    fig.subplots_adjust(left=0.09, right=0.74, top=0.82, bottom=0.13)
    pal = [BLUE, ORANGE, AQUA, GRAY, "#7a5bd0"]
    for m, c in zip(top, pal):
        d = t[t.method == m].set_index("seed").loc[seeds]
        ax.plot(range(len(seeds)), d["f1"], marker="o", color=c, lw=2.2 if m == "Random Forest" else 1.4, label=m)
    ax.set_xticks(range(len(seeds)), [f"split {s}" for s in seeds])
    ax.set_ylabel("Test F1 (tuned, 9 inputs)"); ax.grid(axis="y")
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False)
    title(fig, "The top five models on each split", "Random Forest and the decision tree run close together, gradient boosting is lower on every split.")
    save(fig, "fair_03_per_split.png")


def fig_protocol():
    fig, ax = plt.subplots(figsize=(9.6, 4.4)); ax.axis("off")
    fig.subplots_adjust(0.01, 0.01, 0.99, 0.86)
    ax.set_xlim(0, 100); ax.set_ylim(0, 50)

    def box(x, y, w, h, txt, fc="#eaf2fc", ec=BLUE, fs=8.4, bold=False):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2", fc=fc, ec=ec, lw=1.1))
        ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=fs, color=INK,
                fontweight="bold" if bold else None, wrap=True)

    def arrow(x1, y1, x2, y2):
        ax.annotate("", (x2, y2), (x1, y1), arrowprops=dict(arrowstyle="-|>", color=INK2, lw=1.1))

    box(1, 30, 15, 14, "AI4I 2020\n10,000 records\n339 failures", fc="#f4f3ef", ec=GRAY, bold=True)
    box(21, 30, 17, 14, "5 stratified splits\n60 / 20 / 20\nseeds 42, 1, 2, 3, 4")
    box(43, 37, 16, 8, "6 raw inputs")
    box(43, 27, 16, 8, "9 inputs\n(+ P, ΔT, S)")
    box(64, 30, 17, 14, "10 models\ndefaults  +\n36-setting grid each")
    box(85.5, 30, 13.5, 14, "5-fold CV\non training\nscored by PR-AUC")
    box(64, 5, 17, 14, "Threshold = best F1\non validation set", fc="#fdf0ea", ec=ORANGE)
    box(43, 5, 16, 14, "Test set used once:\nF1, precision, recall,\nPR-AUC, MCC", fc="#fdf0ea", ec=ORANGE)
    box(21, 5, 17, 14, "Friedman test\nmean rank\npaired t / Wilcoxon", fc="#e8f7f1", ec=AQUA)
    box(1, 5, 15, 14, "Fair ranking of\nthe 10 models", fc="#e8f7f1", ec=AQUA, bold=True)
    arrow(16.5, 37, 20.5, 37); arrow(38.5, 39, 42.5, 41); arrow(38.5, 35, 42.5, 31)
    arrow(59.5, 41, 63.5, 39); arrow(59.5, 31, 63.5, 35); arrow(81.5, 37, 85, 37)
    arrow(92, 29.5, 81.5, 15); arrow(63.5, 12, 59.5, 12); arrow(42.5, 12, 38.5, 12); arrow(20.5, 12, 16.5, 12)
    title(fig, "Fair comparison protocol", "Every model gets the same data, inputs, tuning budget, CV, scoring and threshold rule.")
    save(fig, "fair_00_protocol.png")


def stats_table():
    st = pd.read_csv(OUT / "fair_stats.csv")
    return st


def best_params_table():
    bp = pd.read_csv(OUT / "fair_best_params.csv")
    bp["inputs"] = bp["inputs"].str.strip()
    rows = []
    for (inp, m), d in bp.groupby(["inputs", "method"]):
        counts = d["best_params"].value_counts()
        main = d[d.seed == 42]["best_params"]
        rows.append(dict(inputs=inp, method=m, seed42=main.iloc[0] if len(main) else "",
                         most_common=counts.index[0], times_chosen=int(counts.iloc[0]), splits=len(d),
                         cv_pr_auc=d["cv_pr_auc"].mean()))
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "table_best_params.csv", index=False)
    return out


def main():
    runs = load()
    s = summary(runs)
    s.to_csv(OUT / "table_summary.csv", index=False)
    fig_protocol(); fig_main_bars(s); fig_heatmap(s); fig_per_split(runs)
    best_params_table()
    print(s[s.setting == "tuned"].sort_values(["inputs", "f1_mean"], ascending=[True, False])
          [["inputs", "method", "f1_mean", "f1_std", "pr_auc", "mcc", "n"]].to_string(index=False))


if __name__ == "__main__":
    main()
