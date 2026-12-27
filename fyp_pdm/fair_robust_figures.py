"""Figure for the FYP2 20-split robustness study.   python -m fyp_pdm.fair_robust_figures

Reads results/fair_robust/robust_runs.csv and writes results/fair_robust/figures/robust_f1_20splits.png
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .figures import BLUE, ORANGE, AQUA, GRAY, GRAY_LIGHT, INK, INK2, GRID, title
from .fair_robustness import OUT

plt.rcParams["font.family"] = "DejaVu Sans"
ORDER = ["Standard RF", "Gradient boosting", "Decision tree", "Random Forest"]
LABEL = {"Standard RF": "Standard RF\n(defaults, 6 raw inputs, t = 0.5)",
         "Gradient boosting": "Gradient boosting\n(tuned, 9 inputs)",
         "Decision tree": "Decision tree\n(tuned, 9 inputs)",
         "Random Forest": "Random Forest\n(tuned, 9 inputs)"}
COL = {"Standard RF": GRAY_LIGHT, "Gradient boosting": AQUA, "Decision tree": ORANGE, "Random Forest": BLUE}


def main():
    runs = pd.read_csv(OUT / "robust_runs.csv")
    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    fig.subplots_adjust(left=0.30, right=0.97, top=0.84, bottom=0.13)
    rng = np.random.default_rng(0)
    for i, m in enumerate(ORDER):
        v = runs.loc[runs.method == m, "f1"].to_numpy()
        ax.boxplot(v, positions=[i], vert=False, widths=0.5, patch_artist=True, showfliers=False,
                   boxprops=dict(facecolor=COL[m], alpha=0.35, edgecolor=INK2), medianprops=dict(color=INK, lw=1.6),
                   whiskerprops=dict(color=INK2), capprops=dict(color=INK2))
        ax.scatter(v, i + rng.uniform(-0.12, 0.12, len(v)), s=14, color=COL[m], edgecolor=INK2, lw=0.4, zorder=3)
        ax.text(v.max() + 0.006, i, f"mean {v.mean():.3f}", va="center", fontsize=8.5, color=INK)
    ax.set_yticks(range(len(ORDER)), [LABEL[m] for m in ORDER], fontsize=8.5)
    ax.set_xlabel("Failure-class F1 on the test set", fontsize=9)
    ax.grid(axis="x", color=GRID); ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    lo = runs.f1.min()
    ax.set_xlim(max(0, lo - 0.03), 1.0)
    title(fig, "Test F1 over the same 20 stratified splits",
          "Each dot is one split. Tuned models: same 36-setting grid, 5-fold CV by PR-AUC, threshold from validation")
    (OUT / "figures").mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "figures" / "robust_f1_20splits.png", dpi=200)
    print("wrote", OUT / "figures" / "robust_f1_20splits.png")


if __name__ == "__main__":
    main()
