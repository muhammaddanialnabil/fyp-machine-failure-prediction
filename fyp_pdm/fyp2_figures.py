"""Figures of the FYP2 additions: data check, tool-change rule, cost threshold.   python -m fyp_pdm.fyp2_figures"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .config import RESULTS_DIR, TOOL_CHANGE_AT_MIN
from .figures import AQUA, BLUE, GRAY, GRAY_LIGHT, GRID, INK, INK2, ORANGE, title

DATA, COST, WEAR = (RESULTS_DIR / d for d in ("data_study", "cost", "tool_wear"))


def save(fig, folder, name):
    (folder / "figures").mkdir(parents=True, exist_ok=True)
    fig.savefig(folder / "figures" / name, dpi=200); plt.close(fig); print("  wrote", name)


def learning_curve():
    s = pd.read_csv(DATA / "summary.csv"); c = s[s.key.str.startswith("size_")]; rules = s[s.key == "rules"].iloc[0]
    fig, ax = plt.subplots(figsize=(7.4, 4.1)); fig.subplots_adjust(left=0.09, right=0.97, top=0.82, bottom=0.14)
    ax.fill_between(c.n_train, c.f1_mean - c.f1_std, c.f1_mean + c.f1_std, color=BLUE, alpha=0.13, lw=0)
    ax.plot(c.n_train, c.f1_mean, color=BLUE, lw=2, marker="o", ms=7, mec="white", mew=1.2)
    for n, v in zip(c.n_train, c.f1_mean):
        ax.annotate(f"{v:.3f}", (n, v), (0, -17), textcoords="offset points", ha="center", fontsize=8.5, color=INK)
    ax.axhline(rules.f1_mean, color=INK2, lw=1.3, ls="--")
    ax.text(1000, rules.f1_mean + 0.006, f"documented failure rules used directly: {rules.f1_mean:.3f}", fontsize=8.8, color=INK2)
    ax.set_xlabel("Training records (3.39 % failures)"); ax.set_ylabel("Failure-class F1 on the test set")
    ax.set_ylim(0.62, 0.96); ax.grid(axis="y", color=GRID)
    title(fig, "Each extra record adds less, and the curve nears the limit of the data",
          "Mean of 20 splits, band is one standard deviation, threshold from out-of-fold predictions")
    save(fig, DATA, "learning_curve.png")


def retrain_options():
    r = pd.read_csv(DATA / "runs.csv").pivot(index="seed", columns="key", values="f1")
    t = pd.read_csv(DATA / "tests.csv").set_index("comparison")
    items = [("Retrain on 8,000 records\n(training + validation)", r["size_8000"] - r["current"], t.loc["retrain on 8,000 vs current model"]),
             ("Remove the rows with\ncontradicting labels", r["clean"] - r["current"], t.loc["contradicting labels removed vs current model"])]
    fig, ax = plt.subplots(figsize=(7.4, 3.3)); fig.subplots_adjust(left=0.26, right=0.97, top=0.78, bottom=0.17)
    rng = np.random.default_rng(1)
    for i, (name, d, p) in enumerate(items[::-1]):
        ax.scatter(d, i + rng.uniform(-0.13, 0.13, len(d)), s=26, color=GRAY_LIGHT, edgecolor=INK2, lw=0.5, zorder=2)
        half = 2.093 * d.std(ddof=1) / np.sqrt(len(d))
        ax.plot([d.mean() - half, d.mean() + half], [i, i], color=BLUE, lw=3, zorder=3)
        ax.scatter([d.mean()], [i], s=80, color=BLUE, edgecolor="white", lw=1.2, zorder=4)
        ax.text(d.mean(), i + 0.23, f"{d.mean():+.3f} (p = {p.f1_wilcoxon_p:.2f})", ha="center", fontsize=9, color=INK)
    ax.axvline(0, color=INK2, lw=1); ax.set_yticks([0, 1], [x[0] for x in items[::-1]]); ax.set_ylim(-0.45, 1.5)
    ax.set_xlabel("Change in test F1 against the deployed recipe"); ax.grid(axis="x", color=GRID)
    title(fig, "Changing the training data does not change F1 reliably",
          "Each grey dot is one of 20 splits. Blue: mean and 95 % interval. Wilcoxon signed-rank p-value")
    fig.texts[1].set_position((0.012, 0.90))
    save(fig, DATA, "retrain_options.png")


def cost_figure():
    c = pd.read_csv(COST / "cost_summary.csv")
    fig, ax = plt.subplots(1, 2, figsize=(8.2, 3.7)); fig.subplots_adjust(left=0.075, right=0.985, top=0.76, bottom=0.17, wspace=0.24)
    x = np.arange(len(c)); sig = c.wilcoxon_p < 0.05
    ax[0].bar(x, c.saving_percent, width=0.62, color=[BLUE if (s and v > 0) else GRAY_LIGHT for s, v in zip(sig, c.saving_percent)])
    for i, v in enumerate(c.saving_percent):
        ax[0].text(i, v + (1.5 if v >= 0 else -4.6), f"{round(v) + 0:d} %", ha="center", fontsize=8.8, color=INK)
    ax[0].axhline(0, color=INK2, lw=0.9); ax[0].set_ylim(-11, 70); ax[0].set_title("Cost saved by the cost threshold", fontsize=9.5, loc="left", color=INK2)
    ax[1].plot(x, c.missed_cost, color=ORANGE, lw=2, marker="o", ms=6, mec="white", label="missed failures (of 68)")
    ax[1].plot(x, c.false_alarms_cost, color=BLUE, lw=2, marker="s", ms=6, mec="white", label="false alarms (of 1,932 normal)")
    ax[1].set_yscale("symlog", linthresh=10); ax[1].set_yticks([0, 5, 10, 50, 200], ["0", "5", "10", "50", "200"])
    ax[1].legend(frameon=False, fontsize=8.6, loc="upper left"); ax[1].set_ylim(0, 420)
    ax[1].set_title("Records per test set with the cost threshold", fontsize=9.5, loc="left", color=INK2)
    for a in ax:
        a.set_xticks(x, c.ratio); a.set_xlabel("Cost of one missed failure (in false alarms)"); a.grid(axis="y", color=GRID)
    title(fig, "The F1 threshold is fine until a missed failure costs about 20 false alarms", "Mean of 20 test sets. Blue bars: significant saving (Wilcoxon p < 0.05)")
    fig.texts[1].set_position((0.012, 0.905))
    save(fig, COST, "cost_threshold.png")


def tool_change():
    t = pd.read_csv(WEAR / "tool_change_limits.csv"); pick = t.limit_min == TOOL_CHANGE_AT_MIN; x = np.arange(len(t))
    fig, ax = plt.subplots(1, 2, figsize=(8.2, 3.5)); fig.subplots_adjust(left=0.065, right=0.985, top=0.76, bottom=0.17, wspace=0.2)
    for a, v, lab, fmt in ((ax[0], t.twf_prevented, "Tool-wear failures avoided (of 46)", "{:.0f}"),
                           (ax[1], t.mean_tool_minutes_given_up, "Mean tool life given up per change (min)", "{:.0f}")):
        a.bar(x, v, width=0.62, color=[BLUE if p else GRAY_LIGHT for p in pick])
        for i, k in enumerate(v):
            a.text(i, k + max(v) * 0.02, fmt.format(k), ha="center", fontsize=8.8, color=INK)
        a.set_xticks(x, t.limit_min.astype(int)); a.set_xlabel("Change the tool when wear reaches (min)")
        a.set_title(lab, fontsize=9.5, loc="left", color=INK2); a.set_ylim(0, max(v) * 1.14); a.grid(axis="y", color=GRID)
    title(fig, "Changing the tool at 195 min avoids every recorded tool-wear failure",
          "All 120 tool lives in the 10,000 records, read in time order. Blue: the limit used in the application")
    fig.texts[1].set_position((0.012, 0.90))
    save(fig, WEAR, "tool_change_limit.png")


def main():
    learning_curve(); retrain_options(); cost_figure(); tool_change()


if __name__ == "__main__":
    main()
