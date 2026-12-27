"""Figure for the MetroPT-3 real-machine validation: failure probability around each reported failure.

    python -m fyp_pdm.realdata_figures      (after python -m fyp_pdm.realdata_metropt)
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from .config import RESULTS_DIR
from .realdata_metropt import FAILURES

OUT = RESULTS_DIR / "realdata"
FIG = RESULTS_DIR / "figures"
STYLE = {"standard_rf": ("Standard RF", "#9aa5b1", 1.2), "rf_tuned_raw": ("Tuned RF, raw inputs", "#2a78d6", 1.4),
         "modified_rf": ("Tuned RF, engineered inputs", "#e8602c", 1.6)}


def main():
    p = pd.read_csv(OUT / "test_predictions.csv.gz", parse_dates=["time"])
    fig, axes = plt.subplots(len(FAILURES), 1, figsize=(8.6, 2.2 * len(FAILURES)), dpi=200)
    for k, (a, b) in enumerate(FAILURES):
        a, b = pd.Timestamp(a), pd.Timestamp(b)
        ax = axes[k]
        lo, hi = a - pd.Timedelta("24h"), b + pd.Timedelta("24h")
        ax.axvspan(a, b, color="#fbe3d6", label="Reported failure")
        for m, (lab, col, lw) in STYLE.items():
            d = p[(p.model == m) & (p.time >= lo) & (p.time <= hi)].sort_values("time")
            if len(d):
                ax.plot(d.time, d.p, color=col, lw=lw, label=lab)
                ax.axhline(d.threshold.iloc[0], color=col, lw=0.8, ls="--")
        d = p[(p.model == "modified_rf") & (p.time >= lo) & (p.time <= hi) & (p.lps > 0)]
        if len(d):
            ax.scatter(d.time, [1.03] * len(d), marker="v", s=14, color="#8a1c1c", label="LPS alarm (not an input)", zorder=4)
        ax.set_ylim(0, 1.08); ax.set_xlim(lo, hi)
        ax.set_title(f"Failure {k + 1}: {a:%d %b %H:%M} to {b:%d %b %H:%M} 2020", fontsize=9, loc="left")
        ax.set_ylabel("p(failure)", fontsize=8); ax.tick_params(labelsize=7)
        ax.grid(color="#eeeeee"); [ax.spines[s].set_visible(False) for s in ("top", "right")]
    h, l = axes[0].get_legend_handles_labels()
    for ax in axes[1:]:
        for hh, ll in zip(*ax.get_legend_handles_labels()):
            if ll not in l:
                h.append(hh); l.append(ll)
    fig.legend(h, l, loc="lower center", ncol=5, fontsize=7, frameon=False)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / "fig12_realdata_timeline_tuned.png")
    print("saved", FIG / "fig12_realdata_timeline_tuned.png")


if __name__ == "__main__":
    main()
