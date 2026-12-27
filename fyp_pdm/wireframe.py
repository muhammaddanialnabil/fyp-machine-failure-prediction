"""Hand-sketch style wireframe of the web application (low-fidelity, Miro-style).
python -m fyp_pdm.wireframe   ->  results/figures/web_app_wireframe.png
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle

from .config import RESULTS_DIR

INK = "#333333"


def rect(ax, x, y, w, h, fc="white", lw=1.4, r=0.15):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=INK, lw=lw))


def t(ax, x, y, s, fs=9, **k):
    k.setdefault("color", INK); ax.text(x, y, s, fontsize=fs, va="center", **k)


def main():
    with plt.xkcd(scale=0.6, length=120, randomness=2):
        plt.rcParams["font.family"] = ["DejaVu Sans"]
        fig, ax = plt.subplots(figsize=(13, 8.2)); ax.set_xlim(0, 26); ax.set_ylim(0, 16.4); ax.axis("off")
        # browser frame
        rect(ax, 0.3, 0.3, 25.4, 15.8, fc="#fbfbf8", lw=2)
        ax.plot([0.3, 25.7], [15.0, 15.0], color=INK, lw=1.4)
        for i, c in enumerate(["#ec4647", "#f2a600", "#0aac23"]):
            ax.add_patch(plt.Circle((0.9 + i * 0.55, 15.55), 0.18, color=c))
        rect(ax, 2.6, 15.25, 12, 0.6, r=0.25); t(ax, 2.9, 15.55, "fyp-machine-failure-prediction.streamlit.app", fs=8)
        # header
        t(ax, 0.8, 14.3, "MACHINE FAILURE PREDICTION - Tuned Random Forest", fs=14, fontweight="bold")
        t(ax, 0.8, 13.7, "Automated predictive maintenance monitor (AI4I 2020)", fs=9)
        # tabs
        tabs = ["Check one machine", "Live monitor", "Model performance", "Data analysis", "About"]
        x = 0.8
        for i, tb in enumerate(tabs):
            w = 0.42 * len(tb) * 0.55 + 1.2
            rect(ax, x, 12.6, w, 0.7, fc="#cce3fd" if i == 0 else "white", r=0.1); t(ax, x + 0.3, 12.95, tb, fs=9)
            x += w + 0.3
        # left: input panel
        rect(ax, 0.8, 1.0, 8.2, 11.2)
        t(ax, 1.2, 11.7, "1. Machine reading (inputs)", fs=11, fontweight="bold")
        fields = [("Product type", "L / M / H  v"), ("Air temperature [K]", "298.1"), ("Process temperature [K]", "308.6"),
                  ("Rotational speed [rpm]", "1,551"), ("Torque [Nm]", "42.8"), ("Tool wear [min]", "108")]
        for i, (lab, val) in enumerate(fields):
            yy = 10.7 - i * 1.25
            t(ax, 1.2, yy, lab, fs=9); rect(ax, 5.2, yy - 0.35, 3.4, 0.7, r=0.08); t(ax, 5.45, yy, val, fs=9)
        rect(ax, 1.2, 1.5, 7.4, 1.0, fc="#257de0", r=0.2)
        t(ax, 4.9, 2.0, "PREDICT", fs=12, ha="center", fontweight="bold", color="white", path_effects=[])
        t(ax, 1.2, 3.1, "Auto-computed: power, temp. difference,\ntool strain", fs=8)
        # middle: result
        rect(ax, 9.5, 6.4, 8.0, 5.8)
        t(ax, 9.9, 11.7, "2. Prediction result", fs=11, fontweight="bold")
        rect(ax, 9.9, 9.3, 7.2, 1.8, fc="#fde2d4", r=0.2)
        t(ax, 13.5, 10.55, "CRITICAL", fs=16, ha="center", fontweight="bold", color="#dc3c3d")
        t(ax, 13.5, 9.75, "Failure probability 0.87  (threshold 0.54)", fs=9, ha="center")
        t(ax, 9.9, 8.6, "Probability gauge", fs=9)
        ax.add_patch(Rectangle((9.9, 7.7), 2.4, 0.5, fc="#0aac23", ec=INK)); ax.add_patch(Rectangle((12.3, 7.7), 2.4, 0.5, fc="#fbb315", ec=INK))
        ax.add_patch(Rectangle((14.7, 7.7), 2.4, 0.5, fc="#dc3c3d", ec=INK)); ax.plot([16.2, 16.2], [7.5, 8.4], color=INK, lw=3)
        t(ax, 9.9, 7.2, "NORMAL", fs=7.5); t(ax, 12.6, 7.2, "WARNING", fs=7.5); t(ax, 15.2, 7.2, "CRITICAL", fs=7.5)
        # middle bottom: why
        rect(ax, 9.5, 1.0, 8.0, 5.0)
        t(ax, 9.9, 5.5, "3. Why? (explanation)", fs=11, fontweight="bold")
        for i, (lab, v) in enumerate([("Power", 0.9), ("Tool strain", 0.6), ("Torque", 0.45), ("Temp. difference", 0.3)]):
            yy = 4.6 - i * 0.85; t(ax, 9.9, yy, lab, fs=8.5)
            ax.add_patch(Rectangle((13.0, yy - 0.22), 4.0 * v, 0.44, fc="#84b9f3", ec=INK))
        t(ax, 9.9, 1.35, "Limit exceeded: power outside 3,500-9,000 W", fs=8)
        # right: action + log
        rect(ax, 18.0, 6.4, 7.2, 5.8)
        t(ax, 18.4, 11.7, "4. Automatic action", fs=11, fontweight="bold")
        for i, s in enumerate(["[x] Stop command sent (simulated)", "[x] Work order WO-0061 opened",
                               "[x] Alert logged with time stamp", "[ ] Technician acknowledged"]):
            t(ax, 18.4, 10.7 - i * 0.9, s, fs=8.5)
        rect(ax, 18.4, 6.8, 3.0, 0.8, fc="#ffffff", r=0.15); t(ax, 19.9, 7.2, "Download log", fs=8.5, ha="center")
        rect(ax, 21.8, 6.8, 3.0, 0.8, fc="#ffffff", r=0.15); t(ax, 23.3, 7.2, "Reset", fs=8.5, ha="center")
        rect(ax, 18.0, 1.0, 7.2, 5.0)
        t(ax, 18.4, 5.5, "5. Live monitor (stream)", fs=11, fontweight="bold")
        import numpy as np
        xs = np.linspace(18.5, 24.8, 40); ys = 2.2 + 0.4 * np.sin(xs * 2.1) + np.where(xs > 23.5, 2.0, 0)
        ax.plot(xs, ys, color="#257de0", lw=1.6); ax.plot([18.5, 24.8], [3.6, 3.6], color="#dc3c3d", lw=1, ls="--")
        t(ax, 18.5, 1.4, "records ->", fs=7.5); t(ax, 22.0, 3.85, "threshold", fs=7.5, color="#dc3c3d")
        # sticky notes (Miro-style annotations)
        notes = [(0.9, 0.35, "User types or uploads\nsensor readings"), (9.6, 0.35, "Colour + label + icon,\nnever colour alone"),
                 (18.1, 0.35, "Same model file as\noffline test (identical)")]
        for x0, y0, s in notes:
            ax.text(x0 + 3.6, y0 + 0.08, s, fontsize=7.5, color=INK, ha="center", va="bottom",
                    bbox=dict(boxstyle="square,pad=0.3", fc="#fff3b0", ec="#d2b400"))
        fig.savefig(RESULTS_DIR / "figures" / "web_app_wireframe.png", dpi=180, bbox_inches="tight")
        print("wrote web_app_wireframe.png")


if __name__ == "__main__":
    main()
