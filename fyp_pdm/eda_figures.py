"""Exploratory data analysis (EDA) figures and numbers for the report.   python -m fyp_pdm.eda_figures

Writes results/figures/e01..e06 and results/tables/eda_descriptive_stats.csv + eda_summary.json.
Every number quoted in the data-analysis chapter comes from these two files.
Same colour rules as figures.py: gray = normal records, orange = failures, blue = highlighted region.
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .config import POWER_MAX_W, POWER_MIN_W, LOW_DELTA_T_K, LOW_SPEED_RPM, STRAIN_LIMIT_MINNM, TARGET
from .data import load_dataset
from .features import add_features
from .figures import BLUE, GRAY, GRAY_LIGHT, GRID, INK, INK2, ORANGE, T, save


def title(fig, text, sub=None):
    """Title and subtitle at fixed distances (in inches) from the top, so short figures do not overlap."""
    h = fig.get_figheight()
    fig.text(0.012, 1 - 0.10 / h, text, fontsize=12, fontweight="bold", va="top", ha="left")
    if sub:
        fig.text(0.012, 1 - 0.36 / h, sub, fontsize=9, color=INK2, va="top", ha="left")
    fig.subplots_adjust(top=1 - 0.75 / h)

SENS = ["Air temperature [K]", "Process temperature [K]", "Rotational speed [rpm]", "Torque [Nm]", "Tool wear [min]"]
SHORT = {"Air temperature [K]": "Air temperature (K)", "Process temperature [K]": "Process temperature (K)",
         "Rotational speed [rpm]": "Rotational speed (rpm)", "Torque [Nm]": "Torque (Nm)",
         "Tool wear [min]": "Tool wear (min)", "power_W": "Mechanical power (W)",
         "temp_diff_K": "Temperature difference (K)", "strain_minNm": "Tool strain (min·Nm)"}


def stats(df):
    rows = []
    for col in [*SENS, "power_W", "temp_diff_K", "strain_minNm"]:
        for lab, part in (("all", df), ("normal", df[df[TARGET] == 0]), ("failure", df[df[TARGET] == 1])):
            s = part[col]
            rows.append({"variable": col, "group": lab, "count": len(s), "mean": s.mean(), "std": s.std(),
                         "min": s.min(), "q1": s.quantile(0.25), "median": s.median(), "q3": s.quantile(0.75),
                         "max": s.max()})
    out = pd.DataFrame(rows); out.to_csv(T / "eda_descriptive_stats.csv", index=False)
    return out


def e01_balance(df):
    n_fail = int(df[TARGET].sum()); n_norm = len(df) - n_fail
    fig, ax = plt.subplots(figsize=(6.8, 3.0))
    fig.subplots_adjust(left=0.14, right=0.97, bottom=0.2)
    ax.barh([1, 0], [n_norm, n_fail], color=[GRAY_LIGHT, ORANGE], height=0.55, edgecolor="none")
    ax.set_yticks([1, 0], ["Normal", "Failure"]); ax.xaxis.grid(True); ax.set_xlim(0, 12500)
    ax.text(n_norm + 120, 1, f"{n_norm:,} (96.61 %)", va="center", color=INK)
    ax.text(n_fail + 120, 0, f"{n_fail} (3.39 %)", va="center", color=INK)
    ax.set_xlabel("Number of records")
    title(fig, "Only 339 of 10,000 records are failures", "About one failure for every 28 normal records.")
    save(fig, "e01_class_balance.png")
    return {"normal": n_norm, "failure": n_fail, "ratio_normal_per_failure": n_norm / n_fail}


def e02_histograms(df):
    fig, axes = plt.subplots(1, 5, figsize=(10.4, 3.4))
    fig.subplots_adjust(left=0.05, right=0.99, bottom=0.18, wspace=0.35)
    for ax, col in zip(axes, SENS):
        bins = np.linspace(df[col].min(), df[col].max(), 30)
        ax.hist(df.loc[df[TARGET] == 0, col], bins=bins, density=True, color=GRAY_LIGHT, label="Normal")
        ax.hist(df.loc[df[TARGET] == 1, col], bins=bins, density=True, histtype="step", lw=2, color=ORANGE, label="Failure")
        ax.set_title(SHORT[col], fontsize=9, color=INK); ax.set_yticks([])
    axes[0].legend(frameon=False, fontsize=8, loc="upper left")
    title(fig, "Failure records sit in the tails of torque, speed and tool wear",
          "Share of records in each bin (each group scaled to the same area). Gray = normal, orange line = failure.")
    save(fig, "e02_sensor_histograms.png")


def e03_type(df):
    g = df.groupby("Type")[TARGET].agg(["mean", "sum", "count"]).loc[["L", "M", "H"]]
    fig, ax = plt.subplots(figsize=(6.8, 3.0))
    fig.subplots_adjust(left=0.27, right=0.97, bottom=0.2)
    ax.barh([2, 1, 0], g["mean"] * 100, color=BLUE, height=0.55)
    ax.set_yticks([2, 1, 0], [f"L (low), n={g.loc['L','count']:,}", f"M (medium), n={g.loc['M','count']:,}",
                              f"H (high), n={g.loc['H','count']:,}"])
    for y, (t, r) in zip([2, 1, 0], g.iterrows()):
        ax.text(r["mean"] * 100 + 0.05, y, f"{r['mean']*100:.1f} % ({int(r['sum'])} failures)", va="center", color=INK)
    ax.set_xlim(0, 5.2); ax.xaxis.grid(True); ax.set_xlabel("Failure rate (%)")
    title(fig, "Low-quality (L) products fail most often", "Failure rate by product quality type.")
    save(fig, "e03_failure_rate_by_type.png")
    return {t: {"records": int(r["count"]), "failures": int(r["sum"]), "rate_percent": round(r["mean"] * 100, 2)}
            for t, r in g.iterrows()}


def e04_engineered(df):
    cols = ["power_W", "temp_diff_K", "strain_minNm"]
    fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.6))
    fig.subplots_adjust(left=0.07, right=0.99, bottom=0.12, wspace=0.4)
    for ax, col in zip(axes, cols):
        b = ax.boxplot([df.loc[df[TARGET] == 0, col], df.loc[df[TARGET] == 1, col]], widths=0.5, patch_artist=True,
                       medianprops=dict(color=INK, lw=1.2),
                       flierprops=dict(marker="o", markersize=2, markerfacecolor=GRAY, markeredgecolor="none"))
        for patch, c in zip(b["boxes"], [GRAY_LIGHT, ORANGE]):
            patch.set_facecolor(c); patch.set_edgecolor(INK2)
        ax.set_xticks([1, 2], ["Normal", "Failure"]); ax.set_title(SHORT[col], fontsize=9.5, color=INK); ax.yaxis.grid(True)
    axes[0].axhline(POWER_MIN_W, color=BLUE, lw=1, ls="--"); axes[0].axhline(POWER_MAX_W, color=BLUE, lw=1, ls="--")
    axes[1].axhline(LOW_DELTA_T_K, color=BLUE, lw=1, ls="--")
    axes[2].axhline(STRAIN_LIMIT_MINNM["L"], color=BLUE, lw=1, ls="--")
    title(fig, "The three engineered inputs separate failures more clearly than raw sensors",
          "Dashed blue lines: limits from the dataset documentation (power 3,500 and 9,000 W; ΔT 8.6 K; strain 11,000 for type L).")
    save(fig, "e04_engineered_features.png")


def e05_heat(df):
    fig, ax = plt.subplots(figsize=(6.8, 4.4))
    fig.subplots_adjust(left=0.12, right=0.97, bottom=0.13)
    n = df[df[TARGET] == 0]; f = df[df[TARGET] == 1]
    ax.add_patch(plt.Rectangle((df["Rotational speed [rpm]"].min() - 20, df["temp_diff_K"].min() - 0.1),
                               LOW_SPEED_RPM - df["Rotational speed [rpm]"].min() + 20, LOW_DELTA_T_K - df["temp_diff_K"].min() + 0.1,
                               color=BLUE, alpha=0.10, lw=0))
    ax.scatter(n["Rotational speed [rpm]"], n["temp_diff_K"], s=4, color=GRAY_LIGHT, label="Normal", rasterized=True)
    ax.scatter(f["Rotational speed [rpm]"], f["temp_diff_K"], s=10, color=ORANGE, label="Failure", edgecolor="white", lw=0.4)
    ax.set_xlabel("Rotational speed (rpm)"); ax.set_ylabel("Process − air temperature (K)"); ax.grid(True)
    ax.annotate("Heat-failure zone:\nΔT < 8.6 K and speed < 1,380 rpm", xy=(1340, 8.1), xytext=(1950, 7.75),
                color=INK, fontsize=8.5, arrowprops=dict(arrowstyle="->", color=INK2, lw=0.8))
    ax.legend(frameon=False, loc="upper right", markerscale=3)
    title(fig, "Heat dissipation failures need two conditions at once",
          "Neither temperature difference nor speed alone separates them, which is why ΔT is added as an input.")
    save(fig, "e05_heat_failure_zone.png")
    zone = (df["temp_diff_K"] < LOW_DELTA_T_K) & (df["Rotational speed [rpm]"] < LOW_SPEED_RPM)
    return {"records_in_zone": int(zone.sum()), "failures_in_zone": int(df.loc[zone, TARGET].sum()),
            "hdf_in_zone": int(df.loc[zone, "HDF"].sum()), "hdf_total": int(df["HDF"].sum())}


def e06_toolwear(df):
    bands = [0, 50, 100, 150, 200, 260]
    lab = ["0–49", "50–99", "100–149", "150–199", "200–253"]
    cut = pd.cut(df["Tool wear [min]"], bands, right=False, labels=lab)
    g = df.groupby(cut, observed=False)[TARGET].agg(["mean", "sum", "count"])
    fig, ax = plt.subplots(figsize=(6.8, 3.6))
    fig.subplots_adjust(left=0.1, right=0.97, bottom=0.17)
    colors = [GRAY] * 4 + [ORANGE]
    ax.bar(range(5), g["mean"] * 100, color=colors, width=0.6)
    for i, (k, r) in enumerate(g.iterrows()):
        ax.text(i, r["mean"] * 100 + 0.3, f"{r['mean']*100:.1f} %", ha="center", color=INK, fontsize=8.5)
    ax.set_xticks(range(5), lab); ax.set_xlabel("Tool wear (min)"); ax.set_ylabel("Failure rate (%)"); ax.yaxis.grid(True)
    title(fig, "Failure rate jumps once tool wear passes 200 minutes",
          "Failure rate in each tool-wear band (all failure modes together).")
    save(fig, "e06_failure_rate_by_tool_wear.png")
    return {str(k): {"records": int(r["count"]), "failures": int(r["sum"]), "rate_percent": round(r["mean"] * 100, 2)}
            for k, r in g.iterrows()}


def main():
    raw = load_dataset(); df = add_features(raw)
    T.mkdir(parents=True, exist_ok=True)
    st = stats(df)
    power_out = (df["power_W"] < POWER_MIN_W) | (df["power_W"] > POWER_MAX_W)
    lim = df["Type"].map(STRAIN_LIMIT_MINNM)
    over = df["strain_minNm"] > lim
    summary = {
        "balance": e01_balance(df), "by_type": e03_type(df), "heat_zone": e05_heat(df), "by_tool_wear": e06_toolwear(df),
        "power_outside_band": {"records": int(power_out.sum()), "failures": int(df.loc[power_out, TARGET].sum()),
                               "pwf": int(df.loc[power_out, "PWF"].sum()), "pwf_total": int(df["PWF"].sum())},
        "strain_over_limit": {"records": int(over.sum()), "failures": int(df.loc[over, TARGET].sum()),
                              "osf": int(df.loc[over, "OSF"].sum()), "osf_total": int(df["OSF"].sum())},
        "medians": {c: {"normal": float(df.loc[df[TARGET] == 0, c].median()), "failure": float(df.loc[df[TARGET] == 1, c].median())}
                    for c in [*SENS, "power_W", "temp_diff_K", "strain_minNm"]},
        "correlation_with_failure": {c: round(float(df[c].corr(df[TARGET])), 3)
                                     for c in [*SENS, "power_W", "temp_diff_K", "strain_minNm", "type_code"]},
        "corr_speed_torque": round(float(df["Rotational speed [rpm]"].corr(df["Torque [Nm]"])), 3),
        "corr_air_process": round(float(df["Air temperature [K]"].corr(df["Process temperature [K]"])), 3),
    }
    e02_histograms(df); e04_engineered(df)
    (T / "eda_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
