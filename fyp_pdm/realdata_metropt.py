"""FYP2 real-machine validation on MetroPT-3 (Metro do Porto train air compressor, Feb-Sep 2020).

Data: UCI dataset 791, doi 10.24432/C5VW3R, CC BY 4.0. Put "MetroPT3(AirCompressor).csv" in data/metropt3/.
Labels: the four failure windows (air leaks) published with the dataset on the UCI page.

Same three modifications as on AI4I 2020, adapted to a real time series:
  1. engineered physical features of the air production unit (duty cycle, load cycles, pressure decay
     when the compressor is not loading, pressure gaps, current x pressure, oil temperature rise, 1-hour trends);
  2. grid search scored by PR-AUC with grouped (failure-block) cross-validation;
  3. alarm threshold chosen on out-of-fold training predictions.
Evaluation: leave-one-failure-out, chronological blocks, 1-day gap between training and test blocks.
The LPS signal (the train's existing low-pressure alarm) is NOT an input, so the model has to find the
leak from the other signals, and the time of the first alarm can be compared with the LPS alarm.

    python -m fyp_pdm.realdata_metropt            (about 20-40 min on 2 cores)
"""
import json, sys, time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.model_selection import GridSearchCV, GroupKFold, cross_val_predict

from .config import RESULTS_DIR, ROOT
from .evaluate import best_f1_threshold, metrics

RAW_CSV = ROOT / "data" / "metropt3" / "MetroPT3(AirCompressor).csv"
OUT = RESULTS_DIR / "realdata"
WINDOW = "10min"
FAILURES = [  # UCI page, "failure information" (all: air leak, high stress)
    ("2020-04-18 00:00", "2020-04-18 23:59"),
    ("2020-05-29 23:30", "2020-05-30 06:00"),
    ("2020-06-05 10:00", "2020-06-07 14:30"),
    ("2020-07-15 14:30", "2020-07-15 19:00"),
]
ANALOG = ["TP2", "TP3", "H1", "DV_pressure", "Reservoirs", "Oil_temperature", "Motor_current"]
DIGITAL = ["COMP", "DV_eletric", "Towers", "MPG", "Pressure_switch", "Oil_level", "Caudal_impulses"]
GRID = {"n_estimators": [300], "max_depth": [10, None], "min_samples_leaf": [1, 5], "max_features": ["sqrt", 0.5]}


def build_windows(csv=RAW_CSV) -> pd.DataFrame:
    df = pd.read_csv(csv, index_col=0, parse_dates=["timestamp"]).set_index("timestamp").sort_index()
    loaded = (df["Motor_current"] > 5.5).astype(float)          # 7 A under load, 4 A offloaded, 0 A off
    df["loaded"] = loaded
    df["load_start"] = (df["DV_eletric"].diff() == 1).astype(float)
    dt_min = df.index.to_series().diff().dt.total_seconds().div(60)
    decay = df["Reservoirs"].diff() / dt_min
    df["decay_unloaded"] = decay.where((df["DV_eletric"] == 0) & (dt_min < 1)).clip(upper=0)
    df["gap_panel_res"] = df["TP3"] - df["Reservoirs"]
    df["gap_comp_panel"] = (df["TP2"] - df["TP3"]).where(df["loaded"] == 1)
    df["current_x_pressure"] = df["Motor_current"] * df["TP2"]
    # air-leak physics: the compressor keeps loading although the system is already pressurised,
    # and it rarely reaches the cut-out pressure, so it seldom goes to the offloaded (about 4 A) state
    df["loaded_high_p"] = ((df["loaded"] == 1) & (df["TP3"] > 8.5)).astype(float)
    df["offloaded"] = df["Motor_current"].between(2.0, 5.5).astype(float)
    g = df.resample(WINDOW)
    raw = g[ANALOG].agg(["mean", "std", "min", "max"])
    raw.columns = [f"{a}_{b}" for a, b in raw.columns]
    raw = raw.join(g[DIGITAL].mean().add_suffix("_mean"))
    fe = pd.DataFrame({
        "duty_loaded": g["loaded"].mean(),
        "load_starts": g["load_start"].sum(),
        "decay_rate_unloaded": g["decay_unloaded"].mean(),
        "gap_panel_reservoir": g["gap_panel_res"].mean(),
        "gap_compressor_panel": g["gap_comp_panel"].mean(),
        "current_x_pressure": g["current_x_pressure"].mean(),
        "oil_temp_rise": g["Oil_temperature"].max() - g["Oil_temperature"].min(),
        "loaded_at_high_pressure": g["loaded_high_p"].mean(),
        "offloaded_fraction": g["offloaded"].mean(),
        "panel_pressure_change": g["TP3"].last() - g["TP3"].first(),
    })
    w = raw.join(fe)
    w["n_samples"] = g["TP3"].count()
    w["lps_any"] = g["LPS"].max()                               # kept for evaluation only, never an input
    w = w[w["n_samples"] >= 30].copy()                          # at least half of the 60 samples
    for c in ["duty_loaded", "decay_rate_unloaded", "load_starts", "loaded_at_high_pressure", "offloaded_fraction"]:
        w[f"{c}_1h"] = w[c].rolling("60min", min_periods=1).mean()           # causal (past-only) trends
        w[f"{c}_3h"] = w[c].rolling("180min", min_periods=1).mean()
    w["duty_change_1h"] = w["duty_loaded"] - w["duty_loaded_1h"]
    w = w.fillna({"gap_compressor_panel": 0.0, "decay_rate_unloaded": 0.0})
    w = w.fillna(0.0)
    mid = w.index + pd.Timedelta(WINDOW) / 2
    w["failure"] = 0
    w["block"] = -1
    for k, (a, b) in enumerate(FAILURES):
        w.loc[(mid >= pd.Timestamp(a)) & (mid <= pd.Timestamp(b)), "failure"] = 1
    # chronological blocks: boundaries halfway between consecutive failures
    edges = [w.index.min()] + [pd.Timestamp(FAILURES[i][1]) + (pd.Timestamp(FAILURES[i + 1][0]) - pd.Timestamp(FAILURES[i][1])) / 2
                               for i in range(len(FAILURES) - 1)] + [w.index.max() + pd.Timedelta(WINDOW)]
    for k in range(len(FAILURES)):
        w.loc[(w.index >= edges[k]) & (w.index < edges[k + 1]), "block"] = k
    return w


def columns(w):
    raw = [c for c in w.columns if any(c.startswith(a + "_") for a in ANALOG) and not c.endswith("_1h")] + \
          [f"{d}_mean" for d in DIGITAL]
    base = ["duty_loaded", "load_starts", "decay_rate_unloaded", "gap_panel_reservoir", "gap_compressor_panel",
            "current_x_pressure", "oil_temp_rise", "loaded_at_high_pressure", "offloaded_fraction", "panel_pressure_change"]
    trend = [f"{c}_{h}" for c in ["duty_loaded", "decay_rate_unloaded", "load_starts", "loaded_at_high_pressure",
                                  "offloaded_fraction"] for h in ("1h", "3h")]
    eng = base + trend + ["duty_change_1h"]
    return raw, raw + eng


def episodes(index, flags, step=pd.Timedelta(WINDOW)):
    """Merge consecutive alarm windows into alarm episodes: list of (start, end)."""
    out, start, prev = [], None, None
    for t, f in zip(index, flags):
        if f:
            if start is not None and t - prev > step:
                out.append((start, prev)); start = None
            if start is None:
                start = t
            prev = t
        elif start is not None:
            out.append((start, prev)); start = None
    if start is not None:
        out.append((start, prev))
    return out


def event_report(test, p, thr):
    flags = p >= thr
    (a, b) = FAILURES[int(test["block"].iloc[0])]
    a, b = pd.Timestamp(a), pd.Timestamp(b)
    inside = (test.index >= a - pd.Timedelta(WINDOW)) & (test.index <= b)
    hits = test.index[inside & flags]
    lps = test.index[inside & (test["lps_any"] > 0)]
    eps = episodes(test.index, flags)
    false_eps = [e for e in eps if e[1] < a - pd.Timedelta("2h") or e[0] > b]
    days = (len(test) * pd.Timedelta(WINDOW)) / pd.Timedelta("1D")
    first = hits.min() if len(hits) else None
    return {"failure": f"{a:%Y-%m-%d %H:%M} to {b:%Y-%m-%d %H:%M}", "detected": bool(len(hits)),
            "first_alarm": None if first is None else f"{first:%Y-%m-%d %H:%M}",
            "minutes_after_reported_start": None if first is None else (first - a).total_seconds() / 60,
            "first_lps": None if not len(lps) else f"{lps.min():%Y-%m-%d %H:%M}",
            "minutes_before_lps": None if (first is None or not len(lps)) else (lps.min() - first).total_seconds() / 60,
            "false_alarm_episodes": len(false_eps), "test_days": round(days, 1),
            "false_alarms_per_week": round(len(false_eps) / days * 7, 2)}


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    cache = OUT / "windows.csv.gz"
    if cache.exists():
        w = pd.read_csv(cache, index_col=0, parse_dates=True)
    else:
        w = build_windows(); w.to_csv(cache)
    raw, full = columns(w)
    y = w["failure"].to_numpy()
    print(f"{len(w):,} windows of {WINDOW}, {int(y.sum())} in failure ({y.mean():.2%}); {len(raw)} raw + "
          f"{len(full) - len(raw)} engineered inputs; built in {time.perf_counter() - t0:.0f} s", flush=True)
    models = {
        "standard_rf": (raw, None, RandomForestClassifier(random_state=42, n_jobs=-1)),
        "rf_tuned_raw": (raw, GRID, RandomForestClassifier(random_state=42, n_jobs=-1)),
        "modified_rf": (full, GRID, RandomForestClassifier(random_state=42, n_jobs=-1)),
        "histgb_fe": (full, {"learning_rate": [0.05, 0.1], "max_leaf_nodes": [15, 31], "class_weight": [None, "balanced"]},
                      HistGradientBoostingClassifier(random_state=42)),
    }
    rows, events, preds = [], [], []
    for k in range(len(FAILURES)):
        test = w[w["block"] == k]
        lo, hi = test.index.min() - pd.Timedelta("1D"), test.index.max() + pd.Timedelta("1D")
        train = w[(w["block"] != k) & ((w.index < lo) | (w.index > hi))]
        groups = train["block"].to_numpy()
        for name, (cols, grid, est) in models.items():
            t1 = time.perf_counter()
            Xtr, ytr, Xte, yte = train[cols].to_numpy(), train["failure"].to_numpy(), test[cols].to_numpy(), test["failure"].to_numpy()
            cv = GroupKFold(n_splits=len(np.unique(groups)))
            if grid is None:
                m = est.fit(Xtr, ytr); thr, params = 0.5, {}
            else:
                s = GridSearchCV(est, grid, scoring="average_precision", cv=cv, n_jobs=-1)
                s.fit(Xtr, ytr, groups=groups)
                params = s.best_params_
                oof = cross_val_predict(s.best_estimator_, Xtr, ytr, groups=groups, cv=cv, method="predict_proba")[:, 1]
                thr = best_f1_threshold(ytr, oof)
                m = s.best_estimator_.fit(Xtr, ytr)
            p = m.predict_proba(Xte)[:, 1]
            met = metrics(yte, p, thr)
            ev = event_report(test, p, thr)
            rows.append({"fold": k + 1, "model": name, "threshold": thr, "seconds": round(time.perf_counter() - t1, 1),
                         "params": json.dumps(params, default=str), **met})
            events.append({"fold": k + 1, "model": name, **ev})
            preds.append(pd.DataFrame({"time": test.index, "model": name, "p": p, "threshold": thr,
                                           "failure": yte, "lps": test["lps_any"].to_numpy()}))
            print(f"fold {k + 1} {name:<13} F1 {met['f1']:.3f} P {met['precision']:.3f} R {met['recall']:.3f} "
                  f"PR-AUC {met['pr_auc']:.3f} | first alarm {ev['minutes_after_reported_start']} min after start, "
                  f"{ev['minutes_before_lps']} min before LPS, false alarms/week {ev['false_alarms_per_week']} "
                  f"({time.perf_counter() - t1:.0f} s)", flush=True)
    r = pd.DataFrame(rows); r.to_csv(OUT / "per_fold.csv", index=False)
    pd.DataFrame(events).to_csv(OUT / "events.csv", index=False)
    pd.concat(preds).to_csv(OUT / "test_predictions.csv.gz", index=False)
    pooled = r.groupby("model")[["tp", "fp", "fn", "tn"]].sum()
    pooled["precision"] = pooled.tp / (pooled.tp + pooled.fp).clip(lower=1)
    pooled["recall"] = pooled.tp / (pooled.tp + pooled.fn).clip(lower=1)
    pooled["f1"] = 2 * pooled.precision * pooled.recall / (pooled.precision + pooled.recall).replace(0, np.nan)
    summ = r.groupby("model")[["f1", "precision", "recall", "pr_auc", "roc_auc"]].mean().add_suffix("_fold_mean")
    summ = summ.join(pooled[["precision", "recall", "f1"]].add_prefix("pooled_"))
    ev = pd.DataFrame(events).groupby("model").agg(detected=("detected", "sum"),
                                                     false_alarms_per_week=("false_alarms_per_week", "mean"))
    summ = summ.join(ev).sort_values("pooled_f1", ascending=False)
    summ.to_csv(OUT / "summary.csv")
    info = {"windows": len(w), "window": WINDOW, "failure_windows": int(y.sum()), "positive_rate": float(y.mean()),
            "raw_inputs": len(raw), "engineered_inputs": len(full) - len(raw), "minutes": (time.perf_counter() - t0) / 60}
    (OUT / "run_info.json").write_text(json.dumps(info, indent=2))
    print(summ.round(3).to_string())
    print(json.dumps(info))


if __name__ == "__main__":
    run()
