"""Replay the test records as a simulated live data stream through the alert engine.

Usage:  python -m fyp_pdm.replay            (all 2,000 test records, no waiting)
        python -m fyp_pdm.replay --delay 0.2 --limit 50   (slow demo of the first 50 records)
        python -m fyp_pdm.replay --average                (three-model average instead of the tuned forest alone)

Writes alert_log.csv, maintenance_log.csv and replay_summary.json to results/replay/ (the forest) or
results/ensemble/replay/ (the average).
"""
import argparse
import json
import os
import time
from datetime import datetime, timedelta

os.environ.setdefault("OMP_NUM_THREADS", "1")      # one record at a time: extra threads only slow the boosting model down

import numpy as np
import pandas as pd

from .config import DATA_PATH, MODE_FLAGS, RESULTS_DIR, SENSOR_COLUMNS, TARGET
from .data import load_dataset
from .features import add_features
from .monitor import AlertEngine

SIM_START = datetime(2026, 1, 1, 0, 0, 0)   # simulated clock: one record per simulated minute
SIM_STEP = timedelta(minutes=1)


def run_replay(model_path=RESULTS_DIR / "model" / "final_model.joblib", data_path=DATA_PATH,
               out_dir=RESULTS_DIR / "replay", delay=0.0, limit=None, verbose=True):
    import joblib
    bundle = joblib.load(model_path)
    engine = AlertEngine(bundle)
    df = load_dataset(data_path)
    stream = df[df["UDI"].isin(bundle["test_udi"])].sort_values("UDI").reset_index(drop=True)
    if limit:
        stream = stream.head(limit)

    log, work_orders, latencies = [], [], []
    for seq, row in enumerate(stream.to_dict("records"), start=1):
        # The engine only ever sees the sensor values and the product type: never the label.
        record = {c: row[c] for c in ["Type", *SENSOR_COLUMNS]}
        t0 = time.perf_counter()
        result = engine.process(record)
        latency_ms = (time.perf_counter() - t0) * 1000
        sim_time = SIM_START + SIM_STEP * (seq - 1)
        entry = {"seq": seq, "sim_time": sim_time.isoformat(sep=" "), "UDI": int(row["UDI"]),
                 **result, "latency_ms": round(latency_ms, 3),
                 "true_failure": int(row[TARGET])}  # label kept ONLY to evaluate the log afterwards
        log.append(entry)
        if result["work_order_id"]:
            work_orders.append({"work_order_id": result["work_order_id"], "created": entry["sim_time"],
                                "UDI": entry["UDI"], "failure_probability": round(result["probability"], 4),
                                "suspected_causes": result["limits"] or "none flagged",
                                "action": "machine stopped (simulated); inspect and repair",
                                "status": "OPEN"})
        latencies.append(latency_ms)
        if delay:
            time.sleep(delay)
        if verbose and result["level"] != "NORMAL":
            print(f"[{entry['sim_time']}] UDI {entry['UDI']:>5}  p={result['probability']:.3f}  "
                  f"{result['level']:<8} {result['action']}  {result['limits']}")

    log_df = pd.DataFrame(log)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_df.to_csv(out_dir / "alert_log.csv", index=False)
    pd.DataFrame(work_orders).to_csv(out_dir / "maintenance_log.csv", index=False)

    # --- Check 1: does the streaming result equal the offline (batch) result? ---
    feats = add_features(stream)[bundle["features"]]
    batch_prob = bundle["model"].predict_proba(feats)[:, 1]
    stream_prob = log_df["probability"].to_numpy()
    batch_level = [engine.level_for(p) for p in batch_prob]
    same_level = float(np.mean(np.array(batch_level) == log_df["level"].to_numpy()))
    # --- Check 2: how good are the alerts? ---
    y = log_df["true_failure"].to_numpy()
    crit = (log_df["level"] == "CRITICAL").to_numpy()
    warn_or_crit = log_df["level"].isin(["WARNING", "CRITICAL"]).to_numpy()
    def rate(a, b): return float(a / b) if b else float("nan")
    summary = {
        "records": int(len(log_df)),
        "level_counts": log_df["level"].value_counts().to_dict(),
        "level_by_true_label": pd.crosstab(log_df["level"], log_df["true_failure"]).to_dict(),
        "work_orders": int(len(work_orders)),
        "critical_precision": rate((crit & (y == 1)).sum(), crit.sum()),
        "critical_recall": rate((crit & (y == 1)).sum(), (y == 1).sum()),
        "warning_or_critical_recall": rate((warn_or_crit & (y == 1)).sum(), (y == 1).sum()),
        "warning_or_critical_flag_rate": rate(warn_or_crit.sum(), len(y)),
        "max_abs_prob_difference_vs_batch": float(np.max(np.abs(stream_prob - batch_prob))),
        "level_agreement_with_batch": same_level,
        "latency_ms": {"median": float(np.median(latencies)), "mean": float(np.mean(latencies)),
                       "p95": float(np.percentile(latencies, 95)),
                       "p99": float(np.percentile(latencies, 99)), "max": float(np.max(latencies))},
        "threshold_critical": engine.threshold,
        "threshold_warning": engine.threshold * engine.warn_fraction,
        "model": engine.config_name,
    }
    (out_dir / "replay_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if verbose:
        print(json.dumps({k: summary[k] for k in ("records", "level_counts", "work_orders", "critical_precision",
                                                   "critical_recall", "warning_or_critical_recall",
                                                   "max_abs_prob_difference_vs_batch", "level_agreement_with_batch",
                                                   "latency_ms")}, indent=2))
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--delay", type=float, default=0.0, help="seconds to wait between records")
    ap.add_argument("--limit", type=int, default=None, help="only replay the first N records")
    ap.add_argument("--average", action="store_true", help="replay through the deployed three-model average")
    a = ap.parse_args()
    where = {"model_path": RESULTS_DIR / "model" / "ensemble_model.joblib",
             "out_dir": RESULTS_DIR / "ensemble" / "replay"} if a.average else {}
    run_replay(delay=a.delay, limit=a.limit, **where)
