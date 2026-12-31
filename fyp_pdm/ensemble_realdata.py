"""FYP2: the averaged model on the real compressor data (MetroPT-3), same folds and rules as realdata_metropt.py.

For each left-out failure the forest is tuned as before, and Extra Trees and gradient boosting keep the fixed settings
of the AI4I model. The alarm level comes from grouped out-of-fold predictions of the average.

    python -m fyp_pdm.ensemble_realdata          (needs the CSV described in realdata_metropt.py)
"""
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, GroupKFold

from .ensemble import build
from .evaluate import best_f1_threshold, metrics
from .realdata_metropt import FAILURES, GRID, build_windows, columns, event_report
from .config import RESULTS_DIR

OUT, CACHE = RESULTS_DIR / "ensemble", RESULTS_DIR / "realdata" / "windows.csv.gz"


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    if CACHE.exists():
        w = pd.read_csv(CACHE, index_col=0, parse_dates=True)
    else:
        w = build_windows(); w.to_csv(CACHE)
    raw, _ = columns(w)
    rows, preds = [], []
    for k in range(len(FAILURES)):
        t0, test = time.perf_counter(), w[w["block"] == k]
        lo, hi = test.index.min() - pd.Timedelta("1D"), test.index.max() + pd.Timedelta("1D")
        train = w[(w["block"] != k) & ((w.index < lo) | (w.index > hi))]
        X, y, g = train[raw], train["failure"].to_numpy(), train["block"].to_numpy()
        cv = list(GroupKFold(n_splits=len(np.unique(g))).split(X, y, g))
        best = GridSearchCV(RandomForestClassifier(random_state=42, n_jobs=1), GRID, scoring="average_precision",
                            cv=cv, n_jobs=-1).fit(X.to_numpy(), y).best_params_
        oof = np.zeros((len(y), 3))
        for a, b in cv:
            oof[b] = build(best).fit(X.iloc[a], y[a]).member_probabilities(X.iloc[b])
        members = build(best).fit(X, y).member_probabilities(test[raw])
        for name, o, p in (("rf_tuned_raw", oof[:, 0], members[:, 0]), ("average_raw", oof.mean(axis=1), members.mean(axis=1))):
            thr = best_f1_threshold(y, o)
            rows.append({"fold": k + 1, "model": name, "threshold": thr, **metrics(test["failure"], p, thr), **event_report(test, p, thr)})
            preds.append(pd.DataFrame({"time": test.index, "model": name, "p": p, "threshold": thr, "failure": test["failure"].to_numpy()}))
            r = rows[-1]
            print(f"failure {k + 1} {name:<13} detected {r['detected']} first alarm {r['minutes_after_reported_start']} min, "
                  f"false alarms {r['false_alarm_episodes']} F1 {r['f1']:.3f} level {thr:.3f} ({time.perf_counter() - t0:.0f} s)", flush=True)
    r = pd.DataFrame(rows); r.to_csv(OUT / "metropt_per_failure.csv", index=False)
    pd.concat(preds).to_csv(OUT / "metropt_predictions.csv.gz", index=False)
    s = r.groupby("model").agg(detected=("detected", "sum"), false_alarms=("false_alarm_episodes", "sum"),
                               false_alarms_per_week=("false_alarms_per_week", "mean"), pr_auc=("pr_auc", "mean"),
                               tp=("tp", "sum"), fp=("fp", "sum"), fn=("fn", "sum"))
    s["precision"], s["recall"] = s.tp / (s.tp + s.fp), s.tp / (s.tp + s.fn)
    s["window_f1"] = 2 * s.tp / (2 * s.tp + s.fp + s.fn)
    s.to_csv(OUT / "metropt_summary.csv"); print(s.round(3).to_string())


if __name__ == "__main__":
    run()
