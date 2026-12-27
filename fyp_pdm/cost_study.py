"""FYP2: choose the alarm threshold from the plant's costs instead of from F1.

One missed failure costs R times one false alarm. For each R the threshold that gives the lowest cost
(R x missed failures + false alarms) on the VALIDATION set is used on the test set, over the same 20 splits
and with the settings of the deployed model. The F1 threshold is the reference.

    python -m fyp_pdm.cost_study            # about 1 minute on 4 cores
"""
import sys

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import wilcoxon

from .config import RESULTS_DIR, TARGET
from .data import load_dataset, make_split
from .data_study import FE, SEEDS, fit
from .evaluate import best_f1_threshold, confusion
from .features import add_features

OUT = RESULTS_DIR / "cost"
RATIOS = [1, 2, 5, 10, 20, 50, 100]


def best_cost_threshold(y, p, ratio) -> float:
    """Lowest-cost threshold. Ties are broken towards the middle of the equal-cost interval."""
    y, p = np.asarray(y), np.asarray(p)
    cuts = np.unique(np.concatenate([[0.0], p, [1.0 + 1e-9]]))
    mids = (cuts[:-1] + cuts[1:]) / 2
    cost = np.array([ratio * ((p < t) & (y == 1)).sum() + ((p >= t) & (y == 0)).sum() for t in mids])
    best = np.flatnonzero(cost == cost.min())
    run = best[: 1 + int(np.argmax(np.diff(best) != 1))] if (np.diff(best) != 1).any() else best
    return float((cuts[run[0]] + cuts[run[-1] + 1]) / 2)


def one_seed(df, y, seed):
    tr, va, te = make_split(y, seed); m = fit(df, y, tr)
    p_va, p_te = (m.predict_proba(df.loc[i, FE])[:, 1] for i in (va, te))
    t_f1, rows = best_f1_threshold(y[va], p_va), []
    for r in RATIOS:
        for rule, t in (("F1 threshold", t_f1), ("cost threshold", best_cost_threshold(y[va], p_va, r))):
            _, fp, fn, tp = confusion(y[te], (p_te >= t).astype(int))
            rows.append({"seed": seed, "ratio": r, "rule": rule, "threshold": t, "fp": fp, "fn": fn, "tp": tp,
                         "cost": r * fn + fp})
    return rows


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    df = add_features(load_dataset()); y = df[TARGET].to_numpy()
    if "--summary" not in sys.argv:
        rows = sum(Parallel(n_jobs=-1)(delayed(one_seed)(df, y, s) for s in SEEDS), [])
        pd.DataFrame(rows).to_csv(OUT / "cost_runs.csv", index=False)
    runs, out = pd.read_csv(OUT / "cost_runs.csv"), []
    for r, g in runs.groupby("ratio"):
        a = g[g.rule == "cost threshold"].sort_values("seed"); b = g[g.rule == "F1 threshold"].sort_values("seed")
        d = b.cost.to_numpy() - a.cost.to_numpy()
        out.append({"ratio": r, "t_cost_median": a.threshold.median(), "t_cost_min": a.threshold.min(), "t_cost_max": a.threshold.max(),
                    "missed_f1": b.fn.mean(), "missed_cost": a.fn.mean(), "false_alarms_f1": b.fp.mean(), "false_alarms_cost": a.fp.mean(),
                    "cost_f1": b.cost.mean(), "cost_cost": a.cost.mean(), "saving_percent": 100 * d.mean() / b.cost.mean(),
                    "splits_better": int((d > 0).sum()), "splits_worse": int((d < 0).sum()),
                    "wilcoxon_p": wilcoxon(d).pvalue if d.any() else 1.0})
    t = pd.DataFrame(out); t.to_csv(OUT / "cost_summary.csv", index=False); print(t.round(3).to_string())


if __name__ == "__main__":
    main()
