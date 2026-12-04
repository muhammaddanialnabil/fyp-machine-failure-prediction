"""FYP2 robustness study: 20 random splits, five models, paired significance tests.

Each split is written to results/robustness/per_split.csv as soon as it finishes, so the run can be
stopped and restarted at any time (finished splits are skipped).  Run:  python -m fyp_pdm.robustness
Summarise only:                                                      python -m fyp_pdm.robustness --summary
"""
import json, sys, time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, wilcoxon
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold

from .config import RESULTS_DIR, TARGET
from .data import load_dataset, make_split
from .evaluate import best_f1_threshold, metrics
from .features import FEATURE_SETS, add_features, assert_no_leakage
from .train_modified_rf import GRID as RF_GRID

SEEDS = (42, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19)
RAW, FE = FEATURE_SETS["raw"], FEATURE_SETS["physics"]
OUT = RESULTS_DIR / "robustness"
CSV = OUT / "per_split.csv"


def tuned(estimator, grid, Xtr, ytr, Xva, yva, seed):
    s = GridSearchCV(estimator, grid, scoring="average_precision",
                     cv=StratifiedKFold(5, shuffle=True, random_state=seed), n_jobs=-1)
    t0 = time.perf_counter(); s.fit(Xtr, ytr); sec = time.perf_counter() - t0
    m = s.best_estimator_
    thr = best_f1_threshold(yva, m.predict_proba(Xva)[:, 1])
    return m, thr, s.best_params_, sec


def models(seed, ratio):
    from xgboost import XGBClassifier
    return {
        # name: (inputs, estimator, grid or None)
        "standard_rf": (RAW, RandomForestClassifier(random_state=42, n_jobs=-1), None),
        "rf_tuned_raw": (RAW, RandomForestClassifier(random_state=42, n_jobs=-1), RF_GRID),
        "modified_rf": (FE, RandomForestClassifier(random_state=42, n_jobs=-1), RF_GRID),
        "xgboost_fe": (FE, XGBClassifier(random_state=42, n_jobs=1, tree_method="hist", eval_metric="logloss"),
                       {"n_estimators": [200, 500], "max_depth": [3, 6], "learning_rate": [0.05, 0.1],
                        "scale_pos_weight": [1.0, ratio]}),
        "histgb_fe": (FE, HistGradientBoostingClassifier(random_state=42),
                      {"learning_rate": [0.05, 0.1], "max_leaf_nodes": [15, 31], "class_weight": [None, "balanced"]}),
    }


def run(budget=None):
    start = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    assert_no_leakage(FE)
    df = add_features(load_dataset()); y = df[TARGET].to_numpy()
    done = set()
    if CSV.exists():
        old = pd.read_csv(CSV); done = set(zip(old.seed, old.model))
    for seed in SEEDS:
        tr, va, te = make_split(y, seed)
        ratio = float((y[tr] == 0).sum() / max((y[tr] == 1).sum(), 1))
        for name, (cols, est, grid) in models(seed, ratio).items():
            if (seed, name) in done:
                continue
            if budget and time.perf_counter() - start > budget:
                print("time budget reached; run again to continue", flush=True); return
            Xtr, Xva, Xte = (df.loc[i, cols].to_numpy() for i in (tr, va, te))
            t0 = time.perf_counter()
            if grid is None:
                m = est.fit(Xtr, y[tr]); thr, params, sec = 0.5, {}, time.perf_counter() - t0
            else:
                m, thr, params, sec = tuned(est, grid, Xtr, y[tr], Xva, y[va], seed)
            row = {"seed": seed, "model": name, "threshold": thr, "seconds": round(sec, 2),
                   "params": json.dumps(params, default=str),
                   **metrics(y[te], m.predict_proba(Xte)[:, 1], thr)}
            pd.DataFrame([row]).to_csv(CSV, mode="a", header=not CSV.exists(), index=False)
            print(f"seed {seed:>2} {name:<13} F1 {row['f1']:.3f}  PR-AUC {row['pr_auc']:.3f}  {sec:5.1f}s", flush=True)
    summary()


def summary():
    d = pd.read_csv(CSV)
    seeds_all = d.groupby("seed").model.nunique()
    full = seeds_all[seeds_all == d.model.nunique()].index
    d = d[d.seed.isin(full)]
    cols = ["f1", "precision", "recall", "pr_auc", "roc_auc", "accuracy"]
    agg = d.groupby("model")[cols].agg(["mean", "std"]).round(4)
    agg.columns = [f"{a}_{b}" for a, b in agg.columns]
    agg = agg.sort_values("f1_mean", ascending=False)
    agg.to_csv(OUT / "summary.csv")
    piv = d.pivot(index="seed", columns="model", values="f1")
    tests = {"n_splits": int(len(piv))}
    if len(piv) >= 5:
        tests["friedman_p"] = float(friedmanchisquare(*[piv[c] for c in piv.columns]).pvalue)
        for c in piv.columns:
            if c != "modified_rf":
                diff = piv["modified_rf"] - piv[c]
                tests[f"modified_rf_vs_{c}"] = {
                    "mean_f1_gain": round(float(diff.mean()), 4),
                    "wins": int((diff > 0).sum()), "ties": int((diff == 0).sum()), "losses": int((diff < 0).sum()),
                    "wilcoxon_p": float(wilcoxon(diff).pvalue) if (diff != 0).any() else 1.0}
    (OUT / "tests.json").write_text(json.dumps(tests, indent=2))
    print(agg[["f1_mean", "f1_std", "precision_mean", "recall_mean", "pr_auc_mean"]].to_string())
    print(json.dumps(tests, indent=1))


if __name__ == "__main__":
    if "--summary" in sys.argv:
        summary()
    else:
        b = [a for a in sys.argv if a.startswith("--budget=")]
        run(float(b[0].split("=")[1]) if b else None)
