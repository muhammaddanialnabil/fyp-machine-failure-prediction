"""FYP2: is AI4I 2020 good enough to train on, and does the final model need retraining?

Answers four questions on the same 20 stratified splits as the robustness study. Every variant uses the
settings of the deployed Random Forest (300 trees, depth 10, half of the 9 inputs per split), changes the
TRAINING data only, and is scored on the same untouched 2,000-record test set.

  A  current     6,000 training records, threshold on the 2,000 validation records (the deployed recipe)
  B  size n      n records from train + validation, threshold from 5-fold out-of-fold predictions.
                 n = 8,000 is the "retrain on everything except the test set" option
  C  clean       A, after removing training rows whose label contradicts the failure-mode flags
  R  rules       the documented failure rules used directly as a classifier (the ceiling of this dataset)

    python -m fyp_pdm.data_study            # about 10 minutes on 4 cores
    python -m fyp_pdm.data_study --summary  # rebuild the tables and figures from the saved runs
"""
import json
import sys
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import ttest_rel, wilcoxon
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split

from .config import (LOW_DELTA_T_K, LOW_SPEED_RPM, MODE_FLAGS, POWER_MAX_W, POWER_MIN_W, RESULTS_DIR,
                     SENSOR_COLUMNS, STRAIN_LIMIT_MINNM, TARGET, TOOL_WEAR_WINDOW_START_MIN)
from .data import load_dataset, make_split
from .evaluate import best_f1_threshold, metrics
from .features import DELTA_T, FEATURE_SETS, POWER, STRAIN, add_features

OUT = RESULTS_DIR / "data_study"
FE = FEATURE_SETS["physics"]
SEEDS = [42, *range(1, 20)]
SIZES = [1000, 2000, 3000, 4000, 5000, 6000, 7000, 8000]
PARAMS = dict(n_estimators=300, max_depth=10, max_features=0.5, min_samples_leaf=1, random_state=42, n_jobs=1)


def documented_rules(df):
    """The HDF, PWF and OSF definitions of the dataset documentation, one boolean column each."""
    return pd.DataFrame({
        "HDF": (df[DELTA_T] < LOW_DELTA_T_K) & (df["Rotational speed [rpm]"] < LOW_SPEED_RPM),
        "PWF": (df[POWER] < POWER_MIN_W) | (df[POWER] > POWER_MAX_W),
        "OSF": df[STRAIN] > df["Type"].map(STRAIN_LIMIT_MINNM)})


def label_problems(df):
    """Rows where the failure label and the five mode flags contradict each other."""
    any_mode = df[MODE_FLAGS].sum(axis=1) > 0
    return (df[TARGET].eq(1) & ~any_mode) | (df[TARGET].eq(0) & any_mode)


def audit(df):
    rules, y = documented_rules(df), df[TARGET].eq(1)
    hit, wear = rules.any(axis=1), df["Tool wear [min]"] >= TOOL_WEAR_WINDOW_START_MIN
    tp, fp, fn = int((hit & y).sum()), int((hit & ~y).sum()), int((~hit & y).sum())
    return {
        "rows": len(df), "failures": int(y.sum()), "missing_values": int(df[SENSOR_COLUMNS].isna().sum().sum()),
        "duplicate_input_rows": int(df.duplicated(subset=["Type", *SENSOR_COLUMNS]).sum()),
        "rule_vs_flag_mismatches": {m: int((rules[m] != df[m].eq(1)).sum()) for m in rules},
        "failures_explained_by_rules": tp, "failures_not_explained_by_rules": fn, "rule_false_alarms": fp,
        "rule_precision": tp / (tp + fp), "rule_recall": tp / (tp + fn), "rule_f1": 2 * tp / (2 * tp + fp + fn),
        "contradicting_labels": int(label_problems(df).sum()),
        "failures_without_mode": int((y & (df[MODE_FLAGS].sum(axis=1) == 0)).sum()),
        "rnf_without_failure_label": int((~y & df["RNF"].eq(1)).sum()),
        "wear_window_rows": int(wear.sum()), "wear_window_failures": int((wear & y).sum()),
        "twf_total": int(df["TWF"].sum()), "twf_in_wear_window": int((wear & df["TWF"].eq(1)).sum())}


def fit(df, y, idx):
    return RandomForestClassifier(**PARAMS).fit(df.loc[idx, FE], y[idx])


def oof_threshold(df, y, idx, seed):
    p = cross_val_predict(RandomForestClassifier(**PARAMS), df.loc[idx, FE], y[idx], method="predict_proba",
                          cv=StratifiedKFold(5, shuffle=True, random_state=seed))[:, 1]
    return best_f1_threshold(y[idx], p)


def one_run(df, y, seed, kind, n):
    tr, va, te = make_split(y, seed)
    if kind == "size":
        pool = np.concatenate([tr, va])
        idx = pool if n == len(pool) else train_test_split(pool, train_size=n, stratify=y[pool], random_state=seed)[0]
        model, thr = fit(df, y, idx), oof_threshold(df, y, idx, seed)
    else:
        idx = tr if kind == "current" else tr[~label_problems(df).to_numpy()[tr]]
        model = fit(df, y, idx)
        thr = best_f1_threshold(y[va], model.predict_proba(df.loc[va, FE])[:, 1])
    m = metrics(y[te], model.predict_proba(df.loc[te, FE])[:, 1], thr)
    return {"seed": seed, "variant": kind, "n_train": len(idx), "train_failures": int(y[idx].sum()), "threshold": thr, **m}


def rule_runs(df, y):
    hit = documented_rules(df).any(axis=1).to_numpy().astype(float); rows = []
    for seed in SEEDS:
        te = make_split(y, seed)[2]; m = metrics(y[te], hit[te], 0.5)
        rows.append({"seed": seed, "variant": "rules", "n_train": 0, "train_failures": 0, "threshold": 0.5, **m})
    return rows


def paired(a, b, label):
    a, b = a.sort_values("seed"), b.sort_values("seed"); row = {"comparison": label}
    for k in ("f1", "pr_auc", "recall", "precision"):
        d = a[k].to_numpy() - b[k].to_numpy()
        row |= {f"{k}_diff": d.mean(), f"{k}_wins": int((d > 0).sum()), f"{k}_losses": int((d < 0).sum()),
                f"{k}_t_p": ttest_rel(a[k], b[k]).pvalue if d.any() else 1.0,
                f"{k}_wilcoxon_p": wilcoxon(a[k], b[k]).pvalue if d.any() else 1.0}
    return row


def summarise(runs):
    agg = runs.groupby("key", sort=False).agg(
        n_splits=("f1", "size"), n_train=("n_train", "mean"), train_failures=("train_failures", "mean"),
        f1_mean=("f1", "mean"), f1_std=("f1", "std"), precision_mean=("precision", "mean"), recall_mean=("recall", "mean"),
        pr_auc_mean=("pr_auc", "mean"), pr_auc_std=("pr_auc", "std"), threshold_mean=("threshold", "mean"),
        threshold_std=("threshold", "std"), tp=("tp", "sum"), fp=("fp", "sum"), fn=("fn", "sum")).reset_index()
    agg.to_csv(OUT / "summary.csv", index=False)
    g = {k: v for k, v in runs.groupby("key")}
    tests = [paired(g["size_8000"], g["current"], "retrain on 8,000 vs current model"),
             paired(g["clean"], g["current"], "contradicting labels removed vs current model"),
             paired(g["size_8000"], g["size_6000"], "8,000 vs 6,000 records, same threshold rule"),
             paired(g["size_6000"], g["size_3000"], "6,000 vs 3,000 records, same threshold rule"),
             paired(g["rules"], g["current"], "documented rules vs current model")]
    pd.DataFrame(tests).to_csv(OUT / "tests.csv", index=False)
    print(agg.round(4).to_string()); print(pd.DataFrame(tests).round(4).T.to_string())


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    df = add_features(load_dataset()); y = df[TARGET].to_numpy()
    (OUT / "audit.json").write_text(json.dumps(audit(df), indent=2), encoding="utf-8")
    if "--summary" in sys.argv:
        return summarise(pd.read_csv(OUT / "runs.csv"))
    t0 = time.perf_counter()
    jobs = [(s, "size", n) for s in SEEDS for n in SIZES] + [(s, k, 0) for s in SEEDS for k in ("current", "clean")]
    rows = Parallel(n_jobs=-1, verbose=1)(delayed(one_run)(df, y, *j) for j in jobs) + rule_runs(df, y)
    runs = pd.DataFrame(rows)
    runs.insert(1, "key", [f"size_{r.n_train}" if r.variant == "size" else r.variant for r in runs.itertuples()])
    runs.to_csv(OUT / "runs.csv", index=False); summarise(runs)
    print(f"done in {(time.perf_counter() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
