"""Class-imbalance study (supervisor correction, Dec 2026).   python -m fyp_pdm.imbalance_study

Trains every supervised model three times, once per way of treating the class imbalance:
  S1  Imbalanced      - training data used as collected (about 96.6 % normal, 3.4 % failure)
  S2  Undersampled    - normal records randomly removed until normal : failure = 50 : 50
  S3  SMOTE           - synthetic failure records created until normal : failure = 50 : 50

Rules that keep the comparison fair:
  * Balancing is applied to the TRAINING data only. Validation and test sets keep the real
    3.4 % failure rate, because a deployed model will see real machine data, not balanced data.
  * Inside the grid search, balancing is done inside each CV fold (imblearn Pipeline), so no
    synthetic or removed record leaks between folds.
  * Same 5 stratified splits (60/20/20), same 9 inputs (6 raw + 3 engineered) for every model.
  * Default threshold 0.5 for every model, so the effect of balancing alone is visible.
    The tuned Random Forest is also reported with its validation-tuned threshold.
  * Two accuracies are reported: accuracy on the real (imbalanced) test set, and accuracy on a
    50:50 test subset (all test failures + the same number of randomly drawn normal records).

Outputs: results/imbalance/*.csv, *.json and results/figures/imb_*.png
"""
import json
import sys
import time
import warnings

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.under_sampling import RandomUnderSampler
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score,
                             f1_score, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from .config import RESULTS_DIR, SPLIT_SEEDS, TARGET
from .data import load_dataset, make_split
from .evaluate import best_f1_threshold
from .features import FEATURE_SETS, add_features, assert_no_leakage

FE = FEATURE_SETS["physics"]          # 6 raw inputs + power, temperature difference, tool strain
OUT = RESULTS_DIR / "imbalance"
SCENARIOS = {
    "S1 Imbalanced": None,
    "S2 Undersampled 50:50": lambda s: RandomUnderSampler(sampling_strategy=1.0, random_state=s),
    "S3 SMOTE 50:50": lambda s: SMOTE(sampling_strategy=1.0, k_neighbors=5, random_state=s),
}

# Baseline supervised models, same settings as the Stage 1 algorithm comparison (report parameter table).
# SVM uses Platt scaling (probability=True) so that every model gives a probability for the 0.5 threshold.
def baseline_models(seed):
    sc = lambda m: [("scale", StandardScaler()), ("model", m)]
    return {
        "Random Forest (default)": [("model", RandomForestClassifier(n_estimators=100, random_state=seed, n_jobs=-1))],
        "Decision Tree": [("model", DecisionTreeClassifier(random_state=seed))],
        "KNN": sc(KNeighborsClassifier(n_neighbors=5)),
        "SVM (RBF)": sc(SVC(kernel="rbf", C=1.0, gamma="scale", probability=True, random_state=seed)),
        "Neural Network (MLP)": sc(MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=600,
                                                 random_state=seed)),
        "Logistic Regression": sc(LogisticRegression(max_iter=1000)),
        "Naive Bayes": [("model", GaussianNB())],
        "Gradient Boosting": [("model", HistGradientBoostingClassifier(random_state=seed))],
    }

RF_GRID = {"model__n_estimators": [100, 300], "model__max_depth": [None, 10, 20],
           "model__min_samples_leaf": [1, 3], "model__max_features": ["sqrt", 0.5]}


def build(steps, sampler):
    return ImbPipeline(([("balance", sampler)] if sampler is not None else []) + steps)


def score(y, prob, thr, rng):
    y = np.asarray(y); pred = (prob >= thr).astype(int)
    tp = int(((y == 1) & (pred == 1)).sum()); fp = int(((y == 0) & (pred == 1)).sum())
    fn = int(((y == 1) & (pred == 0)).sum()); tn = int(((y == 0) & (pred == 0)).sum())
    pos = np.where(y == 1)[0]; neg = rng.choice(np.where(y == 0)[0], size=len(pos), replace=False)
    sub = np.concatenate([pos, neg])
    return {"accuracy": accuracy_score(y, pred), "accuracy_5050_test": accuracy_score(y[sub], pred[sub]),
            "balanced_accuracy": balanced_accuracy_score(y, pred),
            "precision": precision_score(y, pred, zero_division=0), "recall": recall_score(y, pred, zero_division=0),
            "f1": f1_score(y, pred, zero_division=0), "pr_auc": average_precision_score(y, prob),
            "roc_auc": roc_auc_score(y, prob), "tp": tp, "fp": fp, "fn": fn, "tn": tn}


def main(seeds=SPLIT_SEEDS):
    warnings.filterwarnings("ignore", category=FutureWarning)
    assert_no_leakage(FE)
    OUT.mkdir(parents=True, exist_ok=True)
    df = add_features(load_dataset()); y = df[TARGET].to_numpy(); X = df[FE]
    rows, dist, curves = [], [], {}
    for seed in seeds:
        tr, va, te = make_split(y, seed)
        for scen, make_sampler in SCENARIOS.items():
            # class counts the model actually learns from
            if make_sampler is None:
                n0, n1 = int((y[tr] == 0).sum()), int((y[tr] == 1).sum())
            else:
                _, yb = make_sampler(seed).fit_resample(X.iloc[tr], y[tr]); n0, n1 = int((yb == 0).sum()), int((yb == 1).sum())
            dist.append({"seed": seed, "scenario": scen, "normal": n0, "failure": n1})

            jobs = {name: build(steps, make_sampler(seed) if make_sampler else None)
                    for name, steps in baseline_models(seed).items()}
            for name, pipe in jobs.items():
                t0 = time.perf_counter(); pipe.fit(X.iloc[tr], y[tr]); fit_s = time.perf_counter() - t0
                p = pipe.predict_proba(X.iloc[te])[:, 1]
                rows.append({"seed": seed, "scenario": scen, "model": name, "threshold": 0.5, "fit_s": fit_s,
                             **score(y[te], p, 0.5, np.random.default_rng(seed))})

            # Tuned Random Forest: grid search (5-fold stratified CV, PR-AUC), balancing inside each fold
            pipe = build([("model", RandomForestClassifier(random_state=42, n_jobs=1))],
                         make_sampler(seed) if make_sampler else None)
            gs = GridSearchCV(pipe, RF_GRID, scoring="average_precision",
                              cv=StratifiedKFold(5, shuffle=True, random_state=seed), n_jobs=-1)
            t0 = time.perf_counter(); gs.fit(X.iloc[tr], y[tr]); fit_s = time.perf_counter() - t0
            best = gs.best_estimator_
            p_te = best.predict_proba(X.iloc[te])[:, 1]; p_va = best.predict_proba(X.iloc[va])[:, 1]
            thr = best_f1_threshold(y[va], p_va)
            params = {k.replace("model__", ""): v for k, v in gs.best_params_.items()}
            for label, t in (("Tuned RF (t = 0.5)", 0.5), ("Tuned RF (tuned threshold)", thr)):
                rows.append({"seed": seed, "scenario": scen, "model": label, "threshold": t, "fit_s": fit_s,
                             "best_params": json.dumps(params), "cv_pr_auc": gs.best_score_,
                             **score(y[te], p_te, t, np.random.default_rng(seed))})
            if seed == seeds[0]:
                curves[scen] = {"y": y[te].tolist(), "p": p_te.tolist(), "thr": thr, "params": params}
            print(f"seed {seed} | {scen:24s} | tuned RF F1 {rows[-2]['f1']:.3f} (t=0.5) "
                  f"{rows[-1]['f1']:.3f} (t={thr:.2f}) | acc {rows[-2]['accuracy']:.4f} | {params}", flush=True)

    res = pd.DataFrame(rows); res.to_csv(OUT / "all_runs.csv", index=False)
    pd.DataFrame(dist).to_csv(OUT / "training_class_counts.csv", index=False)
    (OUT / f"curves_seed{seeds[0]}.json").write_text(json.dumps(curves))
    cols = ["accuracy", "accuracy_5050_test", "balanced_accuracy", "precision", "recall", "f1", "pr_auc", "roc_auc"]
    g = res.groupby(["model", "scenario"], sort=False)
    summ = g[cols].mean().round(4).join(g[["f1"]].std().round(4).rename(columns={"f1": "f1_sd"}))
    summ = summ.join(g[["tp", "fp", "fn", "tn"]].sum())
    summ.to_csv(OUT / "summary_mean_5splits.csv")
    print(summ.to_string())


if __name__ == "__main__":
    seeds = tuple(int(s) for s in sys.argv[1:]) or SPLIT_SEEDS
    main(seeds)
