"""Evidence for the literature review: run the alternative methods on the SAME data and splits.

    python -m fyp_pdm.compare_algorithms

Stage 1 (algorithm selection): supervised and unsupervised methods, default settings, raw inputs.
Stage 2 (modified Random Forest): the standard RF, then one modification at a time, plus hybrids.
Every method: 5 stratified splits (60/20/20); threshold chosen on validation; test used for reporting.
"""
import time

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.cluster import KMeans
from sklearn.ensemble import (HistGradientBoostingClassifier, IsolationForest,
                              RandomForestClassifier)
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from .config import RESULTS_DIR, SPLIT_SEEDS, TARGET
from .data import load_dataset, make_split
from .evaluate import best_f1_threshold, metrics
from .features import FEATURE_SETS, add_features

RAW, FE = FEATURE_SETS["raw"], FEATURE_SETS["physics"]  # FE = raw + 3 engineered features


def scaled(model):
    return make_pipeline(StandardScaler(), model)


SUPERVISED = {
    "Random Forest": lambda: RandomForestClassifier(random_state=42, n_jobs=-1),
    "Gradient boosting": lambda: HistGradientBoostingClassifier(random_state=42),
    "Decision tree": lambda: DecisionTreeClassifier(random_state=42),
    "KNN (k=5)": lambda: scaled(KNeighborsClassifier(n_neighbors=5)),
    "SVM (RBF kernel)": lambda: scaled(SVC(kernel="rbf", random_state=42)),
    "Neural network (MLP 64-32)": lambda: scaled(MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=600, random_state=42)),
    "Logistic regression": lambda: scaled(LogisticRegression(max_iter=1000)),
    "Naive Bayes": lambda: GaussianNB(),
}
FAMILY = {"Random Forest": "Supervised: ensemble of trees", "Gradient boosting": "Supervised: ensemble of trees",
          "Decision tree": "Supervised: single tree", "KNN (k=5)": "Supervised: distance-based",
          "SVM (RBF kernel)": "Supervised: kernel", "Neural network (MLP 64-32)": "Supervised: neural network",
          "Logistic regression": "Supervised: linear", "Naive Bayes": "Supervised: probabilistic",
          "k-means (distance to centroid)": "Unsupervised: clustering",
          "Isolation Forest": "Unsupervised: anomaly detection"}


def score_of(model, X):
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    return model.decision_function(X)  # SVM: margin, not a probability


def evaluate(name, y, s_va, s_te, fit_s, pred_ms, seed, stage, extra=None):
    thr = best_f1_threshold(y["va"], s_va)
    m = metrics(y["te"], s_te, thr)
    return {"stage": stage, "method": name, "seed": seed, "fit_seconds": fit_s,
            "predict_ms_per_record": pred_ms, "threshold": thr, **m, **(extra or {})}


def timed_fit(model, X, y):
    t0 = time.perf_counter(); model.fit(X, y); return time.perf_counter() - t0


def timed_score(model, X):
    t0 = time.perf_counter(); s = score_of(model, X)
    return s, (time.perf_counter() - t0) * 1000 / len(X)


def stage1(df, y_all):
    rows = []
    for seed in SPLIT_SEEDS:
        tr, va, te = make_split(y_all, seed)
        y = {"tr": y_all[tr], "va": y_all[va], "te": y_all[te]}
        Xtr, Xva, Xte = df.loc[tr, RAW], df.loc[va, RAW], df.loc[te, RAW]
        for name, make in SUPERVISED.items():
            mdl = make(); fit_s = timed_fit(mdl, Xtr, y["tr"])
            s_va, _ = timed_score(mdl, Xva); s_te, ms = timed_score(mdl, Xte)
            rows.append(evaluate(name, y, s_va, s_te, fit_s, ms, seed, "1 algorithm"))
        # Unsupervised: labels are NOT used for training, only to choose the alert threshold on validation
        sc = StandardScaler().fit(Xtr)
        km = KMeans(n_clusters=5, n_init=10, random_state=42)
        fit_s = timed_fit(km, sc.transform(Xtr), None)
        dist = lambda X: km.transform(sc.transform(X)).min(axis=1)
        t0 = time.perf_counter(); s_te = dist(Xte); ms = (time.perf_counter() - t0) * 1000 / len(Xte)
        rows.append(evaluate("k-means (distance to centroid)", y, dist(Xva), s_te, fit_s, ms, seed, "1 algorithm"))
        iso = IsolationForest(n_estimators=200, random_state=42, n_jobs=-1)
        fit_s = timed_fit(iso, Xtr, None)
        t0 = time.perf_counter(); s_te = -iso.score_samples(Xte); ms = (time.perf_counter() - t0) * 1000 / len(Xte)
        rows.append(evaluate("Isolation Forest", y, -iso.score_samples(Xva), s_te, fit_s, ms, seed, "1 algorithm"))
        print(f"  stage 1, seed {seed} done")
    return rows


GRID = {"n_estimators": [100, 300], "max_depth": [None, 10, 20],
        "min_samples_leaf": [1, 3], "max_features": ["sqrt", 0.5]}


def stage2(df, y_all):
    rows, chosen = [], []
    for seed in SPLIT_SEEDS:
        tr, va, te = make_split(y_all, seed)
        y = {"tr": y_all[tr], "va": y_all[va], "te": y_all[te]}

        def run(name, model, cols, threshold="tuned", extra=None, Xtr=None, ytr=None, Xva=None, Xte=None):
            Xtr = df.loc[tr, cols] if Xtr is None else Xtr
            Xva = df.loc[va, cols] if Xva is None else Xva
            Xte = df.loc[te, cols] if Xte is None else Xte
            fit_s = timed_fit(model, Xtr, y["tr"] if ytr is None else ytr)
            s_va, _ = timed_score(model, Xva); s_te, ms = timed_score(model, Xte)
            r = evaluate(name, y, s_va, s_te, fit_s, ms, seed, "2 modified RF", extra)
            if threshold == "default":
                r.update(threshold=0.5, **metrics(y["te"], s_te, 0.5))
            rows.append(r)
            return model

        rf = lambda **kw: RandomForestClassifier(random_state=42, n_jobs=-1, **kw)
        run("M0 Standard RF (defaults, raw inputs, threshold 0.5)", rf(), RAW, "default")
        run("M1 + feature engineering", rf(), FE, "default")
        search = GridSearchCV(rf(), GRID, scoring="average_precision",
                              cv=StratifiedKFold(5, shuffle=True, random_state=seed), n_jobs=-1)
        t0 = time.perf_counter(); search.fit(df.loc[tr, FE], y["tr"]); search_s = time.perf_counter() - t0
        best = search.best_params_; chosen.append({"seed": seed, **best, "cv_average_precision": search.best_score_,
                                                   "search_seconds": search_s})
        run("M2 + hyper-parameter tuning (grid search, 5-fold CV)", rf(**best), FE, "default",
            {"search_seconds": search_s})
        run("M3 + decision threshold tuned on validation = MODIFIED RF", rf(**best), FE, "tuned",
            {"search_seconds": search_s})
        # Alternatives considered for the modification / hybrid
        run("Alt: RF + class weights (balanced)", rf(class_weight="balanced", **best), FE, "tuned")
        Xs, ys = SMOTE(random_state=seed).fit_resample(df.loc[tr, FE], y["tr"])
        run("Alt: hybrid SMOTE + RF", rf(**best), FE, "tuned", Xtr=Xs, ytr=ys)
        sc = StandardScaler().fit(df.loc[tr, RAW]); km = KMeans(n_clusters=5, n_init=10, random_state=42).fit(sc.transform(df.loc[tr, RAW]))
        add = lambda idx: np.hstack([df.loc[idx, FE].to_numpy(), km.transform(sc.transform(df.loc[idx, RAW]))])
        run("Alt: hybrid k-means + RF (cluster distances as extra inputs)", rf(**best), FE, "tuned",
            Xtr=add(tr), Xva=add(va), Xte=add(te))
        print(f"  stage 2, seed {seed} done (grid search {search_s:.0f} s, best {best})")
    return rows, chosen


def summarise(rows):
    d = pd.DataFrame(rows)
    g = d.groupby(["stage", "method"], sort=False)
    out = g[["precision", "recall", "f1", "pr_auc", "fit_seconds", "predict_ms_per_record"]].agg(["mean", "std"])
    out.columns = [f"{a}_{b}" for a, b in out.columns]
    return d, out.reset_index()


def main():
    df = add_features(load_dataset())
    y = df[TARGET].to_numpy()
    out = RESULTS_DIR / "tables"; out.mkdir(parents=True, exist_ok=True)
    rows1 = stage1(df, y)
    rows2, chosen = stage2(df, y)
    d, s = summarise(rows1 + rows2)
    s["family"] = s["method"].map(FAMILY).fillna("")
    d.to_csv(out / "algorithm_comparison_all_runs.csv", index=False)
    s.to_csv(out / "algorithm_comparison_summary.csv", index=False)
    pd.DataFrame(chosen).to_csv(out / "modified_rf_grid_search.csv", index=False)
    pd.set_option("display.width", 250)
    print(s[["stage", "method", "precision_mean", "recall_mean", "f1_mean", "f1_std", "pr_auc_mean",
             "fit_seconds_mean", "predict_ms_per_record_mean"]].round(3).to_string(index=False))
    print(pd.DataFrame(chosen).to_string(index=False))


if __name__ == "__main__":
    main()
