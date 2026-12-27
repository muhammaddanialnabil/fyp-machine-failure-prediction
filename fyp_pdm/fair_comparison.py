"""Fair (unbiased) comparison of the ten methods.   python -m fyp_pdm.fair_comparison

Why this exists: in the earlier comparison only the Random Forest was tuned and given the engineered
inputs, while the other nine methods ran with default settings. That favours the Random Forest.
Here every method gets exactly the same treatment:

  * same data, same 5 stratified splits (60 / 20 / 20), same seeds
  * same inputs: run once with the 6 raw inputs and once with the 9 inputs (6 raw + 3 engineered)
  * same tuning procedure: grid search on the TRAINING set only, 5-fold stratified CV,
    scored by PR-AUC (average precision), refit on the whole training set
  * equal tuning budget: every model gets exactly 36 settings covering its capacity parameters
  * same alert-threshold rule: the threshold that gives the best F1 on the VALIDATION set
  * same test metrics on the untouched TEST set (real 3.4 % failure rate)
  * default settings are also reported, so the gain from tuning is visible for every model
  * the unsupervised methods never see labels during fitting; labels are only used to choose
    their settings and threshold, exactly as for the supervised methods

Outputs: results/fair/fair_all_runs.csv, fair_summary.csv, fair_best_params.csv, fair_stats.csv,
         fair_environment.json
"""
import json
import os
import platform
import sys
import time
import warnings

import numpy as np
import pandas as pd
import scipy
import sklearn
from scipy.stats import friedmanchisquare, wilcoxon, ttest_rel
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.cluster import KMeans
from sklearn.ensemble import HistGradientBoostingClassifier, IsolationForest, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, matthews_corrcoef
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from .config import RESULTS_DIR, SPLIT_SEEDS, TARGET
from .data import load_dataset, make_split
from .evaluate import best_f1_threshold, metrics
from .features import FEATURE_SETS, add_features, assert_no_leakage

OUT = RESULTS_DIR / "fair"
N_JOBS = int(os.environ.get("FAIR_JOBS", "-1"))


# ---------------------------------------------------------------- unsupervised wrappers
class KMeansScorer(BaseEstimator, ClassifierMixin):
    """k-means fitted WITHOUT labels. Score = distance to the nearest centre (far = unusual)."""
    def __init__(self, n_clusters=5, random_state=42):
        self.n_clusters = n_clusters; self.random_state = random_state

    def fit(self, X, y=None):
        self.classes_ = np.array([0, 1])
        self.km_ = KMeans(n_clusters=self.n_clusters, n_init=10, random_state=self.random_state).fit(X)
        return self

    def decision_function(self, X):
        return self.km_.transform(X).min(axis=1)


class IsoScorer(BaseEstimator, ClassifierMixin):
    """Isolation Forest fitted WITHOUT labels. Score = anomaly score (high = unusual)."""
    def __init__(self, n_estimators=200, max_samples="auto", max_features=1.0, random_state=42):
        self.n_estimators = n_estimators; self.max_samples = max_samples
        self.max_features = max_features; self.random_state = random_state

    def fit(self, X, y=None):
        self.classes_ = np.array([0, 1])
        self.iso_ = IsolationForest(n_estimators=self.n_estimators, max_samples=self.max_samples,
                                    max_features=self.max_features, random_state=self.random_state,
                                    n_jobs=1).fit(X)
        return self

    def decision_function(self, X):
        return -self.iso_.score_samples(X)


def P(model, scale):
    return Pipeline(([("scale", StandardScaler())] if scale else []) + [("model", model)])


# name: (family, default pipeline, grid). Defaults = library defaults used in Stage 1 of the report.
# EQUAL BUDGET: every grid has exactly 36 settings, chosen to cover the parameters that control
# that model's capacity / smoothness, so no model gets more tuning effort than another.
def methods():
    return {
        "Random Forest": ("Supervised: ensemble (bagging)",
            P(RandomForestClassifier(random_state=42, n_jobs=1), False),
            {"model__n_estimators": [100, 300, 500], "model__max_depth": [None, 10, 20],
             "model__min_samples_leaf": [1, 3], "model__max_features": ["sqrt", 0.5]}),
        "Gradient boosting": ("Supervised: ensemble (boosting)",
            P(HistGradientBoostingClassifier(random_state=42), False),
            {"model__learning_rate": [0.03, 0.1, 0.3], "model__max_iter": [100, 300],
             "model__max_leaf_nodes": [15, 31, 63], "model__l2_regularization": [0.0, 1.0]}),
        "Decision tree": ("Supervised: single tree",
            P(DecisionTreeClassifier(random_state=42), False),
            {"model__max_depth": [None, 5, 8, 10, 15, 20], "model__min_samples_leaf": [1, 3, 5],
             "model__criterion": ["gini", "entropy"]}),
        "KNN": ("Supervised: distance-based",
            P(KNeighborsClassifier(), True),
            {"model__n_neighbors": [3, 5, 7, 9, 11, 15, 21, 31, 41], "model__weights": ["uniform", "distance"],
             "model__p": [1, 2]}),
        "SVM (RBF)": ("Supervised: kernel",
            P(SVC(kernel="rbf", random_state=42), True),
            {"model__C": [0.1, 0.3, 1, 3, 10, 30], "model__gamma": ["scale", 0.03, 0.3],
             "model__class_weight": [None, "balanced"]}),
        "Neural network (MLP)": ("Supervised: neural network",
            P(MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=600, random_state=42), True),
            {"model__hidden_layer_sizes": [(32,), (64, 32), (128, 64)], "model__alpha": [1e-4, 1e-3, 1e-2],
             "model__learning_rate_init": [1e-3, 1e-2], "model__activation": ["relu", "tanh"]}),
        "Logistic regression": ("Supervised: linear",
            P(LogisticRegression(max_iter=2000), True),
            {"model__C": list(np.logspace(-4, 4, 9)), "model__class_weight": [None, "balanced"],
             "model__penalty": ["l1", "l2"], "model__solver": ["liblinear"]}),
        "Naive Bayes": ("Supervised: probabilistic",
            P(GaussianNB(), False),
            {"model__var_smoothing": list(np.logspace(-12, 0, 36))}),
        "k-means": ("Unsupervised: clustering",
            P(KMeansScorer(), True),
            {"model__n_clusters": list(range(2, 38))}),
        "Isolation Forest": ("Unsupervised: anomaly detection",
            P(IsoScorer(), False),
            {"model__n_estimators": [100, 200, 300], "model__max_samples": [256, 0.25, 0.5, 1.0],
             "model__max_features": [0.5, 0.75, 1.0]}),
    }


def scores(model, X):
    return model.predict_proba(X)[:, 1] if hasattr(model, "predict_proba") and not isinstance(
        model[-1], (SVC,)) else model.decision_function(X)


def evaluate(model, X, y, idx):
    t0 = time.perf_counter(); s_va = scores(model, X.iloc[idx["va"]])
    s_te = scores(model, X.iloc[idx["te"]]); ms = (time.perf_counter() - t0) * 1000 / (len(idx["va"]) + len(idx["te"]))
    thr = best_f1_threshold(y[idx["va"]], s_va)
    m = metrics(y[idx["te"]], s_te, thr)
    pred = (s_te >= thr).astype(int)
    m.update(threshold=thr, mcc=matthews_corrcoef(y[idx["te"]], pred),
             balanced_accuracy=balanced_accuracy_score(y[idx["te"]], pred), predict_ms_per_record=ms)
    return m


def main(seeds=SPLIT_SEEDS, only=None):
    warnings.filterwarnings("ignore")
    OUT.mkdir(parents=True, exist_ok=True)
    df = add_features(load_dataset()); y = df[TARGET].to_numpy()
    sets = {"raw (6 inputs)": FEATURE_SETS["raw"], "engineered (9 inputs)": FEATURE_SETS["physics"]}
    for cols in sets.values():
        assert_no_leakage(cols)
    rows, best = [], []
    t_all = time.perf_counter()
    for seed in seeds:
        tr, va, te = make_split(y, seed); idx = {"tr": tr, "va": va, "te": te}
        for set_name, cols in sets.items():
            X = df[cols]
            for name, (family, pipe, grid) in methods().items():
                if only and name not in only:
                    continue
                # (a) default settings
                mdl = clone(pipe); t0 = time.perf_counter(); mdl.fit(X.iloc[tr], y[tr]); fit_s = time.perf_counter() - t0
                rows.append({"seed": seed, "inputs": set_name, "method": name, "family": family,
                             "setting": "default", "fit_seconds": fit_s, "search_seconds": 0.0,
                             "n_settings": 1, **evaluate(mdl, X, y, idx)})
                # (b) tuned: same CV, same scoring, same budget rule for every model
                cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
                gs = GridSearchCV(clone(pipe), grid, scoring="average_precision", cv=cv, n_jobs=N_JOBS,
                                  refit=True, error_score=np.nan)
                t0 = time.perf_counter(); gs.fit(X.iloc[tr], y[tr]); search_s = time.perf_counter() - t0
                bp = {k.replace("model__", ""): (v if not isinstance(v, (np.floating,)) else float(v))
                      for k, v in gs.best_params_.items()}
                t0 = time.perf_counter(); clone(gs.best_estimator_).fit(X.iloc[tr], y[tr]); fit_s = time.perf_counter() - t0
                n = int(np.prod([len(v) for v in grid.values()]))
                rows.append({"seed": seed, "inputs": set_name, "method": name, "family": family,
                             "setting": "tuned", "fit_seconds": fit_s, "search_seconds": search_s,
                             "n_settings": n, "cv_pr_auc": gs.best_score_, **evaluate(gs.best_estimator_, X, y, idx)})
                best.append({"seed": seed, "inputs": set_name, "method": name, "cv_pr_auc": gs.best_score_,
                             "best_params": json.dumps(bp, default=str)})
                r = rows[-1]
                print(f"seed {seed:>2} | {set_name:<22} | {name:<22} | default F1 {rows[-2]['f1']:.3f} -> "
                      f"tuned F1 {r['f1']:.3f} | {n} settings, {search_s:6.1f} s", flush=True)
            pd.DataFrame(rows).to_csv(OUT / "fair_all_runs.csv", index=False)
            pd.DataFrame(best).to_csv(OUT / "fair_best_params.csv", index=False)

    runs = pd.DataFrame(rows)
    agg = runs.groupby(["inputs", "setting", "method", "family"]).agg(
        f1_mean=("f1", "mean"), f1_std=("f1", "std"), precision_mean=("precision", "mean"),
        recall_mean=("recall", "mean"), pr_auc_mean=("pr_auc", "mean"), pr_auc_std=("pr_auc", "std"),
        roc_auc_mean=("roc_auc", "mean"), mcc_mean=("mcc", "mean"), accuracy_mean=("accuracy", "mean"),
        balanced_accuracy_mean=("balanced_accuracy", "mean"), fit_seconds_mean=("fit_seconds", "mean"),
        search_seconds_mean=("search_seconds", "mean"), predict_ms_mean=("predict_ms_per_record", "mean"),
        n_settings=("n_settings", "first"), fp_total=("fp", "sum"), fn_total=("fn", "sum"),
        tp_total=("tp", "sum")).reset_index()
    agg.to_csv(OUT / "fair_summary.csv", index=False)

    # statistics: tuned models, 9 inputs. Friedman over the 5 splits + paired tests vs Random Forest.
    st = []
    for set_name in sets:
        t = runs[(runs.setting == "tuned") & (runs.inputs == set_name)].pivot(index="seed", columns="method", values="f1")
        if len(t) >= 3:
            fr = friedmanchisquare(*[t[c] for c in t.columns])
            ranks = t.rank(axis=1, ascending=False).mean()
            for c in t.columns:
                d = t["Random Forest"] - t[c]
                row = {"inputs": set_name, "method": c, "mean_rank": ranks[c], "friedman_p": fr.pvalue,
                       "rf_minus_method_mean": d.mean(), "rf_wins_of_5": int((d > 0).sum())}
                if c != "Random Forest":
                    row["paired_t_p"] = ttest_rel(t["Random Forest"], t[c]).pvalue
                    row["wilcoxon_p"] = wilcoxon(t["Random Forest"], t[c]).pvalue if (d != 0).any() else 1.0
                st.append(row)
    pd.DataFrame(st).to_csv(OUT / "fair_stats.csv", index=False)

    env = {"python": sys.version.split()[0], "sklearn": sklearn.__version__, "numpy": np.__version__,
           "pandas": pd.__version__, "scipy": scipy.__version__, "platform": platform.platform(),
           "cpu_cores": os.cpu_count(), "seeds": list(seeds), "total_seconds": time.perf_counter() - t_all,
           "cv": "5-fold stratified, shuffled with the split seed", "scoring": "average_precision (PR-AUC)",
           "threshold_rule": "best F1 on validation", "split": "6000/2000/2000 stratified"}
    (OUT / "fair_environment.json").write_text(json.dumps(env, indent=2))
    print(f"done in {env['total_seconds']/60:.1f} min")


if __name__ == "__main__":
    main()
