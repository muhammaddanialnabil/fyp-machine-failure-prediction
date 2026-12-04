"""FINAL MODEL: the modified Random Forest of the title.   python -m fyp_pdm.train_modified_rf

Modified Random Forest = standard Random Forest + three modifications:
  1. input stage    - feature engineering: power, temperature difference, tool strain
  2. training stage - hyper-parameter tuning: grid search, 5-fold stratified CV, scored by PR-AUC
  3. decision stage - threshold adjustment: the cut-off with the best F1 on the validation set
Trained on 6,000 records, threshold set on 2,000 validation records, reported on 2,000 test records.
Repeated on 5 random splits for mean +- SD. The seed-42 model is saved for the monitoring app.
"""
import json
import time

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.model_selection import GridSearchCV, StratifiedKFold

from .config import MODE_FLAGS, RESULTS_DIR, SEED, SPLIT_SEEDS, TARGET, WARN_FRACTION
from .data import load_dataset, make_split
from .evaluate import (best_f1_threshold, bootstrap_ci, metrics, per_mode_recall,
                       threshold_sweep)
from .features import FEATURE_SETS, add_features, assert_no_leakage

RAW, FE = FEATURE_SETS["raw"], FEATURE_SETS["physics"]   # FE = raw inputs + 3 engineered features
GRID = {"n_estimators": [100, 300], "max_depth": [None, 10, 20],
        "min_samples_leaf": [1, 3], "max_features": ["sqrt", 0.5]}


def fit_modified_rf(X_tr, y_tr, X_va, y_va, seed):
    search = GridSearchCV(RandomForestClassifier(random_state=42, n_jobs=-1), GRID,
                          scoring="average_precision",
                          cv=StratifiedKFold(5, shuffle=True, random_state=seed), n_jobs=-1)
    t0 = time.perf_counter(); search.fit(X_tr, y_tr); search_s = time.perf_counter() - t0
    model = RandomForestClassifier(random_state=42, n_jobs=-1, **search.best_params_)
    t0 = time.perf_counter(); model.fit(X_tr, y_tr); fit_s = time.perf_counter() - t0
    thr = best_f1_threshold(y_va, model.predict_proba(X_va)[:, 1])
    return model, thr, search.best_params_, search.best_score_, search_s, fit_s


def main():
    assert_no_leakage(FE)
    df = add_features(load_dataset()); y = df[TARGET].to_numpy()
    tables = RESULTS_DIR / "tables"; tables.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "model").mkdir(parents=True, exist_ok=True)

    per_seed, pooled, keep = [], {m: {"events": 0, "caught": 0} for m in [*MODE_FLAGS, "no flag"]}, {}
    for seed in SPLIT_SEEDS:
        tr, va, te = make_split(y, seed)
        model, thr, params, cv_ap, search_s, fit_s = fit_modified_rf(df.loc[tr, FE], y[tr], df.loc[va, FE], y[va], seed)
        p_te = model.predict_proba(df.loc[te, FE])[:, 1]
        std = RandomForestClassifier(random_state=42, n_jobs=-1).fit(df.loc[tr, RAW], y[tr])
        p_std = std.predict_proba(df.loc[te, RAW])[:, 1]
        m_mod, m_std = metrics(y[te], p_te, thr), metrics(y[te], p_std, 0.5)
        per_seed.append({"seed": seed, "threshold": thr, **{f"mod_{k}": v for k, v in m_mod.items()},
                         **{f"std_{k}": v for k, v in m_std.items()}, **params,
                         "cv_pr_auc": cv_ap, "search_seconds": search_s, "fit_seconds": fit_s})
        for k, v in per_mode_recall(df.loc[te], p_te, thr).items():
            pooled[k]["events"] += v["events"]; pooled[k]["caught"] += v["caught"]
        if seed == SEED:
            keep = dict(model=model, thr=thr, params=params, tr=tr, va=va, te=te, p_te=p_te, p_std=p_std)
        print(f"  seed {seed}: modified RF F1 {m_mod['f1']:.3f} (threshold {thr:.2f}, {params}); standard RF F1 {m_std['f1']:.3f}")
    for k in pooled:
        pooled[k]["recall"] = pooled[k]["caught"] / max(pooled[k]["events"], 1)
    ps = pd.DataFrame(per_seed); ps.to_csv(tables / "modified_rf_per_split.csv", index=False)

    k = keep; model, thr, te, va = k["model"], k["thr"], k["te"], k["va"]
    m42 = metrics(y[te], k["p_te"], thr)
    perm = permutation_importance(model, df.loc[va, FE], y[va], scoring="average_precision",
                                  n_repeats=20, random_state=0, n_jobs=-1)
    pd.DataFrame({"feature": FE, "impurity_importance": model.feature_importances_,
                  "permutation_mean": perm.importances_mean, "permutation_std": perm.importances_std}
                 ).sort_values("permutation_mean", ascending=False).to_csv(tables / "modified_rf_importance.csv", index=False)
    pd.DataFrame(threshold_sweep(y[va], model.predict_proba(df.loc[va, FE])[:, 1])).to_csv(
        tables / "modified_rf_threshold_sweep.csv", index=False)
    pred = df.loc[te, ["UDI", TARGET, *MODE_FLAGS]].copy()
    pred["p_standard_rf"], pred["p_modified_rf"] = k["p_std"], k["p_te"]
    pred.to_csv(tables / "modified_rf_test_predictions_seed42.csv", index=False)

    # one-row speed check for the app
    one = df.loc[te[:1], FE]; model.set_params(n_jobs=1); t0 = time.perf_counter()
    for _ in range(50):
        model.predict_proba(one)
    single_ms = (time.perf_counter() - t0) * 1000 / 50

    summary = {c: [float(ps[c].mean()), float(ps[c].std())] for c in
               ["mod_precision", "mod_recall", "mod_f1", "mod_pr_auc", "mod_roc_auc", "mod_accuracy",
                "std_precision", "std_recall", "std_f1", "std_pr_auc"]}
    headline = {"model": "Modified Random Forest", "seed": SEED, "params": k["params"], "threshold": thr,
                "warn_threshold": WARN_FRACTION * thr, "test_seed42": m42,
                "test_seed42_ci95": bootstrap_ci(y[te], k["p_te"], thr),
                "standard_rf_seed42": metrics(y[te], k["p_std"], 0.5),
                "mean_sd_5_splits": summary, "per_mode_pooled_5_splits": pooled,
                "single_record_predict_ms": single_ms, "sklearn": sklearn.__version__}
    (tables / "modified_rf_headline.json").write_text(json.dumps(headline, indent=2, default=float), encoding="utf-8")
    joblib.dump({"model": model, "features": FE, "threshold": thr, "warn_fraction": WARN_FRACTION,
                 "config_name": "Modified Random Forest", "params": k["params"], "split_seed": SEED,
                 "test_udi": df.loc[te, "UDI"].tolist(), "sklearn_version": sklearn.__version__},
                RESULTS_DIR / "model" / "final_model.joblib")
    print(json.dumps({"seed42": {x: round(m42[x], 4) for x in ("precision", "recall", "f1", "pr_auc")},
                      "mean_sd": {a: [round(b[0], 4), round(b[1], 4)] for a, b in summary.items()},
                      "pooled_modes": pooled, "threshold": thr, "params": k["params"]}, indent=1))


if __name__ == "__main__":
    main()
