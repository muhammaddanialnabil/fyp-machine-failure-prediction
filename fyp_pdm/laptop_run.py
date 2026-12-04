"""Run the whole FYP pipeline on a laptop in short steps, with a timing log.

Each step finishes in under three minutes on a 2-core machine, so the work can be run, paused and
resumed one step at a time. Results of every step are cached in results/cache/, and the
`summarise` step writes the same tables, model file and headline numbers as
compare_algorithms.py + train_modified_rf.py.

    python -m fyp_pdm.laptop_run cleaning
    python -m fyp_pdm.laptop_run stage1 --seed 42      # 10 algorithms, raw inputs
    python -m fyp_pdm.laptop_run stage2 --seed 42      # standard RF -> modified RF, plus hybrids
    python -m fyp_pdm.laptop_run final  --seed 42      # final modified RF for that split
    python -m fyp_pdm.laptop_run summarise             # tables, figures data, final_model.joblib
    python -m fyp_pdm.laptop_run all                   # every step in order (about 25 min, 2 cores)

Every step appends one row to results/tables/laptop_training_log.csv (step, seed, seconds, machine).
"""
import argparse
import json
import os
import platform
import time
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
import sklearn
from imblearn.over_sampling import SMOTE
from sklearn.cluster import KMeans
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.preprocessing import StandardScaler

from . import compare_algorithms as ca
from .config import MODE_FLAGS, RESULTS_DIR, SEED, SPLIT_SEEDS, TARGET, WARN_FRACTION
from .data import load_dataset, make_split
from .evaluate import bootstrap_ci, best_f1_threshold, metrics, per_mode_recall, threshold_sweep
from .features import FEATURE_SETS, add_features, assert_no_leakage

RAW, FE = FEATURE_SETS["raw"], FEATURE_SETS["physics"]
GRID = ca.GRID
CACHE = RESULTS_DIR / "cache"
TABLES = RESULTS_DIR / "tables"
LOG = TABLES / "laptop_training_log.csv"


def _data():
    df = add_features(load_dataset())
    return df, df[TARGET].to_numpy()


def _log(step, seed, seconds, note=""):
    TABLES.mkdir(parents=True, exist_ok=True)
    row = {"time_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "step": step,
           "seed": seed, "seconds": round(seconds, 2), "note": note, "machine": platform.node(),
           "os": platform.platform(), "cpu_cores": os.cpu_count(), "python": platform.python_version(),
           "sklearn": sklearn.__version__}
    pd.DataFrame([row]).to_csv(LOG, mode="a", header=not LOG.exists(), index=False)
    print(f"[{step} seed={seed}] {seconds:.1f} s {note}")


def _save(name, obj):
    CACHE.mkdir(parents=True, exist_ok=True)
    (CACHE / name).write_text(json.dumps(obj, indent=1, default=float), encoding="utf-8")


def _load(name):
    return json.loads((CACHE / name).read_text(encoding="utf-8"))


def step_cleaning():
    from .cleaning import clean
    t0 = time.perf_counter(); clean_df, log = clean()
    _log("cleaning", "", time.perf_counter() - t0,
         f"{len(clean_df)} rows kept, {log['9_label_consistency']['failures']} failures")


def step_stage1(seed):
    t0 = time.perf_counter()
    df, y_all = _data()
    tr, va, te = make_split(y_all, seed)
    y = {"tr": y_all[tr], "va": y_all[va], "te": y_all[te]}
    Xtr, Xva, Xte = df.loc[tr, RAW], df.loc[va, RAW], df.loc[te, RAW]
    rows = []
    for name, make in ca.SUPERVISED.items():
        mdl = make(); fit_s = ca.timed_fit(mdl, Xtr, y["tr"])
        s_va, _ = ca.timed_score(mdl, Xva); s_te, ms = ca.timed_score(mdl, Xte)
        rows.append(ca.evaluate(name, y, s_va, s_te, fit_s, ms, seed, "1 algorithm"))
    sc = StandardScaler().fit(Xtr)                     # unsupervised: labels only pick the threshold
    km = KMeans(n_clusters=5, n_init=10, random_state=42)
    fit_s = ca.timed_fit(km, sc.transform(Xtr), None)
    dist = lambda X: km.transform(sc.transform(X)).min(axis=1)
    t1 = time.perf_counter(); s_te = dist(Xte); ms = (time.perf_counter() - t1) * 1000 / len(Xte)
    rows.append(ca.evaluate("k-means (distance to centroid)", y, dist(Xva), s_te, fit_s, ms, seed, "1 algorithm"))
    iso = IsolationForest(n_estimators=200, random_state=42, n_jobs=-1)
    fit_s = ca.timed_fit(iso, Xtr, None)
    t1 = time.perf_counter(); s_te = -iso.score_samples(Xte); ms = (time.perf_counter() - t1) * 1000 / len(Xte)
    rows.append(ca.evaluate("Isolation Forest", y, -iso.score_samples(Xva), s_te, fit_s, ms, seed, "1 algorithm"))
    _save(f"stage1_{seed}.json", rows)
    best = max(rows, key=lambda r: r["f1"])
    _log("stage1 algorithm comparison", seed, time.perf_counter() - t0, f"best F1 {best['method']} {best['f1']:.3f}")


def step_stage2(seed):
    t0 = time.perf_counter()
    df, y_all = _data()
    tr, va, te = make_split(y_all, seed)
    y = {"tr": y_all[tr], "va": y_all[va], "te": y_all[te]}
    rows = []

    def run(name, model, cols, threshold="tuned", extra=None, Xtr=None, ytr=None, Xva=None, Xte=None):
        Xtr = df.loc[tr, cols] if Xtr is None else Xtr
        Xva = df.loc[va, cols] if Xva is None else Xva
        Xte = df.loc[te, cols] if Xte is None else Xte
        fit_s = ca.timed_fit(model, Xtr, y["tr"] if ytr is None else ytr)
        s_va, _ = ca.timed_score(model, Xva); s_te, ms = ca.timed_score(model, Xte)
        r = ca.evaluate(name, y, s_va, s_te, fit_s, ms, seed, "2 modified RF", extra)
        if threshold == "default":
            r.update(threshold=0.5, **metrics(y["te"], s_te, 0.5))
        rows.append(r)

    rf = lambda **kw: RandomForestClassifier(random_state=42, n_jobs=-1, **kw)
    run("M0 Standard RF (defaults, raw inputs, threshold 0.5)", rf(), RAW, "default")
    run("M1 + feature engineering", rf(), FE, "default")
    search = GridSearchCV(rf(), GRID, scoring="average_precision",
                          cv=StratifiedKFold(5, shuffle=True, random_state=seed), n_jobs=-1)
    t1 = time.perf_counter(); search.fit(df.loc[tr, FE], y["tr"]); search_s = time.perf_counter() - t1
    best = search.best_params_
    chosen = {"seed": seed, **best, "cv_average_precision": search.best_score_, "search_seconds": search_s}
    run("M2 + hyper-parameter tuning (grid search, 5-fold CV)", rf(**best), FE, "default", {"search_seconds": search_s})
    run("M3 + decision threshold tuned on validation = MODIFIED RF", rf(**best), FE, "tuned", {"search_seconds": search_s})
    run("Alt: RF + class weights (balanced)", rf(class_weight="balanced", **best), FE, "tuned")
    Xs, ys = SMOTE(random_state=seed).fit_resample(df.loc[tr, FE], y["tr"])
    run("Alt: hybrid SMOTE + RF", rf(**best), FE, "tuned", Xtr=Xs, ytr=ys)
    sc = StandardScaler().fit(df.loc[tr, RAW])
    km = KMeans(n_clusters=5, n_init=10, random_state=42).fit(sc.transform(df.loc[tr, RAW]))
    add = lambda idx: np.hstack([df.loc[idx, FE].to_numpy(), km.transform(sc.transform(df.loc[idx, RAW]))])
    run("Alt: hybrid k-means + RF (cluster distances as extra inputs)", rf(**best), FE, "tuned",
        Xtr=add(tr), Xva=add(va), Xte=add(te))
    _save(f"stage2_{seed}.json", {"rows": rows, "chosen": chosen})
    _log("stage2 modified RF steps", seed, time.perf_counter() - t0,
         f"grid search {search_s:.0f} s, best {best}, M3 F1 {rows[3]['f1']:.3f}")


def step_final(seed):
    """Final modified RF for one split. Re-uses the grid-search result of stage 2 for the same split
    (GridSearchCV with the same data, grid and CV seed gives the same best settings)."""
    assert_no_leakage(FE)
    t0 = time.perf_counter()
    df, y = _data()
    tr, va, te = make_split(y, seed)
    if (CACHE / f"stage2_{seed}.json").exists():
        ch = _load(f"stage2_{seed}.json")["chosen"]
        params = {k: ch[k] for k in GRID}
        params["max_depth"] = None if params["max_depth"] is None else int(params["max_depth"])
        cv_ap, search_s, note = ch["cv_average_precision"], ch["search_seconds"], "settings from stage 2 grid search"
    else:
        search = GridSearchCV(RandomForestClassifier(random_state=42, n_jobs=-1), GRID, scoring="average_precision",
                              cv=StratifiedKFold(5, shuffle=True, random_state=seed), n_jobs=-1)
        t1 = time.perf_counter(); search.fit(df.loc[tr, FE], y[tr]); search_s = time.perf_counter() - t1
        params, cv_ap, note = search.best_params_, search.best_score_, "own grid search"
    model = RandomForestClassifier(random_state=42, n_jobs=-1, **params)
    t1 = time.perf_counter(); model.fit(df.loc[tr, FE], y[tr]); fit_s = time.perf_counter() - t1
    thr = best_f1_threshold(y[va], model.predict_proba(df.loc[va, FE])[:, 1])
    p_te = model.predict_proba(df.loc[te, FE])[:, 1]
    std = RandomForestClassifier(random_state=42, n_jobs=-1).fit(df.loc[tr, RAW], y[tr])
    p_std = std.predict_proba(df.loc[te, RAW])[:, 1]
    m_mod, m_std = metrics(y[te], p_te, thr), metrics(y[te], p_std, 0.5)
    row = {"seed": seed, "threshold": thr, **{f"mod_{k}": v for k, v in m_mod.items()},
           **{f"std_{k}": v for k, v in m_std.items()}, **params, "cv_pr_auc": cv_ap,
           "search_seconds": search_s, "fit_seconds": fit_s}
    modes = per_mode_recall(df.loc[te], p_te, thr)
    _save(f"final_{seed}.json", {"row": row, "modes": modes, "p_te": p_te.tolist(), "p_std": p_std.tolist()})
    if seed == SEED:
        joblib.dump(model, CACHE / f"model_{seed}.joblib")
    _log("final modified RF", seed, time.perf_counter() - t0,
         f"{note}; F1 {m_mod['f1']:.3f} vs standard RF {m_std['f1']:.3f}; fit {fit_s:.1f} s")


def step_summarise():
    t0 = time.perf_counter()
    df, y = _data()
    # ---- algorithm comparison tables (same files as compare_algorithms.py)
    rows, chosen = [], []
    for s in SPLIT_SEEDS:
        rows += _load(f"stage1_{s}.json")
    for s in SPLIT_SEEDS:
        st2 = _load(f"stage2_{s}.json"); rows += st2["rows"]; chosen.append(st2["chosen"])
    d, summ = ca.summarise(rows)
    summ["family"] = summ["method"].map(ca.FAMILY).fillna("")
    d.to_csv(TABLES / "algorithm_comparison_all_runs.csv", index=False)
    summ.to_csv(TABLES / "algorithm_comparison_summary.csv", index=False)
    pd.DataFrame(chosen).to_csv(TABLES / "modified_rf_grid_search.csv", index=False)

    # ---- final model tables (same files as train_modified_rf.py)
    per_seed, pooled = [], {m: {"events": 0, "caught": 0} for m in [*MODE_FLAGS, "no flag"]}
    for s in SPLIT_SEEDS:
        f = _load(f"final_{s}.json"); per_seed.append(f["row"])
        for k, v in f["modes"].items():
            pooled[k]["events"] += v["events"]; pooled[k]["caught"] += v["caught"]
    for k in pooled:
        pooled[k]["recall"] = pooled[k]["caught"] / max(pooled[k]["events"], 1)
    ps = pd.DataFrame(per_seed); ps.to_csv(TABLES / "modified_rf_per_split.csv", index=False)

    f42 = _load(f"final_{SEED}.json"); row = f42["row"]
    model = joblib.load(CACHE / f"model_{SEED}.joblib")
    tr, va, te = make_split(y, SEED)
    thr = row["threshold"]; p_te, p_std = np.array(f42["p_te"]), np.array(f42["p_std"])
    m42 = metrics(y[te], p_te, thr)
    perm = permutation_importance(model, df.loc[va, FE], y[va], scoring="average_precision",
                                  n_repeats=20, random_state=0, n_jobs=-1)
    pd.DataFrame({"feature": FE, "impurity_importance": model.feature_importances_,
                  "permutation_mean": perm.importances_mean, "permutation_std": perm.importances_std}
                 ).sort_values("permutation_mean", ascending=False).to_csv(TABLES / "modified_rf_importance.csv", index=False)
    pd.DataFrame(threshold_sweep(y[va], model.predict_proba(df.loc[va, FE])[:, 1])).to_csv(
        TABLES / "modified_rf_threshold_sweep.csv", index=False)
    pred = df.loc[te, ["UDI", TARGET, *MODE_FLAGS]].copy()
    pred["p_standard_rf"], pred["p_modified_rf"] = p_std, p_te
    pred.to_csv(TABLES / "modified_rf_test_predictions_seed42.csv", index=False)
    one = df.loc[te[:1], FE]; model.set_params(n_jobs=1); t1 = time.perf_counter()
    for _ in range(50):
        model.predict_proba(one)
    single_ms = (time.perf_counter() - t1) * 1000 / 50
    summary = {c: [float(ps[c].mean()), float(ps[c].std())] for c in
               ["mod_precision", "mod_recall", "mod_f1", "mod_pr_auc", "mod_roc_auc", "mod_accuracy",
                "std_precision", "std_recall", "std_f1", "std_pr_auc"]}
    params = {k: row[k] for k in GRID}
    headline = {"model": "Modified Random Forest", "seed": SEED, "params": params, "threshold": thr,
                "warn_threshold": WARN_FRACTION * thr, "test_seed42": m42,
                "test_seed42_ci95": bootstrap_ci(y[te], p_te, thr),
                "standard_rf_seed42": metrics(y[te], p_std, 0.5),
                "mean_sd_5_splits": summary, "per_mode_pooled_5_splits": pooled,
                "single_record_predict_ms": single_ms, "sklearn": sklearn.__version__,
                "trained_on": {"machine": platform.node(), "os": platform.platform(), "cpu_cores": os.cpu_count()}}
    (TABLES / "modified_rf_headline.json").write_text(json.dumps(headline, indent=2, default=float), encoding="utf-8")
    (RESULTS_DIR / "model").mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "features": FE, "threshold": thr, "warn_fraction": WARN_FRACTION,
                 "config_name": "Modified Random Forest", "params": params, "split_seed": SEED,
                 "test_udi": df.loc[te, "UDI"].tolist(), "sklearn_version": sklearn.__version__},
                RESULTS_DIR / "model" / "final_model.joblib")
    _log("summarise", "", time.perf_counter() - t0,
         f"mean F1 {summary['mod_f1'][0]:.3f} +- {summary['mod_f1'][1]:.3f}; seed42 F1 {m42['f1']:.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["cleaning", "stage1", "stage2", "final", "summarise", "all"])
    ap.add_argument("--seed", type=int, default=SEED)
    a = ap.parse_args()
    if a.step == "all":
        step_cleaning()
        for s in SPLIT_SEEDS:
            step_stage1(s)
        for s in SPLIT_SEEDS:
            step_stage2(s); step_final(s)
        step_summarise()
    elif a.step == "cleaning":
        step_cleaning()
    elif a.step == "summarise":
        step_summarise()
    else:
        {"stage1": step_stage1, "stage2": step_stage2, "final": step_final}[a.step](a.seed)


if __name__ == "__main__":
    main()
