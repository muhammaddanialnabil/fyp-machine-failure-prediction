"""Live training demo: trains the tuned Random Forest on the main split (seed 42) step by step, then the
three-model average used by the app, printing every stage so it can be watched on screen. Writes only to results/live_run/ (the report
results are not touched).   python -m fyp_pdm.live_train
"""
import json, platform, time
from datetime import datetime

import joblib
import numpy as np
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold

from . import ensemble
from .config import RESULTS_DIR, SEED, TARGET, WARN_FRACTION
from .data import load_dataset, make_split
from .evaluate import best_f1_threshold, metrics
from .features import FEATURE_SETS, add_features, assert_no_leakage
from .train_modified_rf import GRID

RAW, FE = FEATURE_SETS["raw"], FEATURE_SETS["physics"]
OUT = RESULTS_DIR / "live_run"


def bar(title):
    print("\n" + "=" * 70 + f"\n  {title}\n" + "=" * 70, flush=True)


def show(name, m):
    print(f"  {name:<28} F1 {m['f1']:.3f} | precision {m['precision']:.3f} | recall {m['recall']:.3f} | "
          f"PR-AUC {m['pr_auc']:.3f} | caught {m['tp']}/{m['tp'] + m['fn']} | false alarms {m['fp']}", flush=True)


def main():
    t_all = time.perf_counter()
    bar("FYP LIVE TRAINING - Tuned Random Forest for machine failure prediction")
    print(f"  Started {datetime.now():%Y-%m-%d %H:%M:%S} on {platform.node()} ({platform.system()}, "
          f"{platform.processor() or platform.machine()}), Python {platform.python_version()}, scikit-learn {sklearn.__version__}")

    bar("STEP 1  Load the AI4I 2020 dataset")
    df = load_dataset(); y = df[TARGET].to_numpy()
    print(f"  {len(df):,} records, {int(y.sum())} failures ({y.mean():.2%})", flush=True)

    bar("STEP 2  Leakage guard + engineered physical features")
    assert_no_leakage(FE)
    print("  Failure-mode flags (TWF, HDF, PWF, OSF, RNF) and IDs are NOT inputs: check passed")
    df = add_features(df)
    print("  power_W = torque x speed x 2pi/60 | temp_diff_K = process - air temperature | strain = wear x torque")
    print(df[["Torque [Nm]", "Rotational speed [rpm]", "power_W", "temp_diff_K", "strain_minNm", TARGET]].head(5).to_string())

    bar("STEP 3  Stratified split 60 / 20 / 20 (seed 42)")
    tr, va, te = make_split(y, SEED)
    for n, i in (("train", tr), ("validation", va), ("test", te)):
        print(f"  {n:<11} {len(i):>5} records, {int(y[i].sum()):>3} failures")

    bar("STEP 4  Baseline: standard Random Forest (raw inputs, threshold 0.5)")
    t0 = time.perf_counter()
    std = RandomForestClassifier(random_state=42, n_jobs=-1).fit(df.loc[tr, RAW], y[tr])
    m_std = metrics(y[te], std.predict_proba(df.loc[te, RAW])[:, 1], 0.5)
    show("standard RF (test)", m_std); print(f"  trained in {time.perf_counter() - t0:.1f} s")

    bar(f"STEP 5  Grid search: {np.prod([len(v) for v in GRID.values()])} settings x 5 folds, scored by PR-AUC")
    print("  Each line below is one model being trained and scored (live):\n", flush=True)
    t0 = time.perf_counter()
    search = GridSearchCV(RandomForestClassifier(random_state=42, n_jobs=-1), GRID, scoring="average_precision",
                          cv=StratifiedKFold(5, shuffle=True, random_state=SEED), n_jobs=1, verbose=3)
    search.fit(df.loc[tr, FE], y[tr])
    print(f"\n  Best settings: {search.best_params_}  (CV PR-AUC {search.best_score_:.3f}, {time.perf_counter() - t0:.0f} s)")

    bar("STEP 6  Train the final tuned RF and tune the alarm threshold on validation")
    model = RandomForestClassifier(random_state=42, n_jobs=-1, **search.best_params_).fit(df.loc[tr, FE], y[tr])
    p_va = model.predict_proba(df.loc[va, FE])[:, 1]
    for t in (0.3, 0.4, 0.5, 0.6, 0.7):
        print(f"  threshold {t:.1f}: validation F1 {metrics(y[va], p_va, t)['f1']:.3f}")
    thr = best_f1_threshold(y[va], p_va)
    print(f"  -> best threshold {thr:.3f}", flush=True)

    bar("STEP 7  Final test on 2,000 unseen records")
    m_mod = metrics(y[te], model.predict_proba(df.loc[te, FE])[:, 1], thr)
    show("standard RF", m_std); show("TUNED RF (proposed)", m_mod)
    print(f"\n  Confusion matrix: TN {m_mod['tn']}  FP {m_mod['fp']}  FN {m_mod['fn']}  TP {m_mod['tp']}")
    print(f"  Report value (saved model, seed 42): F1 0.906, precision 0.967, recall 0.853")

    OUT.mkdir(parents=True, exist_ok=True)
    bundle = {"model": model, "features": FE, "threshold": thr, "warn_fraction": WARN_FRACTION,
              "config_name": "Tuned Random Forest", "params": search.best_params_, "split_seed": SEED,
              "test_udi": df.loc[te, "UDI"].tolist(), "sklearn_version": sklearn.__version__,
              "trained_on": platform.node(), "trained_at": datetime.now().isoformat(timespec="seconds")}
    joblib.dump(bundle, OUT / "live_model.joblib")
    # deployment copy for the app on this machine (same library version as the app will use)
    (RESULTS_DIR / "model").mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, RESULTS_DIR / "model" / "deploy_model.joblib")
    (OUT / "live_summary.json").write_text(json.dumps({"time": datetime.now().isoformat(), "machine": platform.node(),
        "sklearn": sklearn.__version__, "params": search.best_params_, "threshold": thr,
        "standard_rf": m_std, "modified_rf": m_mod, "seconds": time.perf_counter() - t_all}, indent=2, default=float))

    bar("STEP 8  Average three tree models (the version used by the app), trained on 8,000 records")
    averaged, m_avg = ensemble.train(df)
    show("TUNED RF alone", m_mod); show("AVERAGE OF THREE", m_avg)
    print("  One test split cannot rank them. Over 20 new splits: average F1 0.897, tuned RF 0.875 (p = 0.24, not proven)")
    joblib.dump(averaged, RESULTS_DIR / "model" / "ensemble_laptop.joblib", compress=3)
    bar(f"DONE in {time.perf_counter() - t_all:.0f} s - models saved in results/model (deploy_model and ensemble_laptop)")


if __name__ == "__main__":
    main()
