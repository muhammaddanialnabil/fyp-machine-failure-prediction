"""Run every experiment in the report.   Usage (from the project folder):  python -m fyp_pdm.experiments

Outputs go to results/tables/*.csv|json and results/model/final_model.joblib.
Model SELECTION uses the validation set only. The test set is only used to report results.
"""
import json
import platform
import time
from datetime import date

import joblib
import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import __version__
from .config import (DATA_PATH, MODE_FLAGS, RESULTS_DIR, RF_PARAMS, SEED, SPLIT_SEEDS,
                     TARGET, WARN_FRACTION)
from .data import data_quality_report, file_sha256, load_dataset, make_split
from .evaluate import (best_f1_threshold, bootstrap_ci, metrics, per_mode_recall,
                       threshold_sweep)
from .features import FEATURE_SETS, add_features, assert_no_leakage

# (name, model kind, feature set, class_weight)
CONFIGS = [
    ("Majority baseline", "majority", "raw", None),
    ("LR raw", "lr", "raw", None),
    ("LR physics", "lr", "physics", None),
    ("RF raw", "rf", "raw", None),
    ("RF raw + balanced", "rf", "raw", "balanced"),
    ("RF physics", "rf", "physics", None),
    ("RF physics + balanced", "rf", "physics", "balanced"),
    ("RF raw + power", "rf", "raw+power", None),
    ("RF raw + dT", "rf", "raw+dT", None),
    ("RF raw + strain", "rf", "raw+strain", None),
]
SELECTION_POOL = ["RF raw", "RF raw + balanced", "RF physics", "RF physics + balanced"]


def build_model(kind, class_weight=None):
    if kind == "majority":
        return DummyClassifier(strategy="most_frequent")
    if kind == "lr":
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=SEED))
    return RandomForestClassifier(class_weight=class_weight, n_jobs=-1, **RF_PARAMS)


def save_json(obj, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=float), encoding="utf-8")


def main(data_path=DATA_PATH, out_dir=RESULTS_DIR):
    tables = out_dir / "tables"; tables.mkdir(parents=True, exist_ok=True)
    (out_dir / "model").mkdir(parents=True, exist_ok=True)

    df = add_features(load_dataset(data_path))
    y = df[TARGET].to_numpy()
    quality = data_quality_report(df)
    save_json(quality, tables / "data_quality.json")
    print(f"Dataset OK: {quality['rows']} rows, {quality['failures']} failures "
          f"({quality['failure_rate_percent']} %)")

    rows, main_models, main_probs = [], {}, {}
    for seed in SPLIT_SEEDS:
        tr, va, te = make_split(y, seed)
        for name, kind, fs, cw in CONFIGS:
            cols = FEATURE_SETS[fs]; assert_no_leakage(cols)
            model = build_model(kind, cw)
            t0 = time.perf_counter(); model.fit(df.loc[tr, cols], y[tr]); fit_s = time.perf_counter() - t0
            p_va = model.predict_proba(df.loc[va, cols])[:, 1]
            p_te = model.predict_proba(df.loc[te, cols])[:, 1]
            thr_tuned = best_f1_threshold(y[va], p_va)
            for rule, thr in (("default 0.5", 0.5), ("tuned on validation", thr_tuned)):
                for split, yy, pp in (("validation", y[va], p_va), ("test", y[te], p_te)):
                    rows.append({"seed": seed, "config": name, "threshold_rule": rule,
                                 "threshold": thr, "split": split, "fit_seconds": fit_s,
                                 **metrics(yy, pp, thr)})
            if seed == SEED:
                main_models[name] = model; main_probs[name] = (p_va, p_te, thr_tuned)
        print(f"  split seed {seed}: done")
    runs = pd.DataFrame(rows)
    runs.to_csv(tables / "all_runs.csv", index=False)

    # --- Summary over the 5 splits (test set) ---
    test = runs[runs["split"] == "test"]
    summary = (test.groupby(["config", "threshold_rule"], sort=False)
               [["precision", "recall", "f1", "pr_auc", "roc_auc", "accuracy"]]
               .agg(["mean", "std"]))
    summary.columns = [f"{a}_{b}" for a, b in summary.columns]
    summary.reset_index().to_csv(tables / "summary_5splits_test.csv", index=False)

    # --- Model selection on VALIDATION F1 at the default threshold (not on test) ---
    val = runs[(runs["split"] == "validation") & (runs["threshold_rule"] == "default 0.5")
               & (runs["config"].isin(SELECTION_POOL))]
    sel = val.groupby("config")["f1"].mean().sort_values(ascending=False)
    sel.rename("mean_validation_f1").reset_index().to_csv(tables / "model_selection_validation.csv", index=False)
    chosen = sel.index[0]
    _, kind, fs, cw = next(c for c in CONFIGS if c[0] == chosen)
    cols = FEATURE_SETS[fs]
    model = main_models[chosen]
    p_va, p_te, thr = main_probs[chosen]
    tr, va, te = make_split(y, SEED)
    print(f"Selected on validation: {chosen} (threshold tuned on validation = {thr:.3f})")

    # --- Final model: test results with uncertainty ---
    final = metrics(y[te], p_te, thr)
    final_default = metrics(y[te], p_te, 0.5)
    ci = bootstrap_ci(y[te], p_te, thr)
    ci_default = bootstrap_ci(y[te], p_te, 0.5)
    mode_main = per_mode_recall(df.loc[te], p_te, thr)

    # Per-mode recall pooled over the 5 splits (same chosen config, own tuned threshold each time)
    pooled = {m: {"events": 0, "caught": 0} for m in [*MODE_FLAGS, "no flag"]}
    for seed in SPLIT_SEEDS:
        tr_s, va_s, te_s = make_split(y, seed)
        mdl = build_model(kind, cw).fit(df.loc[tr_s, cols], y[tr_s])
        thr_s = best_f1_threshold(y[va_s], mdl.predict_proba(df.loc[va_s, cols])[:, 1])
        res = per_mode_recall(df.loc[te_s], mdl.predict_proba(df.loc[te_s, cols])[:, 1], thr_s)
        for m in pooled:
            pooled[m]["events"] += res[m]["events"]; pooled[m]["caught"] += res[m]["caught"]
    for m in pooled:
        pooled[m]["recall"] = pooled[m]["caught"] / max(pooled[m]["events"], 1)

    # --- Leakage demonstration (deliberately WRONG: answer columns used as inputs) ---
    leak_rows = []
    for seed in SPLIT_SEEDS:
        tr_s, va_s, te_s = make_split(y, seed)
        leak_cols = [*FEATURE_SETS["raw"], *MODE_FLAGS]
        mdl = RandomForestClassifier(n_jobs=-1, **RF_PARAMS).fit(df.loc[tr_s, leak_cols], y[tr_s])
        leak_rows.append(metrics(y[te_s], mdl.predict_proba(df.loc[te_s, leak_cols])[:, 1], 0.5))
    leak = pd.DataFrame(leak_rows)[["precision", "recall", "f1"]].agg(["mean", "std"])
    leak.to_csv(tables / "leakage_demo.csv")

    # --- Feature importance (impurity on the model; permutation on VALIDATION data) ---
    perm = permutation_importance(model, df.loc[va, cols], y[va], scoring="average_precision",
                                  n_repeats=20, random_state=0, n_jobs=-1)
    imp = pd.DataFrame({"feature": cols, "impurity_importance": model.feature_importances_,
                        "permutation_mean": perm.importances_mean,
                        "permutation_std": perm.importances_std}).sort_values("permutation_mean", ascending=False)
    imp.to_csv(tables / "feature_importance.csv", index=False)

    # --- Threshold sweep on validation (for the threshold figure and alert levels) ---
    pd.DataFrame(threshold_sweep(y[va], p_va)).to_csv(tables / "threshold_sweep_validation.csv", index=False)

    # --- Predictions of all main-split models on the test set (for figures) ---
    pred = df.loc[te, ["UDI", TARGET, *MODE_FLAGS]].copy()
    for name, (_, p_t, t_) in main_probs.items():
        pred[f"p::{name}"] = p_t
    pred.to_csv(tables / "test_predictions_seed42.csv", index=False)
    val_pred = df.loc[va, ["UDI", TARGET]].copy()
    for name, (p_v, _, _) in main_probs.items():
        val_pred[f"p::{name}"] = p_v
    val_pred.to_csv(tables / "validation_predictions_seed42.csv", index=False)
    thresholds = {name: v[2] for name, v in main_probs.items()}

    # --- Save the final model bundle used by the monitoring system ---
    bundle = {"model": model, "features": cols, "threshold": thr, "warn_fraction": WARN_FRACTION,
              "config_name": chosen, "split_seed": SEED,
              "test_udi": df.loc[te, "UDI"].tolist(), "sklearn_version": sklearn.__version__}
    # Earlier study model. The app and replay use the modified RF from train_modified_rf.py.
    joblib.dump(bundle, out_dir / "model" / "rf_physics_study.joblib")

    headline = {
        "chosen_config": chosen, "threshold_tuned": thr, "warn_threshold": WARN_FRACTION * thr,
        "test_tuned": final, "test_tuned_ci95": ci,
        "test_default": final_default, "test_default_ci95": ci_default,
        "test_failures": int(y[te].sum()), "test_rows": int(len(te)),
        "train_failures": int(y[tr].sum()), "val_failures": int(y[va].sum()),
        "per_mode_seed42": mode_main, "per_mode_pooled_5splits": pooled,
        "thresholds_per_config_seed42": thresholds,
        "leakage_demo_f1_mean": float(leak.loc["mean", "f1"]),
        "leakage_demo_f1_std": float(leak.loc["std", "f1"]),
    }
    save_json(headline, tables / "headline.json")
    save_json({
        "date": str(date.today()), "package_version": __version__,
        "python": platform.python_version(), "sklearn": sklearn.__version__,
        "pandas": pd.__version__, "numpy": np.__version__, "scipy": scipy.__version__,
        "dataset_sha256": file_sha256(data_path), "rf_params": RF_PARAMS,
        "split_seeds": list(SPLIT_SEEDS), "main_seed": SEED,
    }, tables / "run_info.json")

    pd.set_option("display.width", 200)
    print("\nTest set, mean over 5 splits (tuned threshold):")
    show = summary.reset_index()
    show = show[show["threshold_rule"] == "tuned on validation"]
    print(show[["config", "precision_mean", "recall_mean", "f1_mean", "f1_std", "pr_auc_mean"]].round(3).to_string(index=False))
    print(f"\nFinal model ({chosen}), seed-{SEED} test set: F1={final['f1']:.3f} "
          f"P={final['precision']:.3f} R={final['recall']:.3f}  CI95 F1={ci['f1'][0]:.3f}-{ci['f1'][1]:.3f}")


if __name__ == "__main__":
    main()
