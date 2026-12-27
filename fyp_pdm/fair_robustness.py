"""FYP2: fair comparison of the three best methods over 20 stratified splits.

Same protocol as fair_comparison (36-setting grid each, stratified 5-fold CV scored by PR-AUC,
threshold = best validation F1, test used once), 9 inputs. Seeds 42 and 1-4 are reused from the
5-split run; seeds 5-19 are new. The standard Random Forest (defaults, 6 raw inputs, t = 0.5)
is added as the reference.
"""
import json, sys, time, warnings
import numpy as np, pandas as pd
from sklearn.base import clone
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, precision_score, recall_score, average_precision_score
from scipy.stats import friedmanchisquare, ttest_rel, wilcoxon
from fyp_pdm import fair_comparison as fc

OUT = fc.OUT.parent / "fair_robust"
KEEP = ["Random Forest", "Decision tree", "Gradient boosting"]
SET = "engineered (9 inputs)"


def standard_rf(df, y, idx):
    X = df[fc.FEATURE_SETS["raw"]]
    m = RandomForestClassifier(random_state=42, n_jobs=fc.N_JOBS).fit(X.iloc[idx["tr"]], y[idx["tr"]])
    p = m.predict_proba(X.iloc[idx["te"]])[:, 1]; pred = (p >= 0.5).astype(int); yt = y[idx["te"]]
    return dict(f1=f1_score(yt, pred), precision=precision_score(yt, pred, zero_division=0),
                recall=recall_score(yt, pred), pr_auc=average_precision_score(yt, p),
                fp=int(((pred == 1) & (yt == 0)).sum()), tp=int(((pred == 1) & (yt == 1)).sum()),
                fn=int(((pred == 0) & (yt == 1)).sum()))


def main(new_seeds=range(5, 20)):
    warnings.filterwarnings("ignore"); OUT.mkdir(parents=True, exist_ok=True)
    df = fc.add_features(fc.load_dataset()); y = df[fc.TARGET].to_numpy(); cols = fc.FEATURE_SETS["physics"]
    old = pd.read_csv(fc.OUT / "fair_all_runs.csv")
    old = old[(old.inputs == SET) & (old.method.isin(KEEP)) & (old.setting == "tuned")]
    rows = old.to_dict("records"); best = []
    part = OUT / "robust_runs_partial.csv"
    if part.exists():
        rows = pd.read_csv(part).to_dict("records")
    done = {(r["seed"], r["method"]) for r in rows}
    t_all = time.perf_counter()
    for seed in list(fc.SPLIT_SEEDS) + list(new_seeds):
        tr, va, te = fc.make_split(y, seed); idx = {"tr": tr, "va": va, "te": te}
        if (seed, "Standard RF") not in done:
            rows.append({"seed": seed, "inputs": "raw (6 inputs)", "method": "Standard RF", "setting": "default", **standard_rf(df, y, idx)})
        X = df[cols]
        for name, (family, pipe, grid) in fc.methods().items():
            if name not in KEEP or (seed, name) in done:
                continue
            cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
            gs = GridSearchCV(clone(pipe), grid, scoring="average_precision", cv=cv, n_jobs=fc.N_JOBS, refit=True)
            t0 = time.perf_counter(); gs.fit(X.iloc[tr], y[tr]); s = time.perf_counter() - t0
            rows.append({"seed": seed, "inputs": SET, "method": name, "family": family, "setting": "tuned",
                         "search_seconds": s, "cv_pr_auc": gs.best_score_, **fc.evaluate(gs.best_estimator_, X, y, idx)})
            best.append({"seed": seed, "method": name, "best_params": json.dumps({k.replace("model__", ""): v for k, v in gs.best_params_.items()}, default=str)})
            print(f"seed {seed:>2} | {name:<18} | F1 {rows[-1]['f1']:.3f} | {s:5.1f} s", flush=True)
        pd.DataFrame(rows).to_csv(part, index=False)
        if best:
            pd.DataFrame(best).to_csv(OUT / "robust_best_params_new.csv", index=False, mode="a", header=not (OUT / "robust_best_params_new.csv").exists()); best = []
    runs = pd.DataFrame(rows); runs.to_csv(OUT / "robust_runs.csv", index=False)
    summ = runs.groupby("method").agg(n=("f1", "size"), f1_mean=("f1", "mean"), f1_std=("f1", "std"),
        precision_mean=("precision", "mean"), recall_mean=("recall", "mean"), pr_auc_mean=("pr_auc", "mean"),
        fp_total=("fp", "sum"), tp_total=("tp", "sum"), fn_total=("fn", "sum")).sort_values("f1_mean", ascending=False)
    summ.to_csv(OUT / "robust_summary.csv")
    t = runs.pivot(index="seed", columns="method", values="f1")
    fr = friedmanchisquare(*[t[c] for c in t.columns]); st = []
    for c in t.columns:
        if c == "Random Forest":
            continue
        d = t["Random Forest"] - t[c]
        st.append({"method": c, "rf_minus_mean": d.mean(), "rf_wins": int((d > 0).sum()), "ties": int((d == 0).sum()),
                   "n": len(d), "paired_t_p": ttest_rel(t["Random Forest"], t[c]).pvalue,
                   "wilcoxon_p": wilcoxon(t["Random Forest"], t[c]).pvalue, "friedman_p": fr.pvalue})
    pd.DataFrame(st).to_csv(OUT / "robust_stats.csv", index=False)
    print(summ.round(4).to_string()); print(pd.DataFrame(st).round(5).to_string())
    print(f"done in {(time.perf_counter() - t_all) / 60:.1f} min")


if __name__ == "__main__":
    main()
