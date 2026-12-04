"""Replication check against Su and Tseng (P1).   python -m fyp_pdm.replicate_p1

This is MY OWN re-implementation of P1's published protocol, written from the paper's equations
(Eq. 1-7) and the settings in the authors' public repository (read, not executed):
    80:20 stratified split, seed 42; StandardScaler fitted on train only; SMOTE on the scaled
    training part only; Random Forest 200 trees with class_weight='balanced'.
It needs the extra package imbalanced-learn (pip install imbalanced-learn).

Part A: P1's own models and features vs P1's published Table 10 (seed 42).
Part B: what explains the gap to this project's higher F1: feature set and SMOTE, on 5 splits.
"""
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, f1_score, precision_score, recall_score,
                             roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from .config import DATA_PATH, RESULTS_DIR, SPLIT_SEEDS, TARGET
from .data import load_dataset

PUBLISHED_TABLE10 = {  # P1 Table 10 as transcribed in the authors' repository (results/published)
    "LR": dict(accuracy=0.865, precision=0.198, recall=0.897, f1=0.324, roc_auc=0.940),
    "IF": dict(accuracy=0.952, precision=0.283, recall=0.250, f1=0.266, roc_auc=0.873),
    "RF": dict(accuracy=0.986, precision=0.633, recall=0.838, f1=0.722, roc_auc=0.983),
}
PUBLISHED_ABLATION = {  # P1 Figure 14 values (metric definition not stated in the repository)
    "LR": (0.604, 0.825), "IF": (0.467, 0.607), "RF": (0.893, 0.950)}


def p1_features(df):
    """Features of P1 Eq. 1-7. Rolling window = 50 rows ordered by sample ID (trailing only)."""
    out = df.sort_values("UDI").reset_index(drop=True).copy()
    out["type_code"] = out["Type"].map({"L": 0, "M": 1, "H": 2})
    out["dT"] = out["Process temperature [K]"] - out["Air temperature [K]"]
    out["power_kW"] = out["Torque [Nm]"] * out["Rotational speed [rpm]"] / 9550.0
    out["wear_stress"] = out["Tool wear [min]"] * out["Torque [Nm]"]
    out["speed_torque"] = out["Rotational speed [rpm]"] / (out["Torque [Nm]"] + 1e-5)
    out["tw_mean"] = out["Tool wear [min]"].rolling(50, min_periods=1).mean()
    out["tw_std"] = out["Tool wear [min]"].rolling(50, min_periods=1).std().fillna(0.0)
    return out


RAW = ["Air temperature [K]", "Process temperature [K]", "Rotational speed [rpm]", "Torque [Nm]",
       "Tool wear [min]", "type_code"]
SETS = {
    "original (6)": RAW,
    "P1 physics-informed (12)": RAW + ["dT", "power_kW", "wear_stress", "speed_torque", "tw_mean", "tw_std"],
    "this project's 3 features (9)": RAW + ["dT", "power_kW", "wear_stress"],
}


def scores(y, pred, prob):
    return {"accuracy": accuracy_score(y, pred), "precision": precision_score(y, pred, zero_division=0),
            "recall": recall_score(y, pred, zero_division=0), "f1": f1_score(y, pred, zero_division=0),
            "macro_f1": f1_score(y, pred, average="macro"), "weighted_f1": f1_score(y, pred, average="weighted"),
            "roc_auc": roc_auc_score(y, prob)}


def split_scale(df, cols, seed):
    y = df[TARGET].to_numpy()
    tr, te = train_test_split(np.arange(len(df)), test_size=0.2, stratify=y, random_state=seed)
    sc = StandardScaler().fit(df.loc[tr, cols])
    return sc.transform(df.loc[tr, cols]), sc.transform(df.loc[te, cols]), y[tr], y[te]


def rf(class_weight, seed=42):
    return RandomForestClassifier(n_estimators=200, max_depth=None, random_state=42,
                                  class_weight=class_weight, n_jobs=-1)


def part_a(df):
    rows = []
    for fs_name in ("original (6)", "P1 physics-informed (12)"):
        xtr, xte, ytr, yte = split_scale(df, SETS[fs_name], 42)
        xs, ys = SMOTE(random_state=42).fit_resample(xtr, ytr)
        lr = LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42).fit(xtr, ytr)
        rows.append({"model": "LR", "features": fs_name, **scores(yte, lr.predict(xte), lr.predict_proba(xte)[:, 1])})
        iso = IsolationForest(n_estimators=100, contamination="auto", random_state=42).fit(xtr)
        rows.append({"model": "IF", "features": fs_name,
                     **scores(yte, (iso.predict(xte) == -1).astype(int), -iso.score_samples(xte))})
        # The repository says an earlier notebook used contamination 0.034; the published IF row
        # (accuracy 0.952, recall 0.250) is consistent with flagging about 3.4 % of records.
        iso2 = IsolationForest(n_estimators=100, contamination=0.034, random_state=42).fit(xtr)
        rows.append({"model": "IF (contamination 0.034)", "features": fs_name,
                     **scores(yte, (iso2.predict(xte) == -1).astype(int), -iso2.score_samples(xte))})
        m = rf("balanced").fit(xs, ys)
        rows.append({"model": "RF", "features": fs_name, **scores(yte, m.predict(xte), m.predict_proba(xte)[:, 1])})
    return pd.DataFrame(rows)


def part_b(df):
    rows = []
    settings = {"SMOTE + balanced (P1 protocol)": ("smote", "balanced"),
                "no resampling, no weights (this project)": (None, None),
                "no resampling, balanced": (None, "balanced"),
                "SMOTE only": ("smote", None)}
    for seed in SPLIT_SEEDS:
        for fs_name, cols in SETS.items():
            xtr, xte, ytr, yte = split_scale(df, cols, seed)
            for s_name, (resample, cw) in settings.items():
                x, y_ = SMOTE(random_state=seed).fit_resample(xtr, ytr) if resample else (xtr, ytr)
                m = rf(cw).fit(x, y_)
                rows.append({"seed": seed, "features": fs_name, "setting": s_name,
                             **scores(yte, m.predict(xte), m.predict_proba(xte)[:, 1])})
    return pd.DataFrame(rows)


def main():
    df = p1_features(load_dataset(DATA_PATH))
    out = RESULTS_DIR / "tables"; out.mkdir(parents=True, exist_ok=True)
    a = part_a(df); a.to_csv(out / "p1_replication_partA_seed42.csv", index=False)
    pd.set_option("display.width", 220)
    print("PART A - P1 protocol, seed 42 (this code)\n", a.round(3).to_string(index=False))
    print("\nP1 published Table 10 (physics-informed features):")
    for k, v in PUBLISHED_TABLE10.items():
        print(" ", k, v)
    print("P1 published ablation original -> physics (metric not stated):", PUBLISHED_ABLATION)
    b = part_b(df); b.to_csv(out / "p1_replication_partB_all.csv", index=False)
    summ = (b.groupby(["features", "setting"], sort=False)[["precision", "recall", "f1", "macro_f1"]]
            .agg(["mean", "std"]).round(3))
    summ.columns = [f"{a_}_{b_}" for a_, b_ in summ.columns]
    summ.reset_index().to_csv(out / "p1_replication_partB_summary.csv", index=False)
    print("\nPART B - RF, 80:20 split, mean/SD over 5 seeds\n", summ.to_string())


if __name__ == "__main__":
    main()
