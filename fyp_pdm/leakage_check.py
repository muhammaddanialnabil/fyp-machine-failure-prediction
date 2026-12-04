"""Leakage demonstration (deliberately WRONG: the failure-mode flags are used as inputs).
python -m fyp_pdm.leakage_check   -> results/tables/leakage_demo.csv
Shows why the mode flags must never be model inputs: they only exist after a failure has happened."""
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from .config import MODE_FLAGS, RESULTS_DIR, RF_PARAMS, SPLIT_SEEDS, TARGET
from .data import load_dataset, make_split
from .evaluate import metrics
from .features import FEATURE_SETS, add_features

df = add_features(load_dataset()); y = df[TARGET].to_numpy(); rows = []
for seed in SPLIT_SEEDS:
    tr, va, te = make_split(y, seed); cols = [*FEATURE_SETS["raw"], *MODE_FLAGS]
    m = RandomForestClassifier(n_jobs=-1, **RF_PARAMS).fit(df.loc[tr, cols], y[tr])
    rows.append(metrics(y[te], m.predict_proba(df.loc[te, cols])[:, 1], 0.5))
out = pd.DataFrame(rows)[["precision", "recall", "f1"]].agg(["mean", "std"])
out.to_csv(RESULTS_DIR / "tables" / "leakage_demo.csv"); print(out.round(3))
