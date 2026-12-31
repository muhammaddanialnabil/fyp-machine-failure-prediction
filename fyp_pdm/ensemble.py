"""FYP2 DEPLOYED MODEL: the average of three tree models.   python -m fyp_pdm.ensemble

    failure probability = (tuned Random Forest + Extra Trees + gradient boosting) / 3

The tuned Random Forest of FYP1 keeps its settings, its nine inputs and the real (unbalanced) data. Two other
tree models are added because each makes slightly different mistakes, and averaging cancels part of them.
Only the 8,000 training + validation records of split 42 are used. Every choice (the forest settings and the
alarm level) comes from 5-fold out-of-fold predictions on those records. The 2,000 test records are scored once.

What may be claimed: on 20 new splits F1 rose from 0.875 to 0.897 (better on 15, equal on 2, worse on 3), but the corrected
test does not prove it (p = 0.24). Over all 40 splits it is 0.880 to 0.902. See results/ensemble/.
"""
import json
from datetime import datetime
from functools import lru_cache

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import ThreadpoolController

from .config import RESULTS_DIR, SEED, TARGET, WARN_FRACTION
from .data import load_dataset, make_split
from .evaluate import best_f1_threshold, metrics, per_mode_recall
from .features import FEATURE_SETS, add_features, assert_no_leakage

FE, OUT = FEATURE_SETS["physics"], RESULTS_DIR / "ensemble"
FOREST = dict(n_estimators=300, max_depth=10, max_features=0.5, min_samples_leaf=1)   # grid search of FYP1, split 42
WIDER = [{}, dict(max_features=1.0), dict(criterion="entropy"), dict(max_features=1.0, criterion="entropy")]
NAMES = ["Tuned Random Forest", "Extra Trees", "Gradient boosting"]


@lru_cache(maxsize=1)
def _threads() -> ThreadpoolController:
    return ThreadpoolController()


def one_thread():
    """Gradient boosting starts one thread per core of the whole server, even for one record. On a shared online server
    that took 1.8 s instead of about 10 ms, so every prediction here is limited to one thread."""
    return _threads().limit(limits=1, user_api="openmp")


def one_record(forest, x: np.ndarray) -> float:
    """Same mean over the trees as forest.predict_proba, without the thread set-up that dominates for a single record."""
    return sum(t.tree_.predict(x)[0, 1] for t in forest.estimators_) / len(forest.estimators_)


class AveragedModel:
    """Mean failure probability of already chosen models. Same interface as one scikit-learn classifier."""

    def __init__(self, models, names=NAMES):
        self.models, self.names, self.classes_ = list(models), list(names), np.array([0, 1])

    def fit(self, X, y):
        for m in self.models:
            m.fit(X, y)
        return self

    def member_probabilities(self, X) -> np.ndarray:
        """One column per model."""
        with one_thread():
            if len(X) == 1:
                x = np.asarray(X, dtype=np.float32)
                return np.array([[one_record(m, x) if hasattr(m, "estimators_") else m.predict_proba(X)[0, 1] for m in self.models]])
            return np.column_stack([m.predict_proba(X)[:, 1] for m in self.models])

    def predict_proba(self, X) -> np.ndarray:
        p = self.member_probabilities(X).mean(axis=1)
        return np.column_stack([1 - p, p])

    def set_params(self, n_jobs=None):
        for m in self.models:
            if "n_jobs" in m.get_params():
                m.set_params(n_jobs=n_jobs)
        return self


def build(forest: dict, n_jobs: int = -1) -> AveragedModel:
    return AveragedModel([
        RandomForestClassifier(random_state=42, n_jobs=n_jobs, **forest),
        ExtraTreesClassifier(random_state=42, n_jobs=n_jobs, n_estimators=300, max_features=1.0),
        HistGradientBoostingClassifier(random_state=42, max_iter=150, learning_rate=0.05, max_leaf_nodes=15,
                                       min_samples_leaf=10)])


def out_of_fold(make, X, y, seed=SEED) -> np.ndarray:
    """Every record is scored by a model that did not train on it."""
    p = np.zeros(len(y))
    for a, b in StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y):
        p[b] = make().fit(X.iloc[a], y[a]).predict_proba(X.iloc[b])[:, 1]
    return p


def train(df=None, seed=SEED, say=print) -> tuple[dict, dict]:
    """Return the bundle used by the app and the scores on the 2,000 test records."""
    df = add_features(load_dataset()) if df is None else df
    assert_no_leakage(FE)
    y = df[TARGET].to_numpy()
    tr, va, te = make_split(y, seed)
    pool = np.sort(np.r_[tr, va]); X, yp = df.loc[pool, FE], y[pool]
    say(f"  {len(pool):,} training records, {int(yp.sum())} failures. {len(te):,} test records are put aside.")
    best, best_ap = None, -1.0
    for extra in WIDER:
        s = {**FOREST, **extra}
        ap = average_precision_score(yp, out_of_fold(lambda: build(s).models[0], X, yp, seed))
        say(f"  forest {extra or 'with its FYP1 settings'}: out-of-fold PR-AUC {ap:.4f}")
        if ap > best_ap:
            best, best_ap = s, ap
    oof = out_of_fold(lambda: build(best), X, yp, seed)
    threshold = best_f1_threshold(yp, oof)
    say(f"  alarm level from the out-of-fold predictions: {threshold:.3f}")
    model = build(best).fit(X, yp)
    p = model.predict_proba(df.loc[te, FE])[:, 1]
    m = metrics(y[te], p, threshold)
    bundle = {"model": model, "features": FE, "threshold": threshold, "warn_fraction": WARN_FRACTION,
              "config_name": "Average of three tree models", "params": best, "members": NAMES, "split_seed": seed,
              "test_udi": df.loc[te, "UDI"].tolist(), "oof_y": yp.astype(np.int8), "oof_p": oof,
              "base_rate": float(yp.mean()), "sklearn_version": sklearn.__version__,
              "trained_at": datetime.now().isoformat(timespec="seconds")}
    m["by_cause"] = per_mode_recall(df.loc[te], p, threshold)
    return bundle, m


def main():
    bundle, m = train()
    OUT.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, RESULTS_DIR / "model" / "ensemble_model.joblib", compress=3)
    m |= {"threshold": bundle["threshold"], "forest": bundle["params"], "sklearn": sklearn.__version__}
    (OUT / "main_split.json").write_text(json.dumps(m, indent=2, default=float), encoding="utf-8")
    print(f"  TEST  F1 {m['f1']:.3f} | precision {m['precision']:.3f} | recall {m['recall']:.3f} | PR-AUC {m['pr_auc']:.3f} | "
          f"caught {m['tp']} of {m['tp'] + m['fn']} | false alarms {m['fp']}")


if __name__ == "__main__":
    from fyp_pdm import ensemble          # so that the saved model points to this module and not to __main__
    ensemble.main()
