"""Metrics, threshold choice and uncertainty. Everything is about the FAILURE class (label 1)."""
import numpy as np
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score,
                             precision_recall_curve, precision_score, recall_score,
                             roc_auc_score)

from .config import MODE_FLAGS, TARGET


def confusion(y, pred):
    y = np.asarray(y); pred = np.asarray(pred)
    tp = int(((y == 1) & (pred == 1)).sum()); fp = int(((y == 0) & (pred == 1)).sum())
    fn = int(((y == 1) & (pred == 0)).sum()); tn = int(((y == 0) & (pred == 0)).sum())
    return tn, fp, fn, tp


def metrics(y, prob, threshold=0.5) -> dict:
    """Failure-class precision / recall / F1, plus accuracy, PR-AUC and ROC-AUC."""
    y = np.asarray(y); prob = np.asarray(prob)
    pred = (prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion(y, pred)
    constant = np.unique(prob).size < 2  # e.g. the majority baseline outputs one number
    return {
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "f1": f1_score(y, pred, zero_division=0),
        "accuracy": accuracy_score(y, pred),
        "pr_auc": float("nan") if constant else average_precision_score(y, prob),
        "roc_auc": float("nan") if constant else roc_auc_score(y, prob),
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
    }


def best_f1_threshold(y_val, prob_val) -> float:
    """Pick the probability threshold that maximises failure-class F1 on the VALIDATION set."""
    y_val = np.asarray(y_val); prob_val = np.asarray(prob_val)
    if np.unique(prob_val).size < 2:
        return 0.5
    precision, recall, thresholds = precision_recall_curve(y_val, prob_val)
    f1 = 2 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], 1e-12)
    return float(thresholds[int(np.argmax(f1))])


def threshold_sweep(y, prob, grid=None):
    """Precision / recall / F1 at many thresholds (used for the threshold figure)."""
    grid = np.round(np.arange(0.02, 0.99, 0.01), 2) if grid is None else grid
    rows = []
    for t in grid:
        m = metrics(y, prob, t)
        rows.append({"threshold": float(t), "precision": m["precision"],
                     "recall": m["recall"], "f1": m["f1"]})
    return rows


def bootstrap_ci(y, prob, threshold, n_boot=2000, seed=0):
    """95 % bootstrap interval for failure-class precision, recall and F1 on one test set."""
    y = np.asarray(y); pred = (np.asarray(prob) >= threshold).astype(int)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(y), size=(n_boot, len(y)))
    yt, yp = y[idx], pred[idx]
    tp = ((yt == 1) & (yp == 1)).sum(1); fp = ((yt == 0) & (yp == 1)).sum(1)
    fn = ((yt == 1) & (yp == 0)).sum(1)
    out = {
        "precision": tp / np.maximum(tp + fp, 1),
        "recall": tp / np.maximum(tp + fn, 1),
        "f1": 2 * tp / np.maximum(2 * tp + fp + fn, 1),
    }
    return {k: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) for k, v in out.items()}


def per_mode_recall(frame, prob, threshold) -> dict:
    """Recall for each failure mode, counting only rows whose label is really 'failure'.

    Mode flags are used ONLY here, to analyse results (never as model inputs). Two quirks of the
    AI4I file are handled on purpose: 18 of the 19 RNF-flagged rows have Machine failure = 0, and
    9 failure rows have no mode flag at all (reported as 'no flag').
    """
    pred = (np.asarray(prob) >= threshold).astype(int)
    is_failure = frame[TARGET].to_numpy() == 1
    groups = {mode: (frame[mode].to_numpy() == 1) & is_failure for mode in MODE_FLAGS}
    groups["no flag"] = is_failure & (frame[MODE_FLAGS].sum(axis=1).to_numpy() == 0)
    result = {}
    for name, has in groups.items():
        n = int(has.sum())
        caught = int((pred[has] == 1).sum())
        result[name] = {"events": n, "caught": caught, "recall": (caught / n) if n else float("nan")}
    return result
