"""Why did the model give this probability? Exact feature contributions for one record.

Method: the feature-contribution (decision-path) method of Palczewska et al. (2013). In every tree the
record moves from the root to a leaf. Each split changes the failure share of the node, and that change
is credited to the input used by the split. Averaged over the forest:

    probability = base rate + sum of the contributions of all inputs      (exact, no approximation)

Extra Trees works the same way. Gradient boosting adds log-odds instead of probabilities, so its path
contributions are found in log-odds and then multiplied by one common factor per record, so that they add up
exactly to its change in probability. The deployed average (ensemble.py) uses the mean of its three members.

This explains the model, not the physics: a contribution is not proof of a cause.
"""
import numpy as np
import pandas as pd

READABLE = {"type_code": "Product type", "Air temperature [K]": "Air temperature",
            "Process temperature [K]": "Process temperature", "Rotational speed [rpm]": "Rotational speed",
            "Torque [Nm]": "Torque", "Tool wear [min]": "Tool wear", "power_W": "Mechanical power",
            "temp_diff_K": "Temperature difference", "strain_minNm": "Tool strain"}
UNITS = {"type_code": "", "Air temperature [K]": "K", "Process temperature [K]": "K", "Rotational speed [rpm]": "rpm",
         "Torque [Nm]": "Nm", "Tool wear [min]": "min", "power_W": "W", "temp_diff_K": "K", "strain_minNm": "min·Nm"}


def boosting_contributions(model, x: pd.DataFrame) -> tuple[float, pd.Series]:
    """Path contributions of a binary HistGradientBoostingClassifier, scaled from log-odds to probability."""
    row, total = x.to_numpy(dtype=float)[0], np.zeros(x.shape[1])
    start = float(np.ravel(model._baseline_prediction)[0])
    for (tree,) in model._predictors:
        t = tree.nodes
        mean = t["value"].astype(float).copy()
        for i in range(len(t) - 1, -1, -1):            # children come after their parent: average of the leaves below
            if not t["is_leaf"][i]:
                a, b = t["left"][i], t["right"][i]
                mean[i] = (mean[a] * t["count"][a] + mean[b] * t["count"][b]) / (t["count"][a] + t["count"][b])
        start, i = start + mean[0], 0
        while not t["is_leaf"][i]:
            f = t["feature_idx"][i]
            j = t["left"][i] if row[f] <= t["num_threshold"][i] else t["right"][i]
            total[f] += mean[j] - mean[i]
            i = j
    chance = lambda z: 1 / (1 + np.exp(-z))
    change = total.sum()
    slope = (chance(start + change) - chance(start)) / change if abs(change) > 1e-9 else chance(start) * (1 - chance(start))
    return float(chance(start)), pd.Series(total * slope, index=list(x.columns))


def contributions(model, x: pd.DataFrame) -> tuple[float, pd.Series]:
    """Return (base rate, contribution of each column of x) for the single row in x."""
    if len(x) != 1:
        raise ValueError("contributions() explains one record at a time")
    if hasattr(model, "models"):                       # the average of several models
        parts = [contributions(m, x) for m in model.models]
        return float(np.mean([b for b, _ in parts])), sum(c for _, c in parts) / len(parts)
    if hasattr(model, "_predictors"):
        return boosting_contributions(model, x)
    row, total, base = x.to_numpy(dtype=np.float32), np.zeros(x.shape[1]), 0.0
    for tree in model.estimators_:
        t = tree.tree_
        value = t.value[:, 0, :]
        p = value[:, 1] / value.sum(axis=1)
        path = tree.decision_path(row).indices      # node ids from the root to the leaf
        base += p[path[0]]
        for parent, child in zip(path[:-1], path[1:]):
            total[t.feature[parent]] += p[child] - p[parent]
    n = len(model.estimators_)
    return base / n, pd.Series(total / n, index=list(x.columns))


def explain_table(model, x: pd.DataFrame) -> tuple[float, pd.DataFrame]:
    """Readable table, largest effect first."""
    base, c = contributions(model, x)
    row = x.iloc[0]
    shown = {k: (["L", "M", "H"][int(row[k])] if k == "type_code" else f"{row[k]:,.1f} {UNITS[k]}" if abs(row[k]) < 1000
                 else f"{row[k]:,.0f} {UNITS[k]}") for k in c.index}
    out = pd.DataFrame({"input": [READABLE[k] for k in c.index], "value": [shown[k] for k in c.index],
                        "contribution": c.to_numpy()})
    return base, out.reindex(out["contribution"].abs().sort_values(ascending=False).index).reset_index(drop=True)
