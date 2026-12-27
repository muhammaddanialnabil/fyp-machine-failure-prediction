"""Why did the model give this probability? Exact feature contributions for one record.

Method: the feature-contribution (decision-path) method of Palczewska et al. (2013). In every tree the
record moves from the root to a leaf. Each split changes the failure share of the node, and that change
is credited to the input used by the split. Averaged over the forest:

    probability = base rate + sum of the contributions of all inputs      (exact, no approximation)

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


def contributions(model, x: pd.DataFrame) -> tuple[float, pd.Series]:
    """Return (base rate, contribution of each column of x) for the single row in x."""
    if len(x) != 1:
        raise ValueError("contributions() explains one record at a time")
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
