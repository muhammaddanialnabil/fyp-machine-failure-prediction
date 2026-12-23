"""FYP2: a planned tool-change rule for the one failure type the model cannot predict.

Tool-wear failures (TWF) happen at a random wear time between 200 and 240 min, so no model can say which
minute it will be. A maintenance rule can still prevent them: change the tool when its wear reaches a limit.
The 10,000 records are in time order, so they can be cut into tool lives (wear drops when a tool is changed).
For each limit this script counts the TWF that come AFTER the first record at the limit (prevented by the
change) and the tool minutes that are given up.

    python -m fyp_pdm.tool_wear_rule
"""
import numpy as np
import pandas as pd

from .config import RESULTS_DIR, TARGET
from .data import load_dataset

OUT = RESULTS_DIR / "tool_wear"
LIMITS = [180, 190, 195, 200, 205, 210, 215, 220, 230]


def tool_lives(df: pd.DataFrame) -> pd.Series:
    """Number the tool lives: a new one starts whenever the wear counter goes down."""
    return (df["Tool wear [min]"].diff() < 0).cumsum()


def study(df: pd.DataFrame) -> pd.DataFrame:
    df = df.assign(life=tool_lives(df)); wear, rows = df["Tool wear [min]"], []
    n_twf = int(df["TWF"].sum())
    for limit in LIMITS:
        prevented = missed = at_change = changes = 0; lost = []; after = 0; other = 0
        for _, g in df.groupby("life"):
            due = np.flatnonzero(g["Tool wear [min]"].to_numpy() >= limit)
            twf = np.flatnonzero(g["TWF"].to_numpy() == 1)
            if len(due) == 0:
                missed += len(twf); continue
            changes += 1; first = due[0]; after += len(g) - first - 1
            lost.append(g["Tool wear [min]"].iloc[-1] - g["Tool wear [min]"].iloc[first])
            prevented += int((twf > first).sum()); at_change += int((twf == first).sum()); missed += int((twf < first).sum())
            other += int(((g[TARGET].to_numpy()[first + 1:] == 1) & (g["TWF"].to_numpy()[first + 1:] == 0)).sum())
        rows.append({"limit_min": limit, "tool_lives": int(df["life"].nunique()), "planned_changes": changes,
                     "twf_total": n_twf, "twf_prevented": prevented, "twf_at_the_change_record": at_change,
                     "twf_before_limit": missed, "other_failures_after_limit": other,
                     "mean_tool_minutes_given_up": float(np.mean(lost)), "max_tool_wear_seen": float(wear.max()),
                     "records_after_limit": after})
    return pd.DataFrame(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    t = study(load_dataset()); t.to_csv(OUT / "tool_change_limits.csv", index=False)
    print(t.round(2).to_string())


if __name__ == "__main__":
    main()
