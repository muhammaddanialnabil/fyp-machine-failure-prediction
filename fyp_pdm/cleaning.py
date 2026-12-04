"""Data cleaning for AI4I 2020.   python -m fyp_pdm.cleaning

Every check is recorded in results/cleaning/cleaning_log.json so the report can quote it.
Output: data/ai4i2020_clean.csv (same 10,000 rows, tidy names, type code, a quality flag).
Rule used throughout: report problems, do not silently change data. Nothing is deleted.
"""
import json

import numpy as np
import pandas as pd

from .config import DATA_PATH, MODE_FLAGS, RESULTS_DIR, ROOT, SENSOR_COLUMNS, TARGET

RENAME = {
    "UDI": "udi", "Product ID": "product_id", "Type": "type",
    "Air temperature [K]": "air_temp_k", "Process temperature [K]": "process_temp_k",
    "Rotational speed [rpm]": "rot_speed_rpm", "Torque [Nm]": "torque_nm",
    "Tool wear [min]": "tool_wear_min", "Machine failure": "machine_failure",
    "TWF": "twf", "HDF": "hdf", "PWF": "pwf", "OSF": "osf", "RNF": "rnf",
}
SENSORS = ["air_temp_k", "process_temp_k", "rot_speed_rpm", "torque_nm", "tool_wear_min"]
MODES = ["twf", "hdf", "pwf", "osf", "rnf"]


def clean(path=DATA_PATH):
    log = {}
    raw = pd.read_csv(path, encoding="utf-8-sig")              # 1. load (file starts with a BOM)
    log["1_loaded"] = {"rows": len(raw), "columns": raw.shape[1]}

    df = raw.rename(columns=RENAME)                             # 2. tidy column names
    log["2_renamed_columns"] = RENAME

    log["3_missing_values"] = {c: int(v) for c, v in df.isna().sum().items()}           # 3. missing

    feats = ["type", *SENSORS, "machine_failure"]                                       # 4. duplicates
    log["4_duplicates"] = {
        "duplicate_udi": int(df["udi"].duplicated().sum()),
        "duplicate_product_id": int(df["product_id"].duplicated().sum()),
        "duplicate_rows_same_inputs_and_label": int(df.duplicated(subset=feats).sum()),
    }

    bad_numeric = {c: int(pd.to_numeric(df[c], errors="coerce").isna().sum()) for c in SENSORS}  # 5. types
    log["5_non_numeric_values"] = bad_numeric

    log["6_categories"] = {                                                             # 6. categories
        "type_values": df["type"].value_counts().to_dict(),
        "product_id_letter_matches_type": int((df["product_id"].str[0] == df["type"]).sum()),
        "label_values": sorted(df["machine_failure"].unique().tolist()),
    }

    dT = df["process_temp_k"] - df["air_temp_k"]                                        # 7. validity
    log["7_validity"] = {
        **{c: {"min": float(df[c].min()), "max": float(df[c].max())} for c in SENSORS},
        "negative_or_zero_speed": int((df["rot_speed_rpm"] <= 0).sum()),
        "negative_torque": int((df["torque_nm"] < 0).sum()),
        "negative_tool_wear": int((df["tool_wear_min"] < 0).sum()),
        "process_not_hotter_than_air": int((dT <= 0).sum()),
        "temperature_difference_range_k": [round(float(dT.min()), 2), round(float(dT.max()), 2)],
    }

    out = {}                                                                             # 8. outliers (IQR)
    for c in SENSORS:
        q1, q3 = df[c].quantile([0.25, 0.75]); iqr = q3 - q1
        mask = (df[c] < q1 - 1.5 * iqr) | (df[c] > q3 + 1.5 * iqr)
        out[c] = {"outliers": int(mask.sum()),
                  "failures_among_outliers": int(df.loc[mask, "machine_failure"].sum()),
                  "failure_rate_outliers_percent": round(100 * float(df.loc[mask, "machine_failure"].mean()), 1) if mask.any() else None,
                  "failure_rate_others_percent": round(100 * float(df.loc[~mask, "machine_failure"].mean()), 1)}
    log["8_outliers_iqr"] = out

    any_mode = df[MODES].sum(axis=1) > 0                                                 # 9. label consistency
    no_flag = (df["machine_failure"] == 1) & ~any_mode
    flag_no_fail = (df["machine_failure"] == 0) & any_mode
    log["9_label_consistency"] = {
        "failures": int(df["machine_failure"].sum()),
        "failure_rate_percent": round(100 * float(df["machine_failure"].mean()), 2),
        "failure_with_no_mode_flag": int(no_flag.sum()),
        "mode_flag_without_failure": int(flag_no_fail.sum()),
        "mode_flag_without_failure_by_mode": {m: int(((df["machine_failure"] == 0) & (df[m] == 1)).sum()) for m in MODES},
    }
    df["label_check"] = np.select([no_flag, flag_no_fail], ["failure_without_mode_flag", "mode_flag_without_failure"], "ok")

    df["type_code"] = df["type"].map({"L": 0, "M": 1, "H": 2})                          # 10. encode type
    log["10_encoding"] = {"type_code": {"L": 0, "M": 1, "H": 2}}

    log["11_columns_for_model"] = {                                                      # 11. leakage split
        "inputs": ["type_code", *SENSORS],
        "target": "machine_failure",
        "never_inputs_reveal_answer": MODES,
        "never_inputs_identifiers": ["udi", "product_id"],
    }
    log["12_decisions"] = [
        "No rows deleted: no missing values, no duplicates, all values physically valid.",
        "Outliers kept: they are real operating extremes and they hold a large share of the failures.",
        "Label kept as given; the 27 inconsistent rows are marked in label_check, not changed.",
        "Scaling is NOT done here: it is fitted on the training split only, inside the model pipeline.",
        "Class imbalance (3.39 % failures) is handled in modelling, not by deleting or copying rows.",
    ]

    cols = ["udi", "product_id", "type", "type_code", *SENSORS, "machine_failure", *MODES, "label_check"]
    clean_df = df[cols]
    clean_df.to_csv(ROOT / "data" / "ai4i2020_clean.csv", index=False)
    d = RESULTS_DIR / "cleaning"; d.mkdir(parents=True, exist_ok=True)
    (d / "cleaning_log.json").write_text(json.dumps(log, indent=2), encoding="utf-8")
    return clean_df, log


if __name__ == "__main__":
    _, log = clean()
    print(json.dumps(log, indent=2))
