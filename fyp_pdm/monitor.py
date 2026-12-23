"""The automatic monitoring layer: score one machine record, set an alert level, trigger a response.

Alert levels (t = the decision threshold chosen on the validation set):
    p <  0.5 * t        NORMAL    -> no action
    0.5 * t <= p < t    WARNING   -> schedule an inspection
    p >= t              CRITICAL  -> simulated STOP command + a maintenance work order
A record with missing / impossible values is not scored: it is marked INVALID_INPUT.

Separate from the model, a planned tool-change rule opens one TC order per tool when its wear reaches
TOOL_CHANGE_AT_MIN. It covers tool-wear failures, which happen at a random time and cannot be predicted
(see tool_wear_rule.py). It never changes the alert level.
"""
import math
from typing import Mapping

import joblib
import pandas as pd

from .config import (LOW_DELTA_T_K, LOW_SPEED_RPM, POWER_MAX_W, POWER_MIN_W, SENSOR_COLUMNS,
                     STRAIN_LIMIT_MINNM, TOOL_CHANGE_AT_MIN, TOOL_WEAR_WINDOW_START_MIN)
from .features import DELTA_T, POWER, STRAIN, TYPE_MAP, add_features

ACTIONS = {
    "NORMAL": "none",
    "WARNING": "SCHEDULE_INSPECTION",
    "CRITICAL": "STOP_COMMAND_SENT (simulated) + WORK_ORDER_CREATED",
    "INVALID_INPUT": "RECORD_REJECTED",
}


# What the technician should do for each documented limit (shown with the alert, not a model input).
ADVICE = {
    "POWER_OUT_OF_RANGE": "Bring torque x speed back between 3,500 W and 9,000 W, then check the drive and the cutting load.",
    "LOW_COOLING_AT_LOW_SPEED": "Raise the speed above 1,380 rpm or improve cooling until process minus air temperature is at least 8.6 K.",
    "OVERSTRAIN": "Change the worn tool or reduce the torque: tool wear x torque is above the limit of this product type.",
    "TOOL_WEAR_IN_REPLACEMENT_WINDOW": "Change the tool now: failures from wear start at 200 min.",
}


def classify_level(prob: float, threshold: float, warn_fraction: float = 0.5) -> str:
    if prob >= threshold:
        return "CRITICAL"
    if prob >= warn_fraction * threshold:
        return "WARNING"
    return "NORMAL"


def validate_record(record: Mapping) -> str | None:
    """Return None if the record is usable, otherwise a short reason."""
    if record.get("Type") not in TYPE_MAP:
        return "Type must be L, M or H"
    for col in SENSOR_COLUMNS:
        value = record.get(col)
        try:
            value = float(value)
        except (TypeError, ValueError):
            return f"{col} is missing or not a number"
        if math.isnan(value) or math.isinf(value):
            return f"{col} is NaN or infinite"
    if float(record["Rotational speed [rpm]"]) <= 0 or float(record["Torque [Nm]"]) < 0:
        return "speed must be > 0 and torque >= 0"
    if float(record["Tool wear [min]"]) < 0:
        return "tool wear must be >= 0"
    return None


def limit_flags(record: Mapping) -> list[str]:
    """Which documented engineering limits the record is beyond. Explanation only: not a model input."""
    row = add_features(pd.DataFrame([record])).iloc[0]
    flags = []
    if row[POWER] < POWER_MIN_W or row[POWER] > POWER_MAX_W:
        flags.append("POWER_OUT_OF_RANGE")
    if row[DELTA_T] < LOW_DELTA_T_K and row["Rotational speed [rpm]"] < LOW_SPEED_RPM:
        flags.append("LOW_COOLING_AT_LOW_SPEED")
    if row[STRAIN] > STRAIN_LIMIT_MINNM[row["Type"]]:
        flags.append("OVERSTRAIN")
    if row["Tool wear [min]"] >= TOOL_WEAR_WINDOW_START_MIN:
        flags.append("TOOL_WEAR_IN_REPLACEMENT_WINDOW")
    return flags


class ToolChangeRule:
    """Opens one planned tool-change order per tool. A drop in wear means the tool was changed."""

    def __init__(self, limit_min: float = TOOL_CHANGE_AT_MIN):
        self.limit_min, self.last_wear, self.ordered = limit_min, None, False

    def check(self, wear_min: float) -> bool:
        if self.last_wear is not None and wear_min < self.last_wear:
            self.ordered = False
        self.last_wear = wear_min
        if wear_min >= self.limit_min and not self.ordered:
            self.ordered = True
            return True
        return False


class AlertEngine:
    def __init__(self, bundle: dict):
        self.model = bundle["model"]
        self.model.set_params(n_jobs=1)  # one record at a time: threads only add overhead
        self.features = bundle["features"]
        self.threshold = float(bundle["threshold"])
        self.warn_fraction = float(bundle["warn_fraction"])
        self.config_name = bundle["config_name"].replace("Modified", "Tuned")  # older saved models say "Modified"
        self.test_udi = list(bundle.get("test_udi", []))  # records used for the demo stream
        self.work_order_count = 0

    @classmethod
    def load(cls, path) -> "AlertEngine":
        return cls(joblib.load(path))

    def probability(self, record: Mapping) -> float:
        x = add_features(pd.DataFrame([dict(record)]))[self.features]
        return float(self.model.predict_proba(x)[0, 1])

    def level_for(self, prob: float) -> str:
        return classify_level(prob, self.threshold, self.warn_fraction)

    def process(self, record: Mapping, *, create_work_order: bool = True) -> dict:
        """Score one record and return everything the log needs."""
        reason = validate_record(record)
        if reason is not None:
            return {"probability": float("nan"), "level": "INVALID_INPUT",
                    "action": ACTIONS["INVALID_INPUT"], "limits": reason, "work_order_id": ""}
        prob = self.probability(record)
        level = self.level_for(prob)
        work_order = ""
        if level == "CRITICAL" and create_work_order:
            self.work_order_count += 1
            work_order = f"WO-{self.work_order_count:05d}"
        return {"probability": prob, "level": level, "action": ACTIONS[level],
                "limits": ";".join(limit_flags(record)), "work_order_id": work_order}

    def process_frame(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Score a table of records (batch upload). Rows that fail validation get INVALID_INPUT.
        No work orders are created here: batch scoring is for review, not for live control."""
        rows = []
        cols = ["Type", *SENSOR_COLUMNS]
        missing = [c for c in cols if c not in frame.columns]
        if missing:
            raise ValueError(f"Missing columns: {missing}")
        valid_idx, reasons = [], {}
        for i, rec in frame[cols].iterrows():
            r = validate_record(rec.to_dict())
            if r is None:
                valid_idx.append(i)
            else:
                reasons[i] = r
        probs = {}
        if valid_idx:
            x = add_features(frame.loc[valid_idx, cols].astype({c: float for c in SENSOR_COLUMNS}))[self.features]
            probs = dict(zip(valid_idx, self.model.predict_proba(x)[:, 1]))
        for i, rec in frame[cols].iterrows():
            if i in reasons:
                rows.append({"probability": float("nan"), "level": "INVALID_INPUT",
                             "action": ACTIONS["INVALID_INPUT"], "limits": reasons[i]})
            else:
                level = self.level_for(float(probs[i]))
                rows.append({"probability": float(probs[i]), "level": level, "action": ACTIONS[level],
                             "limits": ";".join(limit_flags(rec.to_dict()))})
        return pd.concat([frame.reset_index(drop=True), pd.DataFrame(rows)], axis=1)
