"""Feature construction. The three 'physics' features follow Su and Tseng (P1), Eq. 1-3."""
import numpy as np
import pandas as pd

from .config import ID_COLUMNS, MODE_FLAGS, SENSOR_COLUMNS, TARGET

TYPE_MAP = {"L": 0, "M": 1, "H": 2}  # low / medium / high quality variant

# Names of the engineered columns.
POWER = "power_W"            # torque x angular speed, in watts            (P1 Eq. 2, in W not kW)
DELTA_T = "temp_diff_K"      # process temperature - air temperature        (P1 Eq. 1)
STRAIN = "strain_minNm"      # tool wear x torque                           (P1 Eq. 3)

RAW_FEATURES = ["type_code", *SENSOR_COLUMNS]
PHYSICS_FEATURES = [*RAW_FEATURES, POWER, DELTA_T, STRAIN]

FEATURE_SETS = {
    "raw": RAW_FEATURES,
    "physics": PHYSICS_FEATURES,
    "raw+power": [*RAW_FEATURES, POWER],
    "raw+dT": [*RAW_FEATURES, DELTA_T],
    "raw+strain": [*RAW_FEATURES, STRAIN],
}

# Columns that must never reach the model (they contain or reveal the answer).
FORBIDDEN = set(MODE_FLAGS) | {TARGET} | set(ID_COLUMNS)


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of df with type_code and the three physics features added."""
    out = df.copy()
    out["type_code"] = out["Type"].map(TYPE_MAP)
    speed = out["Rotational speed [rpm]"]
    torque = out["Torque [Nm]"]
    out[POWER] = torque * speed * 2.0 * np.pi / 60.0
    out[DELTA_T] = out["Process temperature [K]"] - out["Air temperature [K]"]
    out[STRAIN] = out["Tool wear [min]"] * torque
    return out


def assert_no_leakage(columns) -> None:
    """Stop the program if any column that reveals the answer is used as an input."""
    bad = FORBIDDEN & set(columns)
    if bad:
        raise ValueError(f"Leakage: these columns must not be model inputs: {sorted(bad)}")
