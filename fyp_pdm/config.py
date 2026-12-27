"""All fixed settings in one place, so every number in the report can be traced to here."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "ai4i2020.csv"
RESULTS_DIR = ROOT / "results"

# Random seeds. SEED is the main split; the other seeds repeat the whole experiment on
# different random splits so we can report mean +- standard deviation.
SEED = 42
SPLIT_SEEDS = (42, 1, 2, 3, 4)

# Stratified split sizes (out of 10,000 rows): 60 % train / 20 % validation / 20 % test.
N_TRAIN, N_VAL, N_TEST = 6000, 2000, 2000

# Random Forest settings for the earlier feature study (experiments.py) only. The final model uses
# the grid-searched settings in train_modified_rf.py / laptop_run.py.
RF_PARAMS = dict(n_estimators=200, max_depth=None, random_state=SEED)

TARGET = "Machine failure"
MODE_FLAGS = ["TWF", "HDF", "PWF", "OSF", "RNF"]  # which failure mode happened: NEVER a model input
ID_COLUMNS = ["UDI", "Product ID"]                # identifiers: NEVER a model input
SENSOR_COLUMNS = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]

# Alert levels: p >= threshold -> CRITICAL; p >= WARN_FRACTION * threshold -> WARNING.
WARN_FRACTION = 0.5

# Engineering limits written in the AI4I 2020 dataset documentation (Matzka, UCI repository).
# They describe how the synthetic data was generated, not real machine standards.
POWER_MIN_W = 3500.0
POWER_MAX_W = 9000.0
LOW_DELTA_T_K = 8.6
LOW_SPEED_RPM = 1380.0
STRAIN_LIMIT_MINNM = {"L": 11000.0, "M": 12000.0, "H": 13000.0}
TOOL_WEAR_WINDOW_START_MIN = 200.0
# Planned tool change: one process step (at most 5 min of wear) before the replacement window opens.
TOOL_CHANGE_AT_MIN = 195.0
