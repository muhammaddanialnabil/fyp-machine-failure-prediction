"""Load, validate and split the AI4I 2020 dataset."""
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from .config import (DATA_PATH, MODE_FLAGS, N_TRAIN, N_VAL, SENSOR_COLUMNS, TARGET)

REQUIRED_COLUMNS = ["UDI", "Product ID", "Type", *SENSOR_COLUMNS, TARGET, *MODE_FLAGS]


def file_sha256(path: Path = DATA_PATH) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_dataset(path: Path = DATA_PATH) -> pd.DataFrame:
    """Read the CSV and stop with a clear message if it is not the expected file."""
    df = pd.read_csv(path, encoding="utf-8-sig")  # the UCI file starts with a BOM
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Dataset is missing columns: {missing}")
    if len(df) != 10_000:
        raise ValueError(f"Expected 10,000 rows but found {len(df):,}")
    if df[REQUIRED_COLUMNS].isna().any().any():
        raise ValueError("Dataset contains missing values")
    if not set(df["Type"].unique()) <= {"L", "M", "H"}:
        raise ValueError("Unexpected product Type values")
    if not set(df[TARGET].unique()) <= {0, 1}:
        raise ValueError("Target must be 0/1")
    return df.sort_values("UDI").reset_index(drop=True)


def data_quality_report(df: pd.DataFrame) -> dict:
    """Facts for Chapter 3: sizes, class balance, failure modes and known data quirks."""
    any_mode = df[MODE_FLAGS].sum(axis=1) > 0
    return {
        "rows": int(len(df)),
        "failures": int(df[TARGET].sum()),
        "failure_rate_percent": round(100 * float(df[TARGET].mean()), 2),
        "type_counts": df["Type"].value_counts().to_dict(),
        "failure_rate_by_type_percent": {
            t: round(100 * float(g[TARGET].mean()), 2) for t, g in df.groupby("Type")},
        "mode_counts": {m: int(df[m].sum()) for m in MODE_FLAGS},
        "rows_with_more_than_one_mode": int((df[MODE_FLAGS].sum(axis=1) > 1).sum()),
        "failure_without_any_mode_flag": int(((df[TARGET] == 1) & ~any_mode).sum()),
        "mode_flag_but_no_failure": int(((df[TARGET] == 0) & any_mode).sum()),
        "mode_flag_but_no_failure_by_mode": {
            m: int(((df[TARGET] == 0) & (df[m] == 1)).sum()) for m in MODE_FLAGS},
        "failures_by_mode_with_label_1": {
            m: int(((df[TARGET] == 1) & (df[m] == 1)).sum()) for m in MODE_FLAGS},
        "duplicate_rows": int(df.duplicated(subset=["UDI"]).sum()),
        "sensor_ranges": {c: [float(df[c].min()), float(df[c].max())] for c in SENSOR_COLUMNS},
        "sha256": file_sha256(),
    }


def make_split(y: np.ndarray, seed: int):
    """Stratified 6,000 / 2,000 / 2,000 split. Returns index arrays (train, val, test)."""
    idx = np.arange(len(y))
    train, rest = train_test_split(idx, train_size=N_TRAIN, stratify=y, random_state=seed)
    val, test = train_test_split(rest, train_size=N_VAL, stratify=y[rest], random_state=seed)
    return train, val, test
