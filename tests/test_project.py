"""Run from the project folder:  python -m pytest -q"""
import math

import numpy as np
import pandas as pd
import pytest

from fyp_pdm.config import MODE_FLAGS, RESULTS_DIR, SENSOR_COLUMNS, TARGET
from fyp_pdm.data import data_quality_report, load_dataset, make_split
from fyp_pdm.evaluate import best_f1_threshold, bootstrap_ci, metrics, per_mode_recall
from fyp_pdm.features import FEATURE_SETS, FORBIDDEN, add_features, assert_no_leakage
from fyp_pdm.monitor import AlertEngine, classify_level, limit_flags, validate_record

MODEL = RESULTS_DIR / "model" / "final_model.joblib"


@pytest.fixture(scope="module")
def df():
    return add_features(load_dataset())


def test_dataset_facts(df):
    assert len(df) == 10_000
    assert int(df[TARGET].sum()) == 339
    assert df["Type"].value_counts().to_dict() == {"L": 6000, "M": 2997, "H": 1003}


def test_split_sizes_are_disjoint_and_stratified(df):
    y = df[TARGET].to_numpy()
    tr, va, te = make_split(y, 42)
    assert (len(tr), len(va), len(te)) == (6000, 2000, 2000)
    assert not (set(tr) & set(va)) and not (set(tr) & set(te)) and not (set(va) & set(te))
    assert (y[tr].sum(), y[va].sum(), y[te].sum()) == (203, 68, 68)


def test_leakage_guard_and_feature_sets():
    for cols in FEATURE_SETS.values():
        assert not (FORBIDDEN & set(cols))
        assert_no_leakage(cols)
    with pytest.raises(ValueError):
        assert_no_leakage(["Torque [Nm]", "TWF"])


def test_power_formula(df):
    row = df.iloc[0]  # UDI 1: 42.8 Nm at 1551 rpm
    assert math.isclose(row["power_W"], 42.8 * 1551 * 2 * math.pi / 60, rel_tol=1e-9)


def test_alert_levels_at_the_boundaries():
    assert classify_level(0.62, 0.62) == "CRITICAL"
    assert classify_level(0.619, 0.62) == "WARNING"
    assert classify_level(0.31, 0.62) == "WARNING"
    assert classify_level(0.309, 0.62) == "NORMAL"


def test_best_threshold_on_toy_data():
    y = np.array([0, 0, 0, 1, 1, 0, 1, 0])
    p = np.array([0.1, 0.2, 0.3, 0.9, 0.8, 0.45, 0.7, 0.05])
    thr = best_f1_threshold(y, p)
    assert metrics(y, p, thr)["f1"] == 1.0


def test_bootstrap_interval_brackets_the_estimate():
    rng = np.random.default_rng(0)
    y = (rng.random(500) < 0.1).astype(int)
    p = np.clip(y * 0.7 + rng.random(500) * 0.4, 0, 1)
    lo, hi = bootstrap_ci(y, p, 0.5)["f1"]
    assert lo <= metrics(y, p, 0.5)["f1"] <= hi


def test_per_mode_recall_counts_only_real_failures():
    frame = pd.DataFrame({TARGET: [1, 1, 0, 1], "TWF": [1, 0, 0, 0], "HDF": [0, 1, 0, 0],
                          "PWF": [0, 0, 0, 0], "OSF": [0, 0, 0, 0], "RNF": [0, 0, 1, 0]})
    res = per_mode_recall(frame, np.array([0.9, 0.1, 0.9, 0.1]), 0.5)
    assert res["RNF"]["events"] == 0          # RNF flag on a non-failure row is not an event
    assert res["TWF"] == {"events": 1, "caught": 1, "recall": 1.0}
    assert res["HDF"]["caught"] == 0 and res["no flag"]["events"] == 1


def test_record_validation():
    good = {"Type": "L", "Air temperature [K]": 298.0, "Process temperature [K]": 308.0,
            "Rotational speed [rpm]": 1500, "Torque [Nm]": 40.0, "Tool wear [min]": 10}
    assert validate_record(good) is None
    assert validate_record({**good, "Type": "X"}) is not None
    assert validate_record({**good, "Torque [Nm]": float("nan")}) is not None
    assert validate_record({**good, "Rotational speed [rpm]": 0}) is not None
    assert validate_record({k: v for k, v in good.items() if k != "Tool wear [min]"}) is not None


def test_documented_limit_flags():
    base = {"Type": "L", "Air temperature [K]": 298.0, "Process temperature [K]": 308.5,
            "Rotational speed [rpm]": 1500, "Torque [Nm]": 40.0, "Tool wear [min]": 10}
    assert limit_flags(base) == []
    assert "POWER_OUT_OF_RANGE" in limit_flags({**base, "Torque [Nm]": 70.0})     # 10,996 W
    assert "LOW_COOLING_AT_LOW_SPEED" in limit_flags({**base, "Process temperature [K]": 306.0,
                                                      "Rotational speed [rpm]": 1300})
    assert "OVERSTRAIN" in limit_flags({**base, "Torque [Nm]": 60.0, "Tool wear [min]": 200})  # 12,000 > 11,000 (L)


@pytest.mark.skipif(not MODEL.exists(), reason="run  python -m fyp_pdm.experiments  first")
def test_streaming_engine_equals_offline_batch(df):
    engine = AlertEngine.load(MODEL)
    rows = df[df["UDI"].isin(engine.test_udi)].head(150)
    batch = engine.model.predict_proba(rows[engine.features])[:, 1]
    for (_, row), p in zip(rows.iterrows(), batch):
        out = engine.process({c: row[c] for c in ["Type", "Air temperature [K]", "Process temperature [K]",
                                                  "Rotational speed [rpm]", "Torque [Nm]", "Tool wear [min]"]})
        assert out["probability"] == pytest.approx(p, abs=1e-12)
        assert out["level"] == engine.level_for(p)


@pytest.mark.skipif(not MODEL.exists(), reason="run  python -m fyp_pdm.experiments  first")
def test_invalid_record_never_creates_work_order():
    engine = AlertEngine.load(MODEL)
    out = engine.process({"Type": "L", "Air temperature [K]": float("nan")})
    assert out["level"] == "INVALID_INPUT" and out["work_order_id"] == ""
    assert engine.work_order_count == 0


def test_batch_scoring_matches_single_records(df):
    import joblib
    from fyp_pdm.config import RESULTS_DIR
    from fyp_pdm.monitor import AlertEngine
    path = RESULTS_DIR / "model" / "final_model.joblib"
    if not path.exists():
        pytest.skip("model not trained")
    eng = AlertEngine.load(path)
    sample = df.sample(30, random_state=0)[["Type", *SENSOR_COLUMNS]].reset_index(drop=True)
    sample.loc[0, "Torque [Nm]"] = float("nan")          # one invalid row
    out = eng.process_frame(sample)
    assert out.loc[0, "level"] == "INVALID_INPUT"
    for i in range(1, 6):
        single = eng.process(sample.loc[i].to_dict(), create_work_order=False)
        assert abs(single["probability"] - out.loc[i, "probability"]) < 1e-12
        assert single["level"] == out.loc[i, "level"]
