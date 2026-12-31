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
AVERAGE = RESULTS_DIR / "model" / "ensemble_model.joblib"     # the model used by the app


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


def test_explanation_adds_up_to_the_probability(df):
    from fyp_pdm.explain import contributions
    eng = AlertEngine.load(MODEL)
    for udi in (2, 78, 4139, 5335, 5400):
        x = df.loc[df["UDI"] == udi, eng.features]
        base, c = contributions(eng.model, x)
        assert base + c.sum() == pytest.approx(eng.model.predict_proba(x)[0, 1], abs=1e-9)


def test_tool_change_rule_orders_once_per_tool():
    from fyp_pdm.monitor import ToolChangeRule
    rule = ToolChangeRule(195)
    assert [rule.check(w) for w in (190, 195, 200, 3, 100, 194, 199, 205)] == [
        False, True, False, False, False, False, True, False]


def test_tool_change_limit_prevents_every_recorded_wear_failure(df):
    from fyp_pdm.config import TOOL_CHANGE_AT_MIN
    from fyp_pdm.tool_wear_rule import study
    t = study(df).set_index("limit_min")
    assert t.loc[TOOL_CHANGE_AT_MIN, "twf_prevented"] == t.loc[TOOL_CHANGE_AT_MIN, "twf_total"] == 46


def test_cost_threshold_moves_with_the_cost_of_a_missed_failure():
    from fyp_pdm.cost_study import best_cost_threshold
    y = np.array([0, 0, 0, 0, 1, 0, 1, 1]); p = np.array([0.05, 0.1, 0.2, 0.3, 0.35, 0.6, 0.8, 0.9])
    assert 0.6 < best_cost_threshold(y, p, 0.5) < 0.8      # a miss is cheap: avoid the false alarm at 0.6
    assert 0.3 < best_cost_threshold(y, p, 10) < 0.35      # a miss is expensive: catch the failure at 0.35


def test_documented_rules_match_the_failure_flags(df):
    from fyp_pdm.data_study import audit
    a = audit(df)
    assert set(a["rule_vs_flag_mismatches"].values()) == {0}
    assert (a["failures_explained_by_rules"], a["rule_false_alarms"]) == (287, 0)


@pytest.mark.skipif(not MODEL.exists(), reason="model not trained")
def test_saved_model_reproduces_the_report(df):
    eng = AlertEngine.load(MODEL); y = df[TARGET].to_numpy(); te = make_split(y, 42)[2]
    assert sorted(df.loc[te, "UDI"]) == sorted(eng.test_udi)
    m = metrics(y[te], eng.model.predict_proba(df.loc[te, eng.features])[:, 1], eng.threshold)
    assert (m["tp"], m["fn"], m["fp"]) == (58, 10, 2)


def test_app_streams_records_and_opens_orders(monkeypatch):
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest
    monkeypatch.setenv("FYP_PRIVATE_LOG", "1")             # never touch a saved work-order log
    at = AppTest.from_file(str(RESULTS_DIR.parent / "app" / "streamlit_app.py"), default_timeout=120)
    at.run()
    assert not at.exception and len(at.tabs) == 8
    assert any("Average of three" in x.value for x in at.success)      # the app loaded the three-model version
    next(b for b in at.button if b.label == "Process next batch").click().run()
    assert not at.exception
    assert next(m for m in at.metric if m.label == "Records of 2,000").value == "50"


def test_app_drops_an_old_module_after_an_online_update(monkeypatch):
    """The online server once kept the old explain.py in memory after an update, and most tabs showed an error."""
    pytest.importorskip("streamlit")
    import fyp_pdm
    import fyp_pdm.explain as explain
    from streamlit.testing.v1 import AppTest

    def old_explain_table(model, x):
        return model.estimators_                           # the old code knew a single forest only
    monkeypatch.setenv("FYP_PRIVATE_LOG", "1")
    monkeypatch.setattr(explain, "explain_table", old_explain_table)
    monkeypatch.setattr(fyp_pdm, "loaded_version", "before the update", raising=False)
    at = AppTest.from_file(str(RESULTS_DIR.parent / "app" / "streamlit_app.py"), default_timeout=120)
    at.run()
    assert not at.exception and len(at.tabs) == 8


def test_average_is_the_mean_of_its_three_models(df):
    eng = AlertEngine.load(AVERAGE); x = df.loc[:40, eng.features]
    each = eng.model.member_probabilities(x)
    assert each.shape == (41, 3)
    assert np.allclose(eng.model.predict_proba(x)[:, 1], each.mean(axis=1))


def test_average_uses_one_thread_even_on_a_server_with_many(df, monkeypatch):
    """Online, one thread per core of the whole server made one record take 1.8 s instead of about 10 ms."""
    from threadpoolctl import threadpool_info, threadpool_limits
    eng = AlertEngine.load(AVERAGE); boost = eng.model.models[2]; seen = []

    def spy(X, original=type(boost).predict_proba):
        seen.extend(i["num_threads"] for i in threadpool_info() if i["user_api"] == "openmp")
        return original(boost, X)
    monkeypatch.setattr(boost, "predict_proba", spy, raising=False)
    with threadpool_limits(limits=16, user_api="openmp"):
        eng.model.predict_proba(df.loc[[0], eng.features]); eng.model.predict_proba(df.loc[:9, eng.features])
    assert seen and set(seen) == {1}


def test_average_alarm_level_comes_from_training_records_only(df):
    import joblib
    b = joblib.load(AVERAGE)
    y = df[TARGET].to_numpy(); tr, va, te = make_split(y, 42)
    pool = np.sort(np.r_[tr, va])
    assert sorted(df.loc[te, "UDI"]) == sorted(b["test_udi"])
    assert (b["oof_y"] == y[pool]).all() and len(b["oof_p"]) == 8000
    assert b["threshold"] == best_f1_threshold(b["oof_y"], b["oof_p"])


def test_saved_average_reproduces_the_report(df):
    eng = AlertEngine.load(AVERAGE); y = df[TARGET].to_numpy(); te = make_split(y, 42)[2]
    m = metrics(y[te], eng.model.predict_proba(df.loc[te, eng.features])[:, 1], eng.threshold)
    assert (m["tp"], m["fn"], m["fp"]) == (57, 11, 0)


def test_average_explanation_adds_up_and_stream_equals_batch(df):
    from fyp_pdm.explain import contributions
    eng = AlertEngine.load(AVERAGE)
    for udi in (2, 78, 4139, 5335, 5400):
        row = df.loc[df["UDI"] == udi]; x = row[eng.features]
        p = eng.model.predict_proba(x)[0, 1]
        base, c = contributions(eng.model, x)
        assert base + c.sum() == pytest.approx(p, abs=1e-9)
        out = eng.process({k: row.iloc[0][k] for k in ["Type", *SENSOR_COLUMNS]})
        assert out["probability"] == pytest.approx(p, abs=1e-12) and out["level"] == eng.level_for(p)
