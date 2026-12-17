"""Machine Failure Prediction Using a Tuned Random Forest - deployed monitoring application (FYP2).

Run from the project folder:   streamlit run app/streamlit_app.py      (Windows: double-click run_app.bat)

Tabs: Live monitor (simulated sensor stream with alerts and work orders), Check one machine,
Batch prediction (upload a CSV of records), Maintenance log (open / close work orders),
Model performance, Real-machine validation (MetroPT-3), About. Alerts and work orders are saved in results/deployment/ so they survive a
restart. Nothing here controls real equipment: the STOP command and the work orders are simulated.
"""
import json
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import joblib
import pandas as pd
import sklearn
import streamlit as st

from fyp_pdm.config import DATA_PATH, SENSOR_COLUMNS, TARGET
from fyp_pdm.data import load_dataset
from fyp_pdm.features import add_features
from fyp_pdm.monitor import AlertEngine

MODEL_DIR = ROOT / "results" / "model"
DEPLOY_DIR = ROOT / "results" / "deployment"
ALERT_LOG = DEPLOY_DIR / "alert_log.csv"
ORDERS = DEPLOY_DIR / "work_orders.csv"
FIG = ROOT / "results" / "figures"
SIM_START = datetime(2026, 1, 1)
INPUT_COLS = ["Type", *SENSOR_COLUMNS]

st.set_page_config(page_title="Machine Failure Prediction - Tuned Random Forest", page_icon="⚙️", layout="wide")


def pick_model() -> Path | None:
    """Prefer a model trained with the same scikit-learn version as this app (no pickle mismatch)."""
    for name in ("deploy_model.joblib", "final_model.joblib"):
        p = MODEL_DIR / name
        if p.exists():
            v = joblib.load(p).get("sklearn_version")
            if v in (None, sklearn.__version__) or name == "final_model.joblib":
                return p
    return None


@st.cache_resource
def get_engine(path: str):
    bundle = joblib.load(path)
    return AlertEngine(bundle), bundle


@st.cache_data
def get_data():
    return load_dataset(DATA_PATH)


def styled(df: pd.DataFrame, fmt: dict):
    """Colour the alert level column (falls back to a plain table if jinja2 is missing)."""
    try:
        return df.style.format(fmt).map(level_style, subset=["level"])
    except (AttributeError, ImportError):
        return df


def level_style(value):
    return {"CRITICAL": "background-color:#fbebeb; color:#8a1c1c; font-weight:600",
            "WARNING": "background-color:#f9eeda; color:#7a4b00; font-weight:600",
            "INVALID_INPUT": "background-color:#efedff"}.get(value, "")


def load_csv(path: Path) -> pd.DataFrame:
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame()
    return pd.read_csv(path)


def append_csv(path: Path, rows: list[dict]):
    if rows:
        DEPLOY_DIR.mkdir(parents=True, exist_ok=True)
        fresh = not path.exists() or path.stat().st_size == 0
        pd.DataFrame(rows).to_csv(path, mode="a", header=fresh, index=False)


model_path = pick_model()
if model_path is None:
    st.error("No trained model found. Double-click run_training_live.bat (or run python -m fyp_pdm.live_train) first.")
    st.stop()
engine, bundle = get_engine(str(model_path))
data = get_data()
stream = data[data["UDI"].isin(engine.test_udi)].sort_values("UDI").reset_index(drop=True)

# ---------------------------------------------------------------- sidebar: system status
with st.sidebar:
    st.header("System status")
    st.success("Model loaded")
    st.write(f"**Model:** {engine.config_name}")
    st.write(f"**File:** `{model_path.name}`")
    st.write(f"**Trained with:** scikit-learn {bundle.get('sklearn_version', '?')}"
             + (f" on {bundle['trained_on']}" if bundle.get("trained_on") else ""))
    st.write(f"**Settings:** {bundle.get('params', {})}")
    st.write(f"**Alert thresholds:** WARNING ≥ {engine.threshold * engine.warn_fraction:.3f}, "
             f"CRITICAL ≥ {engine.threshold:.3f}")
    n_orders = len(load_csv(ORDERS))
    st.metric("Work orders on record", n_orders)
    st.caption("Data: AI4I 2020 (synthetic). STOP commands and work orders are simulated.")

ss = st.session_state
if "idx" not in ss:
    ss.idx, ss.log = 0, []
    prev = load_csv(ORDERS)
    engine.work_order_count = len(prev)


def step(n: int):
    """Process the next n records exactly as a live feed would, and save alerts + work orders."""
    new_alerts, new_orders = [], []
    for _ in range(n):
        if ss.idx >= len(stream):
            break
        row = stream.iloc[ss.idx]
        record = {c: row[c] for c in INPUT_COLS}
        t0 = time.perf_counter()
        result = engine.process(record)
        ms = (time.perf_counter() - t0) * 1000
        when = (SIM_START + timedelta(minutes=ss.idx)).strftime("%Y-%m-%d %H:%M")
        entry = {"time (simulated)": when, "UDI": int(row["UDI"]), "Type": row["Type"],
                 "probability": round(result["probability"], 3), "level": result["level"],
                 "action": result["action"], "limits flagged": result["limits"], "ms": round(ms, 1),
                 "actual (demo only)": int(row[TARGET])}
        ss.log.append(entry)
        if result["level"] != "NORMAL":
            new_alerts.append({**entry, "logged_at": datetime.now().isoformat(timespec="seconds")})
        if result["work_order_id"]:
            new_orders.append({"work order": result["work_order_id"], "time (simulated)": when,
                               "UDI": int(row["UDI"]), "probability": round(result["probability"], 3),
                               "suspected causes": result["limits"] or "none flagged", "status": "OPEN",
                               "closed_at": "", "note": ""})
        ss.idx += 1
    append_csv(ALERT_LOG, new_alerts)
    append_csv(ORDERS, new_orders)


def render(show_actual: bool):
    log = pd.DataFrame(ss.log)
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Records processed", f"{ss.idx:,} / {len(stream):,}")
    c2.metric("NORMAL", int((log["level"] == "NORMAL").sum()) if len(log) else 0)
    c3.metric("WARNING", int((log["level"] == "WARNING").sum()) if len(log) else 0)
    c4.metric("CRITICAL", int((log["level"] == "CRITICAL").sum()) if len(log) else 0)
    c5.metric("Median time / record", f"{log['ms'].median():.1f} ms" if len(log) else "–")
    if not len(log):
        st.info("Press 'Process next batch' or 'Auto-play' to start the simulated sensor stream.")
        return
    st.progress(ss.idx / len(stream))
    st.line_chart(log.set_index("time (simulated)")[["probability"]].tail(300), height=180)
    cols = [c for c in log.columns if show_actual or c != "actual (demo only)"]
    left, right = st.columns(2)
    left.subheader("Latest records")
    left.dataframe(styled(log[cols].tail(10).iloc[::-1], {"probability": "{:.3f}", "ms": "{:.1f}"}), hide_index=True)
    alerts = log[log["level"].isin(["WARNING", "CRITICAL"])]
    right.subheader(f"Alert feed ({len(alerts)})")
    right.dataframe(styled(alerts[cols].tail(10).iloc[::-1], {"probability": "{:.3f}", "ms": "{:.1f}"}), hide_index=True)


st.title("⚙️ Machine Failure Prediction")
st.caption("Tuned Random Forest for Automated Predictive Maintenance · FYP, Faculty of Electrical Engineering, UTM")
tabs = st.tabs(["Live monitor", "Check one machine", "Batch prediction", "Maintenance log", "Model performance",
                "Real-machine validation", "About"])

# ---------------------------------------------------------------- live monitor
with tabs[0]:
    st.subheader("Live monitor (simulated sensor stream of 2,000 held-out records)")
    b1, b2, b3, b4 = st.columns([1, 1, 1, 2])
    batch = b4.slider("Records per tick", 1, 100, 20)
    delay = b4.slider("Wait between ticks in auto-play (s)", 0.0, 1.0, 0.1)
    show_actual = b4.checkbox("Show actual label (demo only: a real plant would not have it)", value=False)
    go = b1.button("Process next batch", type="primary")
    auto = b2.button("Auto-play to the end")
    if b3.button("Restart stream"):
        ss.idx, ss.log = 0, []
        st.rerun()
    holder = st.empty()
    if go:
        step(batch)
    if auto:
        while ss.idx < len(stream):
            step(batch)
            with holder.container():
                render(show_actual)
            time.sleep(delay)
    with holder.container():
        render(show_actual)

# ---------------------------------------------------------------- one machine
with tabs[1]:
    st.subheader("Check one machine")
    presets = {"Normal record (UDI 2)": 2, "Low cooling at low speed (UDI 4139)": 4139,
               "Power out of range (UDI 5335)": 5335, "Overstrain (UDI 5400)": 5400}
    choice = st.selectbox("Start from an example", list(presets))
    ex = data[data["UDI"] == presets[choice]].iloc[0]
    with st.form("one"):
        a, b = st.columns(2)
        type_ = a.selectbox("Product type", ["L", "M", "H"], index=["L", "M", "H"].index(ex["Type"]))
        air = a.number_input("Air temperature [K]", value=float(ex["Air temperature [K]"]), step=0.1)
        proc = a.number_input("Process temperature [K]", value=float(ex["Process temperature [K]"]), step=0.1)
        speed = b.number_input("Rotational speed [rpm]", value=float(ex["Rotational speed [rpm]"]), step=1.0)
        torque = b.number_input("Torque [Nm]", value=float(ex["Torque [Nm]"]), step=0.1)
        wear = b.number_input("Tool wear [min]", value=float(ex["Tool wear [min]"]), step=1.0)
        submitted = st.form_submit_button("Check", type="primary")
    if submitted:
        rec = {"Type": type_, "Air temperature [K]": air, "Process temperature [K]": proc,
               "Rotational speed [rpm]": speed, "Torque [Nm]": torque, "Tool wear [min]": wear}
        res = engine.process(rec, create_work_order=False)
        msg = f"{res['level']}: failure probability {res['probability']:.3f}. Action: {res['action']}"
        {"NORMAL": st.success, "WARNING": st.warning, "CRITICAL": st.error,
         "INVALID_INPUT": st.error}[res["level"]](msg)
        if res["level"] != "INVALID_INPUT":
            st.progress(min(res["probability"], 1.0), text=f"Failure probability {res['probability']:.1%} "
                        f"(CRITICAL at {engine.threshold:.1%})")
            feats = add_features(pd.DataFrame([rec])).iloc[0]
            st.write(f"**Derived values:** power {feats['power_W']:,.0f} W, temperature difference "
                     f"{feats['temp_diff_K']:.1f} K, tool strain {feats['strain_minNm']:,.0f} min·Nm")
        st.write("**Documented limits exceeded:** " + (res["limits"] or "none"))

# ---------------------------------------------------------------- batch prediction
with tabs[2]:
    st.subheader("Batch prediction")
    st.write("Upload a CSV with the columns " + ", ".join(f"`{c}`" for c in INPUT_COLS)
             + ". Every row is checked, scored and given an alert level. No work orders are created here.")
    up = st.file_uploader("CSV file", type="csv")
    use_sample = st.button("Or try 200 sample records")
    frame = None
    if up is not None:
        frame = pd.read_csv(up)
    elif use_sample:
        frame = data.sample(200, random_state=7)[["UDI", *INPUT_COLS]]
    if frame is not None:
        try:
            out = engine.process_frame(frame)
        except ValueError as e:
            st.error(str(e))
        else:
            counts = out["level"].value_counts()
            k = st.columns(4)
            for col, lvl in zip(k, ["NORMAL", "WARNING", "CRITICAL", "INVALID_INPUT"]):
                col.metric(lvl, int(counts.get(lvl, 0)))
            st.dataframe(styled(out.sort_values("probability", ascending=False), {"probability": "{:.3f}"}), hide_index=True)
            st.download_button("Download results (CSV)", out.to_csv(index=False), "batch_predictions.csv")

# ---------------------------------------------------------------- maintenance log
with tabs[3]:
    st.subheader("Maintenance log")
    orders = load_csv(ORDERS)
    if orders.empty:
        st.info("No work orders yet. CRITICAL alerts in the live monitor create them.")
    else:
        for c in ("note", "closed_at"):
            orders[c] = orders[c].astype(object).where(orders[c].notna(), "").astype(str)
        o1, o2 = st.columns(2)
        o1.metric("Open", int((orders["status"] == "OPEN").sum()))
        o2.metric("Closed", int((orders["status"] == "CLOSED").sum()))
        open_ids = orders.loc[orders["status"] == "OPEN", "work order"].tolist()
        if open_ids:
            with st.form("close"):
                wo = st.selectbox("Work order to close", open_ids)
                note = st.text_input("Technician note", "Inspected and serviced")
                if st.form_submit_button("Mark as closed"):
                    m = orders["work order"] == wo
                    orders.loc[m, ["status", "closed_at", "note"]] = ["CLOSED", datetime.now().isoformat(timespec="minutes"), note]
                    orders.to_csv(ORDERS, index=False)
                    st.rerun()
        st.dataframe(orders.iloc[::-1], hide_index=True)
        st.download_button("Download maintenance log (CSV)", orders.to_csv(index=False), "maintenance_log.csv")
        if st.button("Clear all work orders and alerts (start fresh)"):
            for p in (ORDERS, ALERT_LOG):
                p.unlink(missing_ok=True)
            engine.work_order_count = 0
            st.rerun()

# ---------------------------------------------------------------- model performance
with tabs[4]:
    st.subheader("Model performance")
    hp = ROOT / "results" / "tables" / "modified_rf_headline.json"
    if hp.exists():
        h = json.loads(hp.read_text())["test_seed42"]
        m = st.columns(4)
        m[0].metric("F1 (failure class)", f"{h['f1']:.3f}")
        m[1].metric("Precision", f"{h['precision']:.3f}")
        m[2].metric("Recall", f"{h['recall']:.3f}")
        m[3].metric("PR-AUC", f"{h['pr_auc']:.3f}")
        st.caption(f"Main test split (2,000 records): {h['tp']} of {h['tp'] + h['fn']} failures caught, {h['fp']} false alarms.")
    frob = ROOT / "results" / "fair_robust" / "robust_summary.csv"
    rob = ROOT / "results" / "robustness" / "summary.csv"
    if frob.exists():
        st.markdown("**Robustness: the same 20 stratified splits, equal tuning budget (mean ± SD)**")
        r = pd.read_csv(frob)
        names = {"Random Forest": "Tuned Random Forest, 9 inputs (deployed method)", "Decision tree": "Tuned decision tree, 9 inputs",
                 "Gradient boosting": "Tuned gradient boosting, 9 inputs", "Standard RF": "Standard RF (defaults, 6 raw inputs)"}
        show = pd.DataFrame({"Model": r["method"].map(names),
                             "F1": [f"{a:.3f} ± {b:.3f}" for a, b in zip(r.f1_mean, r.f1_std)],
                             "Precision": r.precision_mean.round(3), "Recall": r.recall_mean.round(3),
                             "PR-AUC": r.pr_auc_mean.round(3), "False alarms (20 test sets)": r.fp_total.astype(int)})
        st.dataframe(show, hide_index=True)
        st.caption("Every tuned model had the same 36-setting grid, 5-fold cross-validation scored by PR-AUC and a "
                   "threshold chosen on validation data. The test set of each split was used once.")
    elif rob.exists():
        st.markdown("**Robustness: 20 random splits (mean ± SD)**")
        r = pd.read_csv(rob)
        names = {"modified_rf": "Tuned RF, engineered inputs", "histgb_fe": "HistGB + features", "xgboost_fe": "XGBoost + features",
                 "rf_tuned_raw": "Tuned RF, raw inputs", "standard_rf": "Standard RF"}
        show = pd.DataFrame({"Model": r["model"].map(names),
                             "F1": [f"{a:.3f} ± {b:.3f}" for a, b in zip(r.f1_mean, r.f1_std)],
                             "Precision": r.precision_mean.round(3), "Recall": r.recall_mean.round(3),
                             "PR-AUC": r.pr_auc_mean.round(3), "Accuracy": r.accuracy_mean.round(3)})
        st.dataframe(show, hide_index=True)
    figs = [("fig11_robustness_f1.png", "F1 over 20 splits"), ("p08_confusion_matrix.png", "Confusion matrix"),
            ("p09_recall_by_mode.png", "Recall by failure type"), ("p07_pr_curves.png", "Precision-recall curves"),
            ("p10_importance.png", "Feature importance"), ("p06_modified_rf_steps.png", "Effect of each tuning step")]
    fair_fig = ROOT / "results" / "fair_robust" / "figures" / "robust_f1_20splits.png"
    paths = [(FIG / f, cap) for f, cap in figs if (FIG / f).exists()]
    if fair_fig.exists():
        paths = [(fair_fig, "F1 over 20 splits, equal tuning budget")] + [x for x in paths if x[0].name != "fig11_robustness_f1.png"]
    cols = st.columns(2)
    for i, (f, cap) in enumerate(paths):
        cols[i % 2].image(str(f), caption=cap)

# ---------------------------------------------------------------- real machine (MetroPT-3)
with tabs[5]:
    st.subheader("Real-machine validation: MetroPT-3 metro train air compressor")
    st.write("The same three tuning steps were tested on real sensor data from the air production unit of a "
             "Metro do Porto train (MetroPT-3, UCI dataset 791, Feb-Sep 2020, 1.5 million readings). The four "
             "air-leak failures come from the operator's maintenance reports. Each failure is tested once, with the "
             "model trained on the other three (leave-one-failure-out, chronological). The train's own low-pressure "
             "alarm (LPS) is not an input, so the first model alarm can be compared with it.")
    rd = ROOT / "results" / "realdata"
    if (rd / "summary.csv").exists():
        names = {"rf_tuned_raw": "Tuned RF, raw inputs", "modified_rf": "Tuned RF, engineered inputs",
                 "histgb_fe": "HistGB, engineered inputs", "standard_rf": "Standard RF"}
        r = pd.read_csv(rd / "summary.csv")
        st.markdown("**Results over the four failures (10-minute windows)**")
        st.dataframe(pd.DataFrame({"Model": r["model"].map(names),
                                   "Failures detected (of 4)": r["detected"].astype(int),
                                   "False alarms per week": r["false_alarms_per_week"].round(2),
                                   "Window F1 (pooled)": r["pooled_f1"].round(3),
                                   "Window precision": r["pooled_precision"].round(3),
                                   "Window recall": r["pooled_recall"].round(3),
                                   "PR-AUC (mean)": r["pr_auc_fold_mean"].round(3)}), hide_index=True)
        ev = pd.read_csv(rd / "events.csv")
        pick = st.selectbox("Show the alarm timing of", list(names.values()), index=0)
        key = {v: k for k, v in names.items()}[pick]
        e = ev[ev["model"] == key][["failure", "detected", "first_alarm", "minutes_after_reported_start",
                                    "first_lps", "minutes_before_lps", "false_alarm_episodes", "test_days"]]
        st.dataframe(e, hide_index=True)
    tl = FIG / "fig12_realdata_timeline_tuned.png"
    if not tl.exists():
        tl = FIG / "fig12_realdata_timeline.png"
    if tl.exists():
        st.image(str(tl),
                 caption="Failure probability around each reported failure (dashed lines: alarm thresholds)")
    st.caption("Real data is much harder than AI4I 2020: the failure intervals are rounded to whole hours and only "
               "four failures exist, so these results vary a lot between failures.")

# ---------------------------------------------------------------- about
with tabs[6]:
    st.subheader("About this system")
    st.markdown(f"""
**Model:** {engine.config_name}: a standard Random Forest tuned in three steps (the algorithm itself is unchanged): three engineered physical
inputs (power, temperature difference, tool strain), grid-search tuning scored by PR-AUC, and an alarm
threshold chosen on validation data. Trained on 6,000 records of the synthetic AI4I 2020 dataset.

**Alert levels:** probability < {engine.threshold * engine.warn_fraction:.2f} NORMAL; from {engine.threshold * engine.warn_fraction:.2f} WARNING
(schedule an inspection); from {engine.threshold:.2f} CRITICAL (simulated stop command and a work order).

**Saved records:** alerts in `results/deployment/alert_log.csv`, work orders in `results/deployment/work_orders.csv`.

**Limits:** AI4I 2020 is synthetic. On the real MetroPT-3 compressor data (Real-machine validation tab), tuning
and the validation-chosen threshold carried over (the tuned Random Forest detected all four air leaks), but the
engineered inputs did not, so they must be redesigned for each machine. Tool-wear and random failures are rarely
predictable from the AI4I 2020 inputs.

Muhammad Danial Nabil bin Zahid (A23KE0445) · Supervisor: Dr Nurul Aqilla Khamis · Universiti Teknologi Malaysia
""")
