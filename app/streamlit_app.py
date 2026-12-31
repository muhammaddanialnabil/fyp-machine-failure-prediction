"""Machine Failure Prediction Using a Tuned Random Forest and Model Averaging - deployed monitoring application (FYP2).

Run from the project folder:   streamlit run app/streamlit_app.py      (Windows: double-click run_app.bat)

On the laptop, alerts and work orders are saved in results/deployment/ and survive a restart. Online, every
visitor gets a private, empty log instead, so one visitor never sees or changes another visitor's orders.
Nothing here controls real equipment: the STOP command and the work orders are simulated.
"""
import json
import os
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")      # one record at a time: extra threads only slow the boosting model down
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def forget_old_modules() -> None:
    """After an online update the running server can keep an old copy of a project file in memory while the page
    already uses the new one. When any file of fyp_pdm has changed, drop the old copies so they are imported again."""
    version = tuple(sorted((f.name, f.stat().st_mtime_ns, f.stat().st_size) for f in (ROOT / "fyp_pdm").glob("*.py")))
    if getattr(sys.modules.get("fyp_pdm"), "loaded_version", None) != version:
        for name in [n for n in list(sys.modules) if n == "fyp_pdm" or n.startswith("fyp_pdm.")]:
            sys.modules.pop(name, None)
        import fyp_pdm
        import streamlit
        streamlit.cache_resource.clear()               # the saved models in memory still use the old code
        streamlit.cache_data.clear()
        fyp_pdm.loaded_version = version


forget_old_modules()

import altair as alt
import joblib
import pandas as pd
import sklearn
import streamlit as st

from fyp_pdm.config import DATA_PATH, SENSOR_COLUMNS, TARGET, TOOL_CHANGE_AT_MIN
from fyp_pdm.cost_study import best_cost_threshold
from fyp_pdm.data import load_dataset, make_split
from fyp_pdm.evaluate import confusion
from fyp_pdm.explain import explain_table
from fyp_pdm.features import add_features
from fyp_pdm.monitor import ADVICE, AlertEngine, ToolChangeRule

MODEL_DIR = ROOT / "results" / "model"
DEPLOY_DIR = ROOT / "results" / "deployment"
ALERT_LOG, ORDERS = DEPLOY_DIR / "alert_log.csv", DEPLOY_DIR / "work_orders.csv"
FIG = ROOT / "results" / "figures"
# True on Streamlit Community Cloud, and in the automated tests so that they never touch a saved log
ONLINE = str(ROOT).startswith("/mount/src") or os.environ.get("FYP_PRIVATE_LOG") == "1"
SIM_START = datetime(2026, 1, 1)
INPUT_COLS = ["Type", *SENSOR_COLUMNS]
LEVELS = ["NORMAL", "WARNING", "CRITICAL"]
COLOURS = {"NORMAL": "#2e9e6b", "WARNING": "#d98a00", "CRITICAL": "#c62828"}
BLUE, ORANGE, GREY = "#2a78d6", "#eb6834", "#9a9892"
LIMIT_TEXT = {"POWER_OUT_OF_RANGE": "Power outside 3,500 to 9,000 W", "LOW_COOLING_AT_LOW_SPEED": "Low cooling at low speed",
              "OVERSTRAIN": "Tool overstrain", "TOOL_WEAR_IN_REPLACEMENT_WINDOW": "Tool in replacement window (200 min or more)"}

st.set_page_config(page_title="Machine Failure Prediction", page_icon="⚙️", layout="wide")
st.markdown("""<style>
.block-container {padding-top: 2.4rem; max-width: 1280px;}
.level {border-radius: 10px; padding: 14px 18px; color: #fff; margin-bottom: 8px;}
.level b {font-size: 1.5rem;} .level span {font-size: 0.95rem;}
.step {border: 1px solid #d5dce6; border-radius: 10px; padding: 10px 12px; min-height: 124px; background: #f6f8fb;}
.step b {color: #1f3a5f;} .step p {font-size: 0.86rem; margin: 4px 0 0 0; color: #374151;}
</style>""", unsafe_allow_html=True)


# ---------------------------------------------------------------- loading
def pick_model() -> Path | None:
    """Prefer a model trained with the same scikit-learn version as this app (no pickle mismatch)."""
    names = ("ensemble_laptop.joblib", "ensemble_model.joblib", "deploy_model.joblib", "final_model.joblib")
    found = [MODEL_DIR / n for n in names if (MODEL_DIR / n).exists()]
    usable = []
    for p in found:
        try:
            version = get_bundle(str(p)).get("sklearn_version")
        except Exception:                          # saved with another scikit-learn version and not readable here
            continue
        if version == sklearn.__version__:
            return p
        usable.append(p)
    return usable[-1] if usable else None


@st.cache_resource
def get_bundle(path: str) -> dict:
    return joblib.load(path)


@st.cache_data
def get_data():
    return load_dataset(DATA_PATH)


@st.cache_data
def scored_split(path: str):
    """Labels and probabilities for the cost calculator: records for choosing a threshold, then the test records."""
    b, d = get_bundle(path), add_features(get_data())
    y = d[TARGET].to_numpy(); _, va, te = make_split(y, b["split_seed"])
    p = b["model"].predict_proba(d[b["features"]])[:, 1]
    if "oof_p" in b:        # the averaged model trained on the validation records too, so use its out-of-fold scores
        return b["oof_y"], b["oof_p"], y[te], p[te]
    return y[va], p[va], y[te], p[te]


@st.cache_data
def member_scores(path: str, record: tuple) -> str:
    """What each of the three models says about one record."""
    b = get_bundle(path)
    x = add_features(pd.DataFrame([dict(zip(INPUT_COLS, record))]))[b["features"]]
    return "Mean of " + ", ".join(f"{n} {v:.1%}" for n, v in zip(b["model"].names, b["model"].member_probabilities(x)[0])) + "."


@st.cache_data
def read_table(path: str) -> pd.DataFrame:
    return pd.read_csv(path)


def load_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path) if path.exists() and path.stat().st_size else pd.DataFrame()


def readable_limits(limits: str) -> str:
    return ", ".join(LIMIT_TEXT.get(x, x) for x in limits.split(";") if x)


def styled(df: pd.DataFrame, fmt: dict):
    tint = {"CRITICAL": "background-color:#fbebeb; color:#8a1c1c; font-weight:600",
            "WARNING": "background-color:#f9eeda; color:#7a4b00; font-weight:600",
            "INVALID_INPUT": "background-color:#efedff"}
    try:
        return df.style.format(fmt).map(lambda v: tint.get(v, ""), subset=["level"])
    except (AttributeError, ImportError):
        return df


model_path = pick_model()
if model_path is None:
    st.error("No trained model found. Double-click run_training_live.bat (or run python -m fyp_pdm.live_train) first.")
    st.stop()
bundle, data, ss = get_bundle(str(model_path)), get_data(), st.session_state
AVERAGED = hasattr(bundle["model"], "models")      # False only when an older single-forest file is all there is
if "engine" not in ss:                             # one engine and one log per visitor
    ss.engine, ss.tool_rule, ss.idx, ss.log = AlertEngine(bundle), ToolChangeRule(), 0, []
    ss.orders = pd.DataFrame() if ONLINE else load_csv(ORDERS)
    ss.engine.work_order_count = int(ss.orders["work order"].str.startswith("WO-").sum()) if len(ss.orders) else 0
    ss.tool_orders = len(ss.orders) - ss.engine.work_order_count
engine = ss.engine
stream = data[data["UDI"].isin(engine.test_udi)].sort_values("UDI").reset_index(drop=True)
T_WARN, T_CRIT = engine.threshold * engine.warn_fraction, engine.threshold


def save_orders():
    if not ONLINE:
        DEPLOY_DIR.mkdir(parents=True, exist_ok=True)
        ss.orders.to_csv(ORDERS, index=False)


def step(n: int):
    """Process the next n records exactly as a live feed would, and save alerts and work orders."""
    alerts, orders = [], []
    for _ in range(min(n, len(stream) - ss.idx)):
        row = stream.iloc[ss.idx]
        record = {c: row[c] for c in INPUT_COLS}
        t0 = time.perf_counter()
        result = engine.process(record)
        change_tool = ss.tool_rule.check(record["Tool wear [min]"])
        ms = (time.perf_counter() - t0) * 1000
        when = (SIM_START + timedelta(minutes=ss.idx)).strftime("%Y-%m-%d %H:%M")
        entry = {"record": ss.idx + 1, "time (simulated)": when, "UDI": int(row["UDI"]), "type": row["Type"],
                 "probability": round(result["probability"], 3), "level": result["level"],
                 "reason": readable_limits(result["limits"]) or "-", "ms": round(ms, 1), "actual (demo only)": int(row[TARGET])}
        ss.log.append(entry)
        base = {"time (simulated)": when, "UDI": int(row["UDI"]), "probability": round(result["probability"], 3)}
        if result["level"] != "NORMAL":
            alerts.append({**entry, "logged_at": datetime.now().isoformat(timespec="seconds")})
        if result["work_order_id"]:
            orders.append({"work order": result["work_order_id"], "kind": "Repair (CRITICAL alert)", **base,
                           "reason": readable_limits(result["limits"]) or "none flagged", "status": "OPEN", "closed_at": "", "note": ""})
        if change_tool:
            ss.tool_orders += 1
            orders.append({"work order": f"TC-{ss.tool_orders:05d}", "kind": "Planned tool change", **base,
                           "reason": f"Tool wear {record['Tool wear [min]']:.0f} min (limit {TOOL_CHANGE_AT_MIN:.0f})",
                           "status": "OPEN", "closed_at": "", "note": ""})
        ss.idx += 1
    if orders:
        ss.orders = pd.concat([ss.orders, pd.DataFrame(orders)], ignore_index=True)
        save_orders()
    if alerts and not ONLINE:
        DEPLOY_DIR.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(alerts).to_csv(ALERT_LOG, mode="a", header=not ALERT_LOG.exists(), index=False)


def restart():
    ss.idx, ss.log, ss.tool_rule = 0, [], ToolChangeRule()


# ---------------------------------------------------------------- charts
def threshold_rules(axis: str):
    lines = pd.DataFrame({"v": [T_WARN, T_CRIT], "name": [f"WARNING {T_WARN:.2f}", f"CRITICAL {T_CRIT:.2f}"]})
    rule = alt.Chart(lines).mark_rule(strokeDash=[5, 4], strokeWidth=1.5).encode(
        color=alt.Color("name:N", legend=None, scale=alt.Scale(domain=list(lines["name"]), range=[COLOURS["WARNING"], COLOURS["CRITICAL"]])))
    return rule.encode(**{axis: alt.X("v:Q") if axis == "x" else alt.Y("v:Q")})


def stream_chart(log: pd.DataFrame):
    d = log.tail(400)
    pts = alt.Chart(d).mark_circle(opacity=0.9).encode(
        x=alt.X("record:Q", title="Record number", scale=alt.Scale(zero=False, nice=False), axis=alt.Axis(grid=False)),
        y=alt.Y("probability:Q", title="Failure probability", scale=alt.Scale(domain=[0, 1])),
        size=alt.Size("level:N", legend=None, scale=alt.Scale(domain=LEVELS, range=[14, 70, 90])),
        color=alt.Color("level:N", title=None, scale=alt.Scale(domain=LEVELS, range=[COLOURS[k] for k in LEVELS]),
                        legend=alt.Legend(orient="top")),
        tooltip=["record", "UDI", "type", "probability", "level", "reason"])
    return (pts + threshold_rules("y")).resolve_scale(color="independent").properties(height=230)


def contribution_chart(table: pd.DataFrame):
    d = table.head(6).assign(label=lambda t: t["input"] + " = " + t["value"],
                             effect=lambda t: ["raises risk" if v > 0 else "lowers risk" for v in t["contribution"]])
    return alt.Chart(d).mark_bar(cornerRadiusEnd=4, height=16).encode(
        x=alt.X("contribution:Q", title="Change in failure probability"),
        y=alt.Y("label:N", sort=list(d["label"]), title=None, axis=alt.Axis(labelLimit=260, labelOverlap=False, grid=False)),
        color=alt.Color("effect:N", title=None, scale=alt.Scale(domain=["raises risk", "lowers risk"], range=[ORANGE, BLUE]),
                        legend=alt.Legend(orient="top")),
        tooltip=["input", "value", alt.Tooltip("contribution:Q", format="+.3f")]).properties(height=300)


# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("System status")
    st.success(f"{engine.config_name} loaded")
    p = bundle.get("params", {})
    if AVERAGED:
        st.markdown("Tuned Random Forest, Extra Trees and gradient boosting, trained on 8,000 records  \n"
                    f"scikit-learn {bundle.get('sklearn_version', '?')}")
    else:
        st.markdown(f"**{p.get('n_estimators')} trees**, depth {p.get('max_depth')}, {p.get('max_features')} of inputs per split  \n"
                    f"scikit-learn {bundle.get('sklearn_version', '?')}")
    st.markdown("**Alert levels**")
    st.markdown(f"🟢 NORMAL below {T_WARN:.2f}  \n🟠 WARNING from {T_WARN:.2f}  \n🔴 CRITICAL from {T_CRIT:.2f}  \n"
                f"🔧 Tool change at {TOOL_CHANGE_AT_MIN:.0f} min of wear")
    side_open = st.empty()
    st.caption("Data: AI4I 2020 (synthetic). The STOP command and the work orders are simulated."
               + (" Your log is private to this visit." if ONLINE else ""))

st.title("⚙️ Machine Failure Prediction")
st.caption("Tuned Random Forest and Model Averaging for Automated Predictive Maintenance · Final Year Project, Faculty of Electrical Engineering, UTM")
tabs = st.tabs(["Overview", "Live monitor", "Check one machine", "Batch prediction", "Maintenance log",
                "Model performance", "Training data", "Real machine"])

# ---------------------------------------------------------------- overview
with tabs[0]:
    st.subheader("From a machine reading to a maintenance action, with no manual step")
    steps = [("1 Read", "Product type, two temperatures, speed, torque and tool wear"), ("2 Validate", "Missing or impossible readings are rejected"),
             ("3 Compute", "Power, temperature difference and tool strain"), ("4 Predict", "Three tree models are averaged into one failure probability" if AVERAGED else "Tuned Random Forest gives a failure probability"),
             ("5 Act", "Alert level, reason, simulated stop and work order")]
    for col, (h, t) in zip(st.columns(5), steps):
        col.markdown(f'<div class="step"><b>{h}</b><p>{t}</p></div>', unsafe_allow_html=True)
    st.write("")
    k = st.columns(4)
    if AVERAGED:
        k[0].metric("F1 over 20 new test splits", "0.897", help="Mean of 20 splits that were not used to choose the model. The tuned Random Forest alone scores 0.875 on them. The gain is small and not proven (p = 0.24).")
        k[1].metric("Failures caught, main test set", "57 of 68", help="With no false alarm in 2,000 records. The tuned Random Forest alone: 58 of 68 with 2 false alarms.")
    else:
        k[0].metric("F1 over 20 test splits", "0.883", help="Mean of 20 random splits. A standard Random Forest scores 0.708.")
        k[1].metric("Failures caught, main test set", "58 of 68", help="With 2 false alarms in 2,000 records.")
    k[2].metric("Real air leaks detected", "4 of 4", help="MetroPT-3 train compressor, tuned Random Forest on raw inputs.")
    k[3].metric("Time per record", "about 10 ms" if AVERAGED else "about 11 ms", help="Median of 2,000 records on a cloud computer." if AVERAGED else "Median on the laptop.")
    a, b = st.columns(2)
    a.markdown("""**Try it in this order**
1. **Live monitor**: press *Play to the end* to stream 2,000 unseen records.
2. **Maintenance log**: see the work orders that the alerts opened, and close one.
3. **Check one machine**: pick a failure example and read why it was flagged.
4. **Model performance**: change the cost of a missed failure and see the threshold move.""")
    b.markdown("""**Know the limits**
- AI4I 2020 is synthetic. The real-machine test has only four failures.
- Tool-wear failures happen at a random time, so the model cannot predict them. The planned tool-change rule covers them instead.
- Records are replayed from a file. Nothing is connected to a real machine.""")
    st.caption("Muhammad Danial Nabil bin Zahid (A23KE0445) · Supervisor: Dr Nurul Aqilla Khamis · Universiti Teknologi Malaysia")


# ---------------------------------------------------------------- live monitor
def render(show_actual: bool):
    log = pd.DataFrame(ss.log)
    c = st.columns(6)
    c[0].metric(f"Records of {len(stream):,}", f"{ss.idx:,}")
    for col, lvl in zip(c[1:4], LEVELS):
        col.metric(lvl, f"{int((log['level'] == lvl).sum()):,}" if len(log) else "0")
    c[4].metric("Tool changes", int(ss.orders["work order"].str.startswith("TC-").sum()) if len(ss.orders) else 0)
    c[5].metric("Median time", f"{log['ms'].median():.1f} ms" if len(log) else "-")
    if not len(log):
        st.info("Press **Process next batch** or **Play to the end** to start the simulated sensor stream.")
        return
    st.progress(ss.idx / len(stream))
    st.altair_chart(stream_chart(log), width="stretch")
    cols = [x for x in log.columns if show_actual or x != "actual (demo only)"]
    fmt = {"probability": "{:.3f}", "ms": "{:.1f}"}
    alerts = log[log["level"].isin(["WARNING", "CRITICAL"])]
    st.markdown(f"**Alert feed** ({len(alerts)} so far, newest first)")
    st.dataframe(styled(alerts[cols].tail(12).iloc[::-1], fmt), hide_index=True, width="stretch")
    with st.expander("Latest records, all levels"):
        st.dataframe(styled(log[cols].tail(12).iloc[::-1], fmt), hide_index=True, width="stretch")


with tabs[1]:
    st.subheader("Live monitor")
    st.caption("A simulated sensor stream of 2,000 records that the model never saw in training.")
    b1, b2, b3, b4, b5 = st.columns([1.3, 1.2, 1, 1.6, 1.9], vertical_alignment="bottom")
    go, auto = b1.button("Process next batch", type="primary", width="stretch"), b2.button("Play to the end", width="stretch")
    if b3.button("Restart", width="stretch"):
        restart(); st.rerun()
    batch = b4.slider("Records per step", 10, 200, 50, step=10)
    show_actual = b5.checkbox("Show the true label (demo only)")
    holder = st.empty()
    if go:
        step(batch)
    while auto and ss.idx < len(stream):
        step(batch)
        with holder.container():
            render(show_actual)
        time.sleep(0.05)
    with holder.container():
        render(show_actual)

# ---------------------------------------------------------------- one machine
with tabs[2]:
    st.subheader("Check one machine")
    presets = {"Heat dissipation failure (UDI 4139)": 4139, "Power failure (UDI 5335)": 5335, "Overstrain failure (UDI 5400)": 5400,
               "Worn tool, no other problem (UDI 78)": 78, "Normal operation (UDI 2)": 2}
    left, right = st.columns([1, 1.25], gap="large")
    with left:
        ex = data[data["UDI"] == presets[st.selectbox("Start from an example", list(presets))]].iloc[0]
        with st.form("one"):
            a, b = st.columns(2)
            rec = {"Type": a.selectbox("Product type", ["L", "M", "H"], index=["L", "M", "H"].index(ex["Type"]))}
            for i, (c, s) in enumerate(zip(SENSOR_COLUMNS, [0.1, 0.1, 1.0, 0.1, 1.0])):
                rec[c] = (b if i % 2 == 0 else a).number_input(c, value=float(ex[c]), step=s, format="%.1f")
            st.form_submit_button("Check this reading", type="primary", width="stretch")
    with right:
        res = engine.process(rec, create_work_order=False)
        if res["level"] == "INVALID_INPUT":
            st.error(f"INVALID INPUT: {res['limits']}. The reading was rejected and not scored.")
        else:
            actions = {"NORMAL": "No action needed.", "WARNING": "Schedule an inspection.", "CRITICAL": "Stop the machine and open a work order (simulated)."}
            st.markdown(f'<div class="level" style="background:{COLOURS[res["level"]]}"><b>{res["level"]}</b><br>'
                        f'<span>Failure probability {res["probability"]:.1%}. {actions[res["level"]]}</span></div>', unsafe_allow_html=True)
            x = add_features(pd.DataFrame([rec]))[engine.features]
            f = x.iloc[0]
            m = st.columns(3)
            m[0].metric("Power", f"{f['power_W']:,.0f} W"); m[1].metric("Temp. difference", f"{f['temp_diff_K']:.1f} K")
            m[2].metric("Tool strain (min·Nm)", f"{f['strain_minNm']:,.0f}")
            hits = [h for h in res["limits"].split(";") if h]
            if rec["Tool wear [min]"] >= TOOL_CHANGE_AT_MIN and "TOOL_WEAR_IN_REPLACEMENT_WINDOW" not in hits:
                st.info(f"🔧 Planned tool change: wear has reached {TOOL_CHANGE_AT_MIN:.0f} min.")
            for h in hits:
                st.markdown(f"**{LIMIT_TEXT[h]}.** {ADVICE[h]}")
            if not hits:
                st.markdown("No documented engineering limit is exceeded.")
            if AVERAGED:
                st.caption(member_scores(str(model_path), tuple(rec[c] for c in INPUT_COLS)))
            base, table = explain_table(engine.model, x)
            st.markdown("**Why the model gave this probability**")
            st.altair_chart(contribution_chart(table), width="stretch")
            st.caption(f"Starts from the model's average risk ({base:.1%}). Every bar is the change credited to one input"
                       + (" (mean of the three models)" if AVERAGED else "") + ", and all nine together add up to the probability "
                       "above. It explains the model, it does not prove the physical cause.")

# ---------------------------------------------------------------- batch prediction
with tabs[3]:
    st.subheader("Batch prediction")
    st.write("Score a file of logged readings. Rows with missing or impossible values are rejected, not guessed.")
    sample = data[INPUT_COLS].iloc[4130:4180]
    c1, c2 = st.columns([2, 1], vertical_alignment="bottom")
    up = c1.file_uploader("CSV with the columns " + ", ".join(INPUT_COLS), type="csv")
    c2.download_button("Download a sample file", sample.to_csv(index=False), "sample_records.csv", width="stretch")
    use_sample = c2.button("Score the sample file", width="stretch")
    if up is not None or use_sample:
        try:
            out = engine.process_frame(pd.read_csv(up) if up is not None else sample.reset_index(drop=True))
        except (ValueError, UnicodeDecodeError, pd.errors.ParserError, pd.errors.EmptyDataError) as e:
            st.error(f"This file could not be scored. {e}")
        else:
            for col, lvl in zip(st.columns(4), [*LEVELS, "INVALID_INPUT"]):
                col.metric(lvl.replace("_", " "), int((out["level"] == lvl).sum()))
            view = out.assign(reason=[x if lvl == "INVALID_INPUT" else readable_limits(x) or "-" for x, lvl in zip(out["limits"], out["level"])])
            view = view[["level", "probability", "reason", *[c for c in out.columns if c not in ("level", "probability", "limits", "action")]]]
            fmt = {"probability": "{:.3f}"} | {c: "{:,.1f}" for c in SENSOR_COLUMNS}
            st.dataframe(styled(view.sort_values("probability", ascending=False), fmt), hide_index=True, width="stretch")
            st.download_button("Download results (CSV)", out.to_csv(index=False), "batch_predictions.csv")

# ---------------------------------------------------------------- maintenance log
with tabs[4]:
    st.subheader("Maintenance log")
    orders = ss.orders
    if orders.empty:
        st.info("No work orders yet. CRITICAL alerts and worn tools in the live monitor create them.")
    else:
        for c in ("note", "closed_at", "kind", "reason"):
            orders[c] = (orders[c] if c in orders else pd.Series("", index=orders.index)).astype(object).fillna("").astype(str)
        is_open = orders["status"] == "OPEN"
        o = st.columns(4)
        o[0].metric("Open", int(is_open.sum())); o[1].metric("Closed", int((~is_open).sum()))
        o[2].metric("Repair orders", int(orders["work order"].str.startswith("WO-").sum()))
        o[3].metric("Planned tool changes", int(orders["work order"].str.startswith("TC-").sum()))
        if is_open.any():
            with st.form("close"):
                f1, f2, f3 = st.columns([1.2, 2, 1], vertical_alignment="bottom")
                wo = f1.selectbox("Work order to close", orders.loc[is_open, "work order"].tolist())
                note = f2.text_input("Technician note", "Inspected and serviced")
                if f3.form_submit_button("Mark as closed", width="stretch"):
                    ss.orders.loc[orders["work order"] == wo, ["status", "closed_at", "note"]] = [
                        "CLOSED", datetime.now().isoformat(timespec="minutes"), note]
                    save_orders(); st.rerun()
        st.dataframe(orders.iloc[::-1], hide_index=True, width="stretch")
        d1, d2 = st.columns(2)
        d1.download_button("Download the log (CSV)", orders.to_csv(index=False), "maintenance_log.csv", width="stretch")
        if d2.button("Clear the log and start fresh", width="stretch"):
            for p in (ORDERS, ALERT_LOG):
                if not ONLINE:
                    p.unlink(missing_ok=True)
            ss.orders, ss.tool_orders, engine.work_order_count = pd.DataFrame(), 0, 0
            restart(); st.rerun()
side_open.metric("Open work orders", int((ss.orders["status"] == "OPEN").sum()) if len(ss.orders) else 0)

# ---------------------------------------------------------------- model performance
with tabs[5]:
    st.subheader("Model performance")
    y_va, p_va, y_te, p_te = scored_split(str(model_path))
    tn, fp, fn, tp = confusion(y_te, (p_te >= T_CRIT).astype(int))
    m = st.columns(4)
    m[0].metric("F1, main test split", f"{2 * tp / (2 * tp + fp + fn):.3f}"); m[1].metric("Precision", f"{tp / (tp + fp):.3f}")
    m[2].metric("Recall", f"{tp / (tp + fn):.3f}"); m[3].metric("Caught / missed / false alarms", f"{tp} / {fn} / {fp}")
    if AVERAGED:
        st.markdown("**Why three models are averaged (mean of all test splits)**")
        e = read_table(str(ROOT / "results" / "ensemble" / "summary.csv"))
        e = e[e["option"].isin(["now", "mix"])].sort_values(["n", "splits", "option"], ascending=[True, True, False], kind="stable")
        text = lambda c, d: c.map(lambda v: f"{v:.{d}f}")
        st.dataframe(pd.DataFrame({"Test splits": e["splits"].map({"20 known splits": "First 20 (used to choose)", "20 new splits": "20 new (to confirm)", "all 40 splits": "All 40"}), "Model": e["option"].map({"now": "Tuned Random Forest alone", "mix": "Average of three (deployed)"}),
                                   "F1": text(e.f1, 3), "Precision": text(e.precision, 3), "Recall": text(e.recall, 3), "PR-AUC": text(e.pr_auc, 3),
                                   "False alarms per 2,000": text(e.fp, 2), "Missed of 68": text(e.fn, 1)}), hide_index=True, width="stretch")
        st.caption("The average scored higher in both rounds, on 34 of 40 splits. The gain is small and not proven: p = 0.24 on the 20 new "
                   "splits (corrected for splits that share records and for two candidates). About 9 of the 12 failures still missed "
                   "are random tool-wear failures, which the planned tool change covers.")
    st.markdown("**How the tuned Random Forest was chosen: the same 20 test splits, equal tuning budget (mean ± SD)**")
    r = read_table(str(ROOT / "results" / "report_27dec" / "summary_20splits.csv"))
    names = {"Random Forest": "Tuned Random Forest" + (" (first of the three)" if AVERAGED else " (deployed method)"), "Decision tree": "Tuned decision tree",
             "Gradient boosting": "Tuned gradient boosting", "Standard RF": "Standard Random Forest (defaults, 6 raw inputs)"}
    st.dataframe(pd.DataFrame({"Model": r["method"].map(names), "F1": [f"{a:.3f} ± {b:.3f}" for a, b in zip(r.f1_mean, r.f1_std)],
                               "Precision": r.precision_mean.round(3), "Recall": r.recall_mean.round(3), "PR-AUC": r.pr_auc_mean.round(3),
                               "False alarms (40,000 records)": r.fp_total.astype(int)}), hide_index=True, width="stretch")
    st.caption("On F1 the Random Forest, the decision tree (p = 0.36) and gradient boosting (p = 0.32) are level. The Random Forest ranks "
               "risk better than the tree (PR-AUC, p = 0.027), which the WARNING level depends on. The p-values are corrected for "
               "splits that share records.")
    st.divider()
    st.markdown("**What if a missed failure costs more than a false alarm?**")
    q1, q2 = st.columns([1, 1.6], gap="large")
    ratio = q1.select_slider("One missed failure costs as much as this many false alarms", [1, 2, 5, 10, 20, 30, 50, 100], value=10)
    t_cost = best_cost_threshold(y_va, p_va, ratio)
    rows = []
    for name, t in ((f"Deployed threshold {T_CRIT:.2f} (best F1)", T_CRIT), (f"Cost threshold {t_cost:.2f}", t_cost)):
        _, fp_, fn_, _ = confusion(y_te, (p_te >= t).astype(int))
        rows.append({"Threshold": name, "Missed failures": fn_, "False alarms": fp_, "Cost (in false alarms)": ratio * fn_ + fp_})
    q1.caption("The cost threshold is chosen on " + ("the 8,000 training records, each scored by models that did not see it" if AVERAGED else "the validation records")
               + ", then checked here on the 2,000 test records. The deployed alert levels do not change."
               + (" Over 40 splits the saving is only reliable once a missed failure costs about 40 false alarms." if AVERAGED else
                  " Over 20 splits the saving is only reliable from about 30 false alarms per missed failure."))
    q2.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.divider()
    figs = [(ROOT / "results" / "report_27dec" / "figures" / "robust_f1_20splits.png", "F1 over 20 splits"),
            (ROOT / "results" / "report_27dec" / "figures" / "p09_recall_by_mode.png", "Recall by failure type (tuned Random Forest)"), (FIG / "p10_importance.png", "Inputs the tuned Random Forest relies on"),
            (ROOT / "results" / "report_27dec" / "figures" / "p06_modified_rf_steps.png", "Effect of each tuning step")]
    cols = st.columns(2)
    for i, (f, cap) in enumerate(x for x in figs if x[0].exists()):
        cols[i % 2].image(str(f), caption=cap)

# ---------------------------------------------------------------- training data
with tabs[6]:
    st.subheader("Is AI4I 2020 good enough to train on?")
    ds = ROOT / "results" / "data_study"
    if (ds / "summary.csv").exists():
        q, s = json.loads((ds / "audit.json").read_text()), read_table(str(ds / "summary.csv")).set_index("key")
        m = st.columns(4)
        m[0].metric("Missing or duplicate rows", q["missing_values"] + q["duplicate_input_rows"])
        m[1].metric("Rows against the rules", sum(q["rule_vs_flag_mismatches"].values()),
                    help="Heat, power and overstrain flags recomputed from the documentation for all 10,000 rows.")
        m[2].metric("F1 of the documented rules", f"{s.loc['rules', 'f1_mean']:.3f}",
                    help="The failure rules used directly as a classifier, a practical limit for any model. 52 of 339 failures follow no rule.")
        m[3].metric("F1 of the tuned forest alone", f"{s.loc['current', 'f1_mean']:.3f}",
                    help="Same 20 splits, with fixed settings. With a new grid search on every split it is 0.883. The average of three models scores 0.906 on these splits.")
        c1, c2 = st.columns(2)
        for col, f, cap in ((c1, ds / "figures" / "learning_curve.png", "Extra training records add less and less"),
                            (c2, ROOT / "results" / "report_27dec" / "figures" / "retrain_options.png", "Changing the training data")):
            if f.exists():
                col.image(str(f), caption=cap)
    st.markdown("**Why not another public dataset?**")
    st.table(pd.DataFrame([
        ["AI4I 2020 (used for training)", "Synthetic milling machine", "10,000", "339 failures", "Yes, every row", "Trains the deployed model"],
        ["MetroPT-3 (used for validation)", "Real train compressor", "1,516,948", "4 failures", "Only in maintenance reports", "Too few failures to train on alone"],
        ["Azure predictive maintenance", "Synthetic, 100 machines", "876,100", "761 failures", "Failure times", "Also synthetic, and hourly series that need forecasting, not one labelled record"],
        ["SECOM", "Real semiconductor line", "1,567", "104 fails", "Pass or fail", "Inputs are anonymous, so no physics can be used"],
        ["Hydraulic systems", "Laboratory test rig", "2,205 cycles", "Condition grades", "Yes", "Grades of wear, not machine failures"],
        ["NASA C-MAPSS", "Simulated jet engines", "708 training runs", "Every engine fails", "Cycles left", "A remaining-life problem, not failure or no failure"],
    ], columns=["Dataset", "Source", "Size", "Failures", "Labels", "Verdict for this project"]).set_index("Dataset"))

# ---------------------------------------------------------------- real machine (MetroPT-3)
with tabs[7]:
    st.subheader("Real machine: MetroPT-3 train air compressor")
    st.write("The same tuning steps on real sensor data from a Metro do Porto train (February to September 2020, 1.5 million "
             "readings). Each of the four reported air leaks is tested once, with the model trained on the other three.")
    rd = ROOT / "results" / "realdata"
    names = {"rf_tuned_raw": "Tuned RF, raw inputs", "modified_rf": "Tuned RF, engineered inputs",
             "histgb_fe": "Gradient boosting, engineered inputs", "standard_rf": "Standard RF"}
    r, ev = read_table(str(rd / "summary.csv")), read_table(str(rd / "events.csv"))
    avg = ROOT / "results" / "ensemble" / "metropt_summary.csv"
    if AVERAGED and avg.exists():
        a = read_table(str(avg)); a = a[a["model"] == "average_raw"]
        r = pd.concat([a.rename(columns={"window_f1": "pooled_f1", "precision": "pooled_precision", "recall": "pooled_recall"}), r])
        f = read_table(str(ROOT / "results" / "ensemble" / "metropt_per_failure.csv"))
        ev = pd.concat([f[f["model"] == "average_raw"], ev])
        names["average_raw"] = "Average of three models, raw inputs"
    st.dataframe(pd.DataFrame({"Model": r["model"].map(names), "Failures detected (of 4)": r["detected"].astype(int),
                               "False alarms per week": r["false_alarms_per_week"].round(2), "Window F1": r["pooled_f1"].round(3),
                               "Precision": r["pooled_precision"].round(3), "Recall": r["pooled_recall"].round(3)}),
                 hide_index=True, width="stretch")
    pick = st.selectbox("Alarm timing of", list(names.values()))
    e = ev[ev["model"] == {v: k for k, v in names.items()}[pick]]
    st.dataframe(pd.DataFrame({"Failure": e["failure"], "Detected": e["detected"], "First alarm": e["first_alarm"],
                               "Minutes after reported start": e["minutes_after_reported_start"],
                               "Minutes before the train's own alarm": e["minutes_before_lps"],
                               "False alarms": e["false_alarm_episodes"]}), hide_index=True, width="stretch")
    tl = FIG / "fig12_realdata_timeline_tuned.png"
    if tl.exists():
        st.image(str(tl), caption="Failure probability around each reported failure (dashed lines: alarm thresholds)", width=820)
    if "average_raw" in names:
        st.caption("The average also detects all four leaks but gives about twice as many false alarms as the tuned forest alone "
                   "(1.11 against 0.52 per week). Its advantage on AI4I 2020 did not carry over to this machine.")
    st.caption("Tuning and the threshold carried over to the real machine. The three AI4I inputs did not, so inputs must be "
               "designed again for each machine. With four failures, these results vary a lot from one failure to another.")
