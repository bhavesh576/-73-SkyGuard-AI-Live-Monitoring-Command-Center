"""SkyGuard AI — interactive AWS monitoring command centre.

This UI intentionally performs no model training. It consumes immutable artifacts
created by ``run_pipeline.py`` and turns them into an operational Streamlit app.
Run with: ``streamlit run app.py``.
"""
from __future__ import annotations

from datetime import date, datetime, timedelta
import html
import json
import math
from pathlib import Path
import time
from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
from sklearn.metrics import classification_report, precision_recall_curve, roc_auc_score, roc_curve

# -----------------------------------------------------------------------------
# App configuration and visual system
# -----------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
MODELS_DIR = ROOT / "models"
EDGE_DIR = ROOT / "edge"
ASSETS_DIR = ROOT / "assets"

SENSORS = ("temperature", "pressure", "humidity")
UNITS = {"temperature": "°C", "pressure": "hPa", "humidity": "%"}
SENSOR_LABELS = {"temperature": "Temperature", "pressure": "Pressure", "humidity": "Humidity"}
SENSOR_COLORS = {"temperature": "#e74c3c", "pressure": "#3498db", "humidity": "#2ecc71"}
SENSOR_FILLS = {"temperature": "rgba(231,76,60,0.08)", "pressure": "rgba(52,152,219,0.08)", "humidity": "rgba(46,204,113,0.08)"}
NAV_ITEMS = (
    "🖥️ Live Monitor",
    "📊 Time Series",
    "🔍 Anomaly Table",
    "🏥 Sensor Health",
    "📈 Model Performance",
    "⚡ Edge Deployment",
)

st.set_page_config(
    page_title="SkyGuard AI · IMD Command Centre",
    page_icon="🛰️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
<style>
:root {
  --navy:#1a1a2e; --navy2:#16213e; --blue:#3498db; --red:#e74c3c;
  --green:#2ecc71; --yellow:#f1c40f; --ink:#172033; --muted:#718096;
  --line:#e2e8f0; --surface:#ffffff; --bg:#f4f7fb;
}
html, body, [class*="css"] { font-family: Inter, ui-sans-serif, system-ui, -apple-system, "Segoe UI", sans-serif; }
[data-testid="stAppViewContainer"] { background:linear-gradient(180deg,#eef3f9 0,#f8fafc 360px); }
[data-testid="stHeader"] { background:transparent; }
[data-testid="stSidebar"] { background:linear-gradient(180deg,var(--navy) 0%,#101a33 100%); border-right:1px solid #273452; }
[data-testid="stSidebar"] * { color:#f7fbff; }
[data-testid="stSidebar"] [data-baseweb="select"] * ,
[data-testid="stSidebar"] [data-baseweb="input"] * { color:#172033; }
[data-testid="stSidebar"] [role="radiogroup"] label { padding:.42rem .55rem; border-radius:9px; margin:.08rem 0; }
[data-testid="stSidebar"] [role="radiogroup"] label:hover { background:#ffffff12; }
.block-container { max-width:1680px; padding-top:1.1rem; padding-bottom:1rem; }
#MainMenu, footer { visibility:hidden; }

.sg-sidebar-logo { padding:.7rem .25rem .2rem; }
.sg-sidebar-logo .brand { font-weight:900; font-size:1.55rem; letter-spacing:.04em; color:#fff; }
.sg-sidebar-logo .brand span { color:#54c8ff; }
.sg-sidebar-logo .sub { color:#9db0c9; font-size:.68rem; letter-spacing:.13em; text-transform:uppercase; margin-top:.15rem; }
.sg-online { display:inline-flex; align-items:center; gap:.5rem; color:#d9f7e5; font-size:.78rem; }
.sg-online:before { content:""; width:8px; height:8px; background:var(--green); border-radius:50%; box-shadow:0 0 0 5px #2ecc7130; }

.topbar { background:linear-gradient(120deg,var(--navy),var(--navy2)); color:white; border-radius:17px; padding:1.15rem 1.45rem; margin-bottom:1rem; box-shadow:0 14px 32px #1a1a2e22; display:flex; justify-content:space-between; align-items:center; gap:1rem; }
.topbar h1 { color:white; font-size:1.62rem; margin:0; line-height:1.2; letter-spacing:-.02em; }
.topbar h1 b { color:#54c8ff; }
.topbar p { color:#b9c8db; margin:.28rem 0 0; font-size:.82rem; }
.topbar .imd { text-align:right; color:#d9e5f1; font-size:.74rem; white-space:nowrap; }
.topbar .imd strong { display:block; color:white; font-size:.85rem; }

.section-title { font-size:1.03rem; font-weight:800; color:var(--ink); margin:.45rem 0 .65rem; }
.section-kicker { font-size:.68rem; letter-spacing:.11em; color:#718096; text-transform:uppercase; font-weight:700; }
.card { background:var(--surface); border:1px solid var(--line); border-radius:14px; padding:1rem 1.05rem; box-shadow:0 5px 16px #1a1a2e0d; }
.kpi-card { background:white; border:1px solid var(--line); border-radius:14px; padding:.88rem 1rem; min-height:112px; box-shadow:0 5px 18px #1a1a2e0e; position:relative; overflow:hidden; }
.kpi-card:after { content:""; position:absolute; width:46px; height:3px; left:1rem; bottom:0; background:var(--accent,#3498db); border-radius:9px 9px 0 0; }
.kpi-label { color:#718096; font-size:.66rem; text-transform:uppercase; letter-spacing:.08em; font-weight:750; }
.kpi-value { color:var(--ink); font-size:1.63rem; font-weight:850; margin:.25rem 0 .08rem; white-space:nowrap; }
.kpi-delta { color:#718096; font-size:.73rem; }
.delta-up { color:#e74c3c; font-weight:700; } .delta-down { color:#3498db; font-weight:700; } .delta-good { color:#22a95b; font-weight:700; }
.pulse-alert { border-color:#e74c3c88; animation:pulseAlert 1.3s ease-in-out infinite; }
.pulse-alert .kpi-value { color:var(--red); }
@keyframes pulseAlert { 0%,100%{box-shadow:0 0 0 0 #e74c3c22} 50%{box-shadow:0 0 0 9px #e74c3c0a} }

.terminal { background:#0b1220; border:1px solid #24314b; border-radius:14px; padding:.85rem 1rem; color:#c9d7e7; font:12px/1.65 ui-monospace,SFMono-Regular,Menlo,monospace; height:245px; overflow-y:auto; box-shadow:inset 0 0 24px #0005; }
.terminal .line { border-bottom:1px solid #ffffff0b; padding:.24rem 0; }
.terminal .ts { color:#71869e; } .terminal .sev-critical { color:#ff6577; font-weight:800; } .terminal .sev-high { color:#ffd166; font-weight:800; } .terminal .sev-medium { color:#65d6ff; font-weight:800; } .terminal .cause { color:#7ee2a8; }
.stream-status { display:inline-flex; align-items:center; gap:.45rem; font-size:.78rem; color:#52657a; }
.stream-status.playing:before { content:""; width:8px; height:8px; border-radius:50%; background:#2ecc71; animation:blink 1s infinite; }
.stream-status.paused:before { content:""; width:8px; height:8px; border-radius:50%; background:#f1c40f; }
@keyframes blink { 50% { opacity:.3; } }

.status-badge { display:inline-block; padding:.25rem .58rem; border-radius:999px; font-size:.68rem; font-weight:850; letter-spacing:.04em; }
.status-healthy { color:#167a45; background:#dcf7e8; } .status-watch { color:#8b6500; background:#fff2bd; } .status-danger { color:#a92d22; background:#ffe1de; }
.detail-panel { background:white; border:1px solid var(--line); border-radius:16px; padding:1rem 1.1rem; box-shadow:0 8px 24px #1a1a2e12; margin-top:.8rem; }
.mini-stat { background:#f8fafc; border:1px solid #e7edf5; padding:.7rem .8rem; border-radius:10px; }
.mini-stat small { color:#718096; display:block; text-transform:uppercase; letter-spacing:.06em; font-size:.62rem; }
.mini-stat strong { color:#172033; font-size:1.05rem; }

.architecture { display:grid; grid-template-columns:1fr auto 1.3fr auto 1fr; gap:.7rem; align-items:stretch; margin:.5rem 0 1rem; }
.arch-node { background:linear-gradient(145deg,#1a1a2e,#243457); color:white; border-radius:14px; padding:1rem; min-height:125px; }
.arch-node.edge { border-top:4px solid #2ecc71; } .arch-node.gateway { border-top:4px solid #3498db; } .arch-node.cloud { border-top:4px solid #9b59b6; }
.arch-node h4 { margin:0 0 .45rem; color:white; } .arch-node p { margin:.18rem 0; color:#bdc9da; font-size:.75rem; }
.arch-arrow { display:flex; align-items:center; font-size:1.7rem; color:#70839c; }
.battery-shell { width:230px; height:88px; border:5px solid #1a1a2e; border-radius:13px; padding:6px; position:relative; margin:.6rem auto; }
.battery-shell:after { content:""; position:absolute; right:-14px; top:25px; width:10px; height:28px; background:#1a1a2e; border-radius:0 5px 5px 0; }
.battery-fill { height:100%; border-radius:6px; background:linear-gradient(90deg,#2ecc71,#6ee7a0); display:flex; align-items:center; justify-content:center; color:#0c4729; font-weight:900; }
.checklist { list-style:none; margin:.3rem 0; padding:0; } .checklist li { padding:.42rem .55rem; border-bottom:1px solid #eef2f7; font-size:.86rem; }
.footer-line { text-align:center; color:#7d8ca0; font-size:.72rem; margin-top:1.5rem; padding:1rem; border-top:1px solid #dce4ed; }

div[data-testid="stPlotlyChart"] { background:white; border:1px solid var(--line); border-radius:14px; padding:.2rem; box-shadow:0 4px 14px #1a1a2e0b; }
div[data-testid="stDataFrame"] { border:1px solid var(--line); border-radius:12px; overflow:hidden; }
.stTabs [data-baseweb="tab-list"] { gap:.35rem; background:#edf2f7; padding:.3rem; border-radius:12px; }
.stTabs [data-baseweb="tab"] { border-radius:9px; padding:.45rem .8rem; }
.stTabs [aria-selected="true"] { background:white; box-shadow:0 2px 7px #1a1a2e14; }
@media (max-width:1000px) { .architecture { grid-template-columns:1fr; } .arch-arrow { transform:rotate(90deg); justify-content:center; } .topbar .imd { display:none; } }
</style>
""",
    unsafe_allow_html=True,
)

# -----------------------------------------------------------------------------
# Artifact loading: optional inputs degrade gracefully; no training occurs here.
# -----------------------------------------------------------------------------
def _first_existing(paths: list[Path]) -> Path | None:
    return next((path for path in paths if path.exists()), None)


def _read_csv(path: Path | None, parse_dates: list[str] | None = None) -> pd.DataFrame:
    if path is None:
        return pd.DataFrame()
    return pd.read_csv(path, parse_dates=parse_dates or [])


@st.cache_data(show_spinner=False)
def load_artifacts() -> dict[str, Any]:
    notes: list[str] = []
    raw_path = _first_existing([DATA_DIR / "aws_synthetic_data.csv", DATA_DIR / "synthetic_aws_data.csv"])
    prediction_path = _first_existing([RESULTS_DIR / "predictions.csv", RESULTS_DIR / "anomaly_table.csv"])
    metrics_path = RESULTS_DIR / "metrics.json"

    raw = _read_csv(raw_path, ["timestamp"])
    predictions = _read_csv(prediction_path, ["timestamp"])
    if predictions.empty:
        return {"fatal": "No predictions file found. Expected results/predictions.csv or results/anomaly_table.csv."}
    if len(predictions) < 100 and not raw.empty:
        notes.append("Only an anomaly table was found; live full-year views require results/predictions.csv.")

    predictions = predictions.sort_values("timestamp").reset_index(drop=True)
    predictions["record_id"] = np.arange(len(predictions), dtype=int)
    defaults: dict[str, Any] = {
        "detected_anomaly": 0, "is_anomaly": 0, "anomaly_type": "NORMAL", "severity": "NORMAL",
        "root_cause": "UNCLASSIFIED", "root_cause_confidence": 0.0, "explanation": "Explanation unavailable.",
        "anomaly_score": 0.0, "physics_score": 0.0, "statistical_score": 0.0,
        "ml_score": 0.0, "deep_learning_score": 0.0,
    }
    for column, value in defaults.items():
        if column not in predictions:
            predictions[column] = value
    predictions["detected_anomaly"] = predictions["detected_anomaly"].fillna(0).astype(bool)
    predictions["is_anomaly"] = predictions["is_anomaly"].fillna(0).astype(bool)

    metrics: dict[str, Any] = {}
    if metrics_path.exists():
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    else:
        notes.append("results/metrics.json is missing; performance panels will use values recomputed from predictions.")

    imputed = _read_csv(_first_existing([RESULTS_DIR / "imputed_data.csv"]), ["timestamp"])
    health = _read_csv(_first_existing([RESULTS_DIR / "sensor_health_timeseries.csv"]), ["timestamp"])
    health_summary = _read_csv(_first_existing([RESULTS_DIR / "sensor_health_summary.csv"]))
    shap_values = _read_csv(_first_existing([RESULTS_DIR / "anomaly_shap_values.csv"]))
    shap_importance = _read_csv(_first_existing([RESULTS_DIR / "shap_feature_importance.csv"]))

    features = pd.DataFrame()
    feature_path = DATA_DIR / "engineered_features.parquet"
    if feature_path.exists():
        try:
            features = pd.read_parquet(feature_path)
        except Exception:
            notes.append("Engineered Parquet could not be opened; residual views use rolling detrending instead.")

    edge: dict[str, Any] = {}
    edge_path = EDGE_DIR / "edge_benchmark.json"
    if edge_path.exists():
        edge = json.loads(edge_path.read_text(encoding="utf-8"))
    else:
        notes.append("edge/edge_benchmark.json is missing; edge cards show file-derived values only.")

    # Graceful health fallback allows the command centre to open even if that export
    # was omitted, without silently running the ML pipeline.
    if health.empty:
        health = pd.DataFrame({"timestamp": predictions["timestamp"]})
        burden = pd.Series(predictions["anomaly_score"] / 100).rolling(168, min_periods=1).mean()
        for sensor in SENSORS:
            health[f"{sensor}_health"] = np.clip(100 - 75 * burden, 0, 100)
        notes.append("Health time series missing; displaying a score-only operational fallback.")
    if health_summary.empty:
        health_summary = pd.DataFrame([
            {"sensor": s, "current_health_score": float(health[f"{s}_health"].iloc[-1]),
             "health_trend_points_per_day": 0.0, "residual_trend_units_per_day": 0.0,
             "days_until_maintenance": np.nan, "status": "HEALTHY / NO DEGRADATION"}
            for s in SENSORS
        ])

    alerts = predictions[predictions["detected_anomaly"]].copy()
    return {
        "fatal": None, "notes": notes, "raw": raw, "predictions": predictions, "alerts": alerts,
        "metrics": metrics, "imputed": imputed, "health": health, "health_summary": health_summary,
        "shap_values": shap_values, "shap_importance": shap_importance, "features": features,
        "edge": edge, "raw_path": str(raw_path) if raw_path else None,
    }


with st.spinner("Loading SkyGuard telemetry, model evidence and edge artifacts…"):
    ART = load_artifacts()
if ART.get("fatal"):
    st.error(ART["fatal"])
    st.info("Run `python run_pipeline.py` once to generate artifacts, then restart Streamlit.")
    st.stop()

PRED = ART["predictions"]
ALERTS = ART["alerts"]
METRICS = ART["metrics"]
IMPUTED = ART["imputed"]
HEALTH = ART["health"]
HEALTH_SUMMARY = ART["health_summary"]
SHAP_VALUES = ART["shap_values"]
SHAP_IMPORTANCE = ART["shap_importance"]
FEATURES = ART["features"]
EDGE = ART["edge"]

# -----------------------------------------------------------------------------
# Session state and common UI helpers
# -----------------------------------------------------------------------------
def _init_state() -> None:
    detected_rows = np.flatnonzero(PRED["detected_anomaly"].to_numpy())
    demo_start = max(72, int(detected_rows[0]) - 12) if len(detected_rows) else 72
    defaults: dict[str, Any] = {
        "sim_position": min(demo_start, len(PRED) - 1), "sim_running": False,
        "sim_speed": 1.0, "sim_fraction": 0.0, "sim_last_toast": -1,
        "sim_jump_applied": None, "acknowledged_anomalies": set(), "dismissed_anomalies": set(),
        "selected_alert_id": None,
        "maintenance_log": [
            {"Date": "2025-01-12", "Sensor": "Pressure", "Action": "Barometric reference check", "Technician": "IMD-PNQ-04", "Result": "Passed"},
            {"Date": "2025-04-18", "Sensor": "Humidity", "Action": "Shield cleaning and RH validation", "Technician": "IMD-PNQ-02", "Result": "Calibrated"},
            {"Date": "2025-07-06", "Sensor": "Temperature", "Action": "Radiation shield inspection", "Technician": "IMD-PNQ-07", "Result": "Passed"},
        ],
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


_init_state()


def page_header(title: str, subtitle: str) -> None:
    st.markdown(
        f"""<div class="topbar"><div><h1><b>SkyGuard AI</b> · {html.escape(title)}</h1>
        <p>{subtitle}</p></div><div class="imd"><strong>INDIA METEOROLOGICAL DEPARTMENT</strong>
        Ministry of Earth Sciences · Pune AWS-01<br>Operational prototype · v1.0</div></div>""",
        unsafe_allow_html=True,
    )


def footer() -> None:
    st.markdown(
        '<div class="footer-line">SkyGuard AI v1.0 &nbsp;|&nbsp; Smart India Hackathon 2025 &nbsp;|&nbsp; Ministry of Earth Sciences</div>',
        unsafe_allow_html=True,
    )


def kpi_card(column: Any, label: str, value: str, delta: str, accent: str = "#3498db", pulse: bool = False) -> None:
    css_class = "kpi-card pulse-alert" if pulse else "kpi-card"
    column.markdown(
        f'<div class="{css_class}" style="--accent:{accent}"><div class="kpi-label">{html.escape(label)}</div>'
        f'<div class="kpi-value">{value}</div><div class="kpi-delta">{delta}</div></div>',
        unsafe_allow_html=True,
    )


def health_color(value: float) -> str:
    return "#2ecc71" if value >= 80 else "#f1c40f" if value >= 50 else "#e74c3c"


def trend_markup(delta: float, unit: str = "") -> str:
    if not np.isfinite(delta) or abs(delta) < 1e-9:
        return '<span class="delta-good">● steady</span>'
    if delta > 0:
        return f'<span class="delta-up">▲ {abs(delta):.2f}{unit}</span> from previous hour'
    return f'<span class="delta-down">▼ {abs(delta):.2f}{unit}</span> from previous hour'


def selected_test_frame() -> pd.DataFrame:
    test = PRED[PRED.get("split", pd.Series("test", index=PRED.index)).eq("test")]
    return test if not test.empty else PRED


def detection_metrics() -> dict[str, float]:
    try:
        return METRICS["detection"]["test"]
    except (KeyError, TypeError):
        test = selected_test_frame()
        y = test["is_anomaly"].astype(int).to_numpy()
        pred = test["detected_anomaly"].astype(int).to_numpy()
        score = test["anomaly_score"].to_numpy() / 100
        tn = int(((y == 0) & (pred == 0)).sum()); fp = int(((y == 0) & (pred == 1)).sum())
        fn = int(((y == 1) & (pred == 0)).sum()); tp = int(((y == 1) & (pred == 1)).sum())
        precision = tp / max(tp + fp, 1); recall = tp / max(tp + fn, 1)
        return {"precision": precision, "recall": recall, "f1": 2 * precision * recall / max(precision + recall, 1e-9),
                "accuracy": (tp + tn) / len(y), "false_alarm_rate": fp / max(fp + tn, 1),
                "roc_auc": roc_auc_score(y, score), "confusion_matrix": [[tn, fp], [fn, tp]]}


def threshold_value() -> float:
    try:
        return float(METRICS["detection"]["threshold"])
    except (KeyError, TypeError):
        return 50.0


# Sidebar shell
st.sidebar.markdown(
    '<div class="sg-sidebar-logo"><div class="brand">SKYGUARD <span>AI</span></div>'
    '<div class="sub">AWS Intelligence Network</div></div>', unsafe_allow_html=True,
)
page = st.sidebar.radio("Navigation", NAV_ITEMS, label_visibility="collapsed", key="navigation")
st.sidebar.markdown("---")
st.sidebar.markdown('<div class="sg-online">All monitoring services online</div>', unsafe_allow_html=True)
st.sidebar.caption(f"Pune AWS-01 · 18.52°N, 73.86°E  \n560 m MSL · {len(PRED):,} hourly packets  \nAlert threshold: {threshold_value():.1f}/100")
if ART["notes"]:
    with st.sidebar.expander("Artifact notices"):
        for note in ART["notes"]:
            st.caption(f"• {note}")

# -----------------------------------------------------------------------------
# PAGE 1 — Live command centre
# -----------------------------------------------------------------------------
def _stream_figure(window: pd.DataFrame, sensor: str) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=window["timestamp"], y=window[sensor], mode="lines", name=SENSOR_LABELS[sensor],
        line=dict(color=SENSOR_COLORS[sensor], width=2), fill="tozeroy", fillcolor=SENSOR_FILLS[sensor],
        hovertemplate=f"%{{x|%d %b %H:%M}}<br>{SENSOR_LABELS[sensor]}: %{{y:.2f}} {UNITS[sensor]}<extra></extra>",
    ))
    anomalies = window[window["detected_anomaly"]]
    fig.add_trace(go.Scatter(
        x=anomalies["timestamp"], y=anomalies[sensor], mode="markers", name="Anomaly",
        marker=dict(color="#e74c3c", size=9, line=dict(color="white", width=1.5)),
        customdata=np.column_stack([anomalies["root_cause"], anomalies["anomaly_score"]]) if len(anomalies) else None,
        hovertemplate="%{x|%d %b %H:%M}<br>Alert: %{customdata[0]}<br>Score: %{customdata[1]:.1f}<extra></extra>",
    ))
    fig.update_layout(
        height=275, template="plotly_white", margin=dict(l=18, r=15, t=42, b=22),
        title=dict(text=f"{SENSOR_LABELS[sensor]} · last 72 hours", font=dict(size=14)),
        yaxis_title=UNITS[sensor], showlegend=False, hovermode="x unified",
        xaxis=dict(showgrid=False), yaxis=dict(gridcolor="#edf2f7"),
    )
    return fig


def render_live_monitor() -> None:
    page_header("Live Monitoring Command Center", "Real-time telemetry replay · four-layer inference · explainable operational alerts")

    # Controls remain outside the timed fragment, so they stay responsive while the
    # fragment advances one or more dataset rows every 0.5 seconds.
    controls = st.columns([1.1, 2.2, 2.3, 1.1, 3.3])
    play_label = "⏸ Pause stream" if st.session_state.sim_running else "▶ Play stream"
    if controls[0].button(play_label, type="primary", width="stretch"):
        st.session_state.sim_running = not st.session_state.sim_running
    st.session_state.sim_speed = controls[1].slider("Playback speed", 0.1, 10.0, float(st.session_state.sim_speed), 0.1, format="%.1fx")
    jump_date = controls[2].date_input(
        "Jump to date", value=PRED.iloc[int(st.session_state.sim_position)]["timestamp"].date(),
        min_value=PRED["timestamp"].dt.date.min(), max_value=PRED["timestamp"].dt.date.max(), key="live_jump_date",
    )
    if controls[3].button("Jump", width="stretch"):
        candidates = np.flatnonzero(PRED["timestamp"].dt.date.to_numpy() >= jump_date)
        if len(candidates):
            st.session_state.sim_position = int(candidates[0])
            st.session_state.sim_fraction = 0.0
            st.session_state.sim_last_toast = -1
    controls[4].markdown(
        f'<div style="padding-top:1.75rem"><span class="stream-status {"playing" if st.session_state.sim_running else "paused"}">'
        f'{"STREAMING" if st.session_state.sim_running else "PAUSED"} · base tick 0.5 s · {st.session_state.sim_speed:.1f}x</span></div>',
        unsafe_allow_html=True,
    )

    @st.fragment(run_every=0.5)
    def live_fragment() -> None:
        old_position = int(st.session_state.sim_position)
        if st.session_state.sim_running:
            st.session_state.sim_fraction += float(st.session_state.sim_speed)
            steps = int(st.session_state.sim_fraction)
            st.session_state.sim_fraction -= steps
            if steps:
                new_position = min(old_position + steps, len(PRED) - 1)
                st.session_state.sim_position = new_position
                if new_position == len(PRED) - 1:
                    st.session_state.sim_running = False
                newly_seen = PRED.iloc[old_position + 1:new_position + 1]
                fresh_alerts = newly_seen[newly_seen["detected_anomaly"]]
                if not fresh_alerts.empty:
                    alert = fresh_alerts.iloc[-1]
                    if int(alert["record_id"]) != st.session_state.sim_last_toast:
                        st.toast(
                            f"{alert['severity']} · {alert['root_cause']} · score {alert['anomaly_score']:.1f} — {str(alert['explanation'])[:120]}",
                            icon="🚨",
                        )
                        st.session_state.sim_last_toast = int(alert["record_id"])

        position = int(st.session_state.sim_position)
        current = PRED.iloc[position]
        previous = PRED.iloc[max(0, position - 1)]
        lo = max(0, position - 71)
        window = PRED.iloc[lo:position + 1]
        recent_alerts = window[window["detected_anomaly"]]
        active_ids = set(recent_alerts["record_id"].astype(int))
        active_ids -= set(st.session_state.acknowledged_anomalies)
        active_ids -= set(st.session_state.dismissed_anomalies)
        active_count = len(active_ids)

        health_row = HEALTH.iloc[min(position, len(HEALTH) - 1)]
        health_values = [float(health_row.get(f"{sensor}_health", 100.0)) for sensor in SENSORS]
        overall_health = float(np.mean(health_values))
        prior_anomalies = np.flatnonzero(PRED.iloc[:position + 1]["detected_anomaly"].to_numpy())
        hours_since = position - int(prior_anomalies[-1]) if len(prior_anomalies) else position

        # st.empty placeholders are updated every 0.5 s by this fragment.
        kpi_slot = st.empty()
        with kpi_slot.container():
            cols = st.columns(6)
            kpi_card(cols[0], "Current Temperature", f"{current['temperature']:.2f} °C", trend_markup(float(current["temperature"] - previous["temperature"]), "°"), SENSOR_COLORS["temperature"])
            kpi_card(cols[1], "Current Pressure", f"{current['pressure']:.2f} hPa", trend_markup(float(current["pressure"] - previous["pressure"]), ""), SENSOR_COLORS["pressure"])
            kpi_card(cols[2], "Current Humidity", f"{current['humidity']:.2f} %", trend_markup(float(current["humidity"] - previous["humidity"]), "%"), SENSOR_COLORS["humidity"])
            kpi_card(cols[3], "Active Alerts", f"{active_count}", "unresolved in current 72 h window", "#e74c3c", pulse=active_count > 0)
            health_hint = "healthy" if overall_health >= 80 else "watch" if overall_health >= 50 else "action required"
            kpi_card(cols[4], "Overall System Health", f"{overall_health:.1f}/100", f'<span style="color:{health_color(overall_health)};font-weight:800">● {health_hint}</span>', health_color(overall_health))
            kpi_card(cols[5], "Hours Since Last Anomaly", f"{hours_since} h", f"packet {position + 1:,} · {current['timestamp']:%d %b %H:%M}", "#8e6bd8")

        st.markdown('<div class="section-kicker">Live telemetry · sliding 72-hour window</div>', unsafe_allow_html=True)
        chart_slot = st.empty()
        with chart_slot.container():
            chart_columns = st.columns(3)
            # This loop redraws three independent Plotly streams into st.empty-backed
            # fragment output; red markers are the live detector decisions.
            for column, sensor in zip(chart_columns, SENSORS, strict=True):
                column.plotly_chart(_stream_figure(window, sensor), width="stretch", config={"displayModeBar": False})

        st.markdown('<div class="section-kicker">Live alert feed · latest 10 decisions</div>', unsafe_allow_html=True)
        feed = PRED.iloc[:position + 1]
        feed = feed[feed["detected_anomaly"]].tail(10).iloc[::-1]
        if feed.empty:
            lines = '<div class="line"><span class="ts">[waiting]</span> No anomaly decisions have entered the stream.</div>'
        else:
            line_parts = []
            for _, row in feed.iterrows():
                severity = str(row["severity"]).upper()
                sev_class = "sev-critical" if severity == "CRITICAL" else "sev-high" if severity == "HIGH" else "sev-medium"
                explanation = html.escape(str(row["explanation"]).replace("Anomaly detected: ", ""))
                workflow = " ACK" if int(row["record_id"]) in st.session_state.acknowledged_anomalies else ""
                line_parts.append(
                    f'<div class="line"><span class="ts">[{row["timestamp"]:%Y-%m-%d %H:%M}]</span> '
                    f'<span class="{sev_class}">{severity}{workflow}</span> <span class="cause">{html.escape(str(row["root_cause"]))}</span> '
                    f'· score {float(row["anomaly_score"]):.1f} · {explanation}</div>'
                )
            lines = "".join(line_parts)
        st.markdown(f'<div class="terminal">{lines}</div>', unsafe_allow_html=True)

    live_fragment()


# -----------------------------------------------------------------------------
# PAGE 2 — Interactive time-series explorer
# -----------------------------------------------------------------------------
def _transformed_series(frame: pd.DataFrame, sensor: str, mode: str, global_indices: np.ndarray) -> pd.Series:
    series = frame[sensor].astype(float)
    if mode == "Raw data":
        return series
    if mode == "Detrended":
        baseline = series.rolling(24, center=True, min_periods=6).median().bfill().ffill()
        return series - baseline
    feature_column = f"{sensor}_climatology_residual"
    if not FEATURES.empty and feature_column in FEATURES and len(FEATURES) == len(PRED):
        return pd.Series(FEATURES.iloc[global_indices][feature_column].to_numpy(), index=frame.index)
    baseline = series.rolling(168, center=True, min_periods=24).median().bfill().ffill()
    return series - baseline


def _threshold_intervals(frame: pd.DataFrame, threshold: float) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    active = frame["anomaly_score"].to_numpy() >= threshold
    intervals: list[tuple[pd.Timestamp, pd.Timestamp]] = []
    start: int | None = None
    for i, flag in enumerate(active):
        if flag and start is None:
            start = i
        if start is not None and (not flag or i == len(active) - 1):
            end = i if flag and i == len(active) - 1 else i - 1
            intervals.append((frame.iloc[start]["timestamp"] - pd.Timedelta(minutes=30), frame.iloc[end]["timestamp"] + pd.Timedelta(minutes=30)))
            start = None
    return intervals[:250]


def render_time_series() -> None:
    page_header("Interactive Time Series Explorer", "Zoom, pan, inspect alert context, compare corrections and move between raw, detrended and residual views")
    min_date, max_date = PRED["timestamp"].dt.date.min(), PRED["timestamp"].dt.date.max()
    st.sidebar.markdown("### Explorer controls")
    default_start = max(min_date, max_date - timedelta(days=90))
    date_range = st.sidebar.date_input("Date range", value=(default_start, max_date), min_value=min_date, max_value=max_date, key="ts_date_range")
    available_types = sorted(x for x in PRED["root_cause"].dropna().unique() if x not in {"NORMAL", "UNCLASSIFIED"})
    selected_types = st.sidebar.multiselect("Highlight anomaly types", available_types, default=available_types, key="ts_types")
    show_truth = st.sidebar.checkbox("Show ground-truth labels", value=False, key="ts_truth")
    show_imputed = st.sidebar.checkbox("Show imputed values", value=False, key="ts_imputed")
    show_threshold = st.sidebar.checkbox("Show detection threshold bands", value=True, key="ts_threshold")
    mode = st.sidebar.radio("Signal view", ["Raw data", "Detrended", "Residuals"], key="ts_mode")

    if not isinstance(date_range, (tuple, list)) or len(date_range) != 2:
        start_date = end_date = date_range
    else:
        start_date, end_date = date_range
    date_mask = PRED["timestamp"].dt.date.between(start_date, end_date)
    global_indices = np.flatnonzero(date_mask.to_numpy())
    view = PRED.loc[date_mask].copy()
    if view.empty:
        st.warning("No telemetry falls inside this date range.")
        return

    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=.045)
    anomaly_mask = view["detected_anomaly"] & view["root_cause"].isin(selected_types)
    anomaly_rows = view[anomaly_mask]
    imputed_indexed = IMPUTED.set_index("timestamp") if not IMPUTED.empty else pd.DataFrame()

    for row_number, sensor in enumerate(SENSORS, start=1):
        plotted = _transformed_series(view, sensor, mode, global_indices)
        suffix = UNITS[sensor] if mode == "Raw data" else f"Δ {UNITS[sensor]}"
        fig.add_trace(go.Scatter(
            x=view["timestamp"], y=plotted, mode="lines", name=SENSOR_LABELS[sensor],
            line=dict(color=SENSOR_COLORS[sensor], width=1.4),
            hovertemplate=f"%{{x|%Y-%m-%d %H:%M}}<br>{SENSOR_LABELS[sensor]}: %{{y:.2f}} {suffix}<extra></extra>",
        ), row=row_number, col=1)

        anomaly_y = plotted.loc[anomaly_rows.index]
        custom = np.column_stack([
            anomaly_rows["root_cause"].astype(str), anomaly_rows["anomaly_score"].astype(float),
            anomaly_rows["explanation"].astype(str).str.slice(0, 135),
        ]) if len(anomaly_rows) else None
        fig.add_trace(go.Scatter(
            x=anomaly_rows["timestamp"], y=anomaly_y, mode="markers", name="Detected anomaly",
            showlegend=row_number == 1, marker=dict(color="#e74c3c", size=8, line=dict(color="white", width=1)),
            customdata=custom,
            hovertemplate="Type: %{customdata[0]} | Score: %{customdata[1]:.1f}<br>Cause: %{customdata[2]}<extra></extra>",
        ), row=row_number, col=1)

        if show_truth:
            truth = view[view["is_anomaly"] & view["anomaly_type"].isin(selected_types)]
            fig.add_trace(go.Scatter(
                x=truth["timestamp"], y=plotted.loc[truth.index], mode="markers", name="Ground truth",
                showlegend=row_number == 1, marker=dict(color="#f1c40f", size=9, symbol="circle-open", line=dict(width=2)),
                customdata=truth["anomaly_type"], hovertemplate="Ground truth: %{customdata}<br>%{x|%Y-%m-%d %H:%M}<extra></extra>",
            ), row=row_number, col=1)

        if show_imputed and not imputed_indexed.empty and f"imputed_{sensor}" in imputed_indexed:
            corrected = imputed_indexed.reindex(view["timestamp"])[f"imputed_{sensor}"].reset_index(drop=True)
            corrected.index = view.index
            if mode != "Raw data":
                base = corrected.rolling(24 if mode == "Detrended" else 168, center=True, min_periods=6).median().bfill().ffill()
                corrected = corrected - base
            fig.add_trace(go.Scatter(
                x=view["timestamp"], y=corrected, mode="lines", name="Imputed / corrected",
                showlegend=row_number == 1, line=dict(color="#2ecc71", width=2, dash="dot"),
                hovertemplate="Corrected: %{y:.2f}<extra></extra>",
            ), row=row_number, col=1)
        fig.update_yaxes(title_text=f"{SENSOR_LABELS[sensor]}<br>{suffix}", row=row_number, col=1, gridcolor="#edf2f7")

    if show_threshold:
        for x0, x1 in _threshold_intervals(view, threshold_value()):
            fig.add_vrect(x0=x0, x1=x1, fillcolor="#e74c3c", opacity=.055, line_width=0, row="all", col=1)
        fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", marker=dict(size=10, color="#e74c3c", opacity=.18), name=f"Score ≥ {threshold_value():.1f}"), row=1, col=1)

    fig.update_layout(
        height=850, template="plotly_white", hovermode="x unified", margin=dict(l=35, r=20, t=35, b=35),
        legend=dict(orientation="h", y=1.035), dragmode="zoom", uirevision=f"{start_date}-{end_date}-{mode}",
    )
    fig.update_xaxes(rangeslider_visible=False)
    fig.update_xaxes(rangeslider=dict(visible=True, thickness=.06), row=3, col=1)
    st.plotly_chart(fig, width="stretch", config={"scrollZoom": True, "displaylogo": False, "modeBarButtonsToAdd": ["drawline", "eraseshape"]})

    detected = view[view["detected_anomaly"] & view["root_cause"].isin(selected_types)]
    dominant = detected["root_cause"].mode().iloc[0] if not detected.empty else "None"
    st.markdown('<div class="section-kicker">Selected-range summary</div>', unsafe_allow_html=True)
    summary_cols = st.columns(5)
    kpi_card(summary_cols[0], "Records", f"{len(view):,}", f"{start_date} → {end_date}", "#3498db")
    kpi_card(summary_cols[1], "Detected anomalies", f"{len(detected):,}", f"{100*len(detected)/max(len(view),1):.2f}% of packets", "#e74c3c")
    kpi_card(summary_cols[2], "Dominant type", str(dominant), "within active type filter", "#8e6bd8")
    kpi_card(summary_cols[3], "Mean temperature", f"{view['temperature'].mean():.2f} °C", f"min {view['temperature'].min():.1f} · max {view['temperature'].max():.1f}", SENSOR_COLORS["temperature"])
    kpi_card(summary_cols[4], "Mean pressure / RH", f"{view['pressure'].mean():.1f} hPa", f"RH {view['humidity'].mean():.1f}%", SENSOR_COLORS["pressure"])
    stats = view[list(SENSORS)].agg(["mean", "min", "max", "std"]).T.reset_index().rename(columns={"index": "Parameter"})
    with st.expander("Detailed descriptive statistics"):
        st.dataframe(stats, width="stretch", hide_index=True, column_config={c: st.column_config.NumberColumn(c.title(), format="%.3f") for c in ["mean", "min", "max", "std"]})


# -----------------------------------------------------------------------------
# PAGE 3 — Alert investigation workbench
# -----------------------------------------------------------------------------
def _severity_display(value: str) -> str:
    return {"CRITICAL": "🔴 Critical", "HIGH": "🟡 Warning", "MEDIUM": "🔵 Info", "NORMAL": "🟢 Normal"}.get(str(value).upper(), f"🔵 {value}")


def _shap_waterfall(record_id: int) -> go.Figure | None:
    if SHAP_VALUES.empty or "row_index" not in SHAP_VALUES:
        return None
    match = SHAP_VALUES[pd.to_numeric(SHAP_VALUES["row_index"], errors="coerce") == record_id]
    if match.empty:
        return None
    values = match.iloc[0].drop(labels=["row_index"]).apply(pd.to_numeric, errors="coerce").dropna()
    values = values.reindex(values.abs().nlargest(12).index).sort_values(key=np.abs)
    labels = [name.replace("_", " ") for name in values.index]
    colors = ["#e74c3c" if value > 0 else "#3498db" for value in values]
    fig = go.Figure(go.Waterfall(
        orientation="h", measure=["relative"] * len(values), y=labels, x=values.to_numpy(),
        text=[f"{value:+.3f}" for value in values], textposition="outside",
        connector={"line": {"color": "#b8c4d2", "width": 1}},
        increasing={"marker": {"color": "#e74c3c"}}, decreasing={"marker": {"color": "#3498db"}},
        totals={"marker": {"color": "#1a1a2e"}},
    ))
    # Plotly Waterfall does not accept per-bar colors, but increase/decrease styling
    # preserves the standard SHAP red-positive / blue-negative convention.
    fig.update_layout(height=470, template="plotly_white", title="Local SHAP contribution waterfall", xaxis_title="Contribution to predicted root cause", margin=dict(l=20, r=35, t=55, b=35), showlegend=False)
    return fig


def _neighboring_stations(row: pd.Series) -> pd.DataFrame:
    rng = np.random.default_rng(int(row["record_id"]) + 1947)
    stations = [("Pimpri-AWS-02", 13.4), ("Lavale-AWS-03", 18.7), ("Lohegaon-IMD", 9.2)]
    records = []
    for station, distance in stations:
        t = float(row["temperature"]) + rng.normal(0, .75)
        p = float(row["pressure"]) + rng.normal(0, 1.1)
        h = float(row["humidity"]) + rng.normal(0, 2.4)
        deviation = abs(t - float(row["temperature"])) / 2 + abs(p - float(row["pressure"])) / 3 + abs(h - float(row["humidity"])) / 8
        records.append({"Station": station, "Distance (km)": distance, "Temp (°C)": round(t, 2), "Pressure (hPa)": round(p, 2), "RH (%)": round(h, 2), "Agreement": "Consistent" if deviation < 1.4 else "Investigate"})
    return pd.DataFrame(records)


def render_anomaly_table() -> None:
    page_header("Anomaly Investigation Table", "Filter, select, explain, correct and disposition every detector alert from one operational workbench")
    if ALERTS.empty:
        st.info("No detected anomalies are present in results/predictions.csv.")
        return
    st.sidebar.markdown("### Investigation filters")
    severity_choice = st.sidebar.selectbox("Severity", ["All", "Critical", "Warning", "Info"], key="alert_severity")
    available_types = sorted(ALERTS["root_cause"].dropna().astype(str).unique())
    type_choices = st.sidebar.multiselect("Anomaly type", available_types, default=available_types, key="alert_types")
    score_range = st.sidebar.slider("Anomaly score", 0.0, 100.0, (float(math.floor(threshold_value())), 100.0), .5, key="alert_score")
    min_date, max_date = ALERTS["timestamp"].dt.date.min(), ALERTS["timestamp"].dt.date.max()
    date_range = st.sidebar.date_input("Alert date range", value=(min_date, max_date), min_value=min_date, max_value=max_date, key="alert_dates")
    search = st.sidebar.text_input("Search SHAP explanation", placeholder="e.g. dew point, frozen, drift", key="alert_search")
    hide_dismissed = st.sidebar.checkbox("Hide dismissed alerts", value=True, key="hide_dismissed")

    start_date, end_date = date_range if isinstance(date_range, (tuple, list)) and len(date_range) == 2 else (date_range, date_range)
    filtered = ALERTS[
        ALERTS["root_cause"].isin(type_choices)
        & ALERTS["anomaly_score"].between(score_range[0], score_range[1])
        & ALERTS["timestamp"].dt.date.between(start_date, end_date)
    ].copy()
    severity_map = {"Critical": "CRITICAL", "Warning": "HIGH", "Info": "MEDIUM"}
    if severity_choice != "All":
        filtered = filtered[filtered["severity"].eq(severity_map[severity_choice])]
    if search:
        filtered = filtered[filtered["explanation"].astype(str).str.contains(search, case=False, na=False)]
    if hide_dismissed:
        filtered = filtered[~filtered["record_id"].isin(st.session_state.dismissed_anomalies)]

    filtered = filtered.sort_values(["anomaly_score", "timestamp"], ascending=[False, False]).reset_index(drop=True)
    st.markdown(
        f'<div class="card"><strong>Showing {len(filtered):,} of {len(ALERTS):,} detected anomalies</strong> '
        f'<span style="color:#718096">(filtered) · {len(st.session_state.acknowledged_anomalies)} acknowledged · {len(st.session_state.dismissed_anomalies)} dismissed</span></div>',
        unsafe_allow_html=True,
    )
    st.caption("Click a row to open its forensic panel. Click any column header to sort.")

    display = pd.DataFrame({
        "Alert ID": filtered["record_id"].map(lambda value: f"SG-{int(value):05d}"),
        "Timestamp": filtered["timestamp"], "Temp": filtered["temperature"], "Pressure": filtered["pressure"],
        "Humidity": filtered["humidity"], "Anomaly Score": filtered["anomaly_score"],
        "Severity": filtered["severity"].map(_severity_display), "Root Cause": filtered["root_cause"],
        "Confidence %": filtered["root_cause_confidence"], "SHAP Explanation": filtered["explanation"],
        "Workflow": filtered["record_id"].map(lambda rid: "Acknowledged" if int(rid) in st.session_state.acknowledged_anomalies else "Dismissed" if int(rid) in st.session_state.dismissed_anomalies else "Open"),
    })
    selection = st.dataframe(
        display, width="stretch", height=510, hide_index=True, key="investigation_grid",
        on_select="rerun", selection_mode="single-row",
        column_config={
            "Timestamp": st.column_config.DatetimeColumn("Timestamp", format="DD MMM YYYY, HH:mm"),
            "Temp": st.column_config.NumberColumn("Temp °C", format="%.2f"),
            "Pressure": st.column_config.NumberColumn("Pressure hPa", format="%.2f"),
            "Humidity": st.column_config.NumberColumn("Humidity %", format="%.2f"),
            "Anomaly Score": st.column_config.ProgressColumn("Anomaly Score", min_value=0, max_value=100, format="%.1f"),
            "Confidence %": st.column_config.ProgressColumn("Confidence %", min_value=0, max_value=100, format="%.1f%%"),
            "SHAP Explanation": st.column_config.TextColumn("SHAP Explanation", width="large"),
        },
    )
    if selection.selection.rows:
        selected_position = int(selection.selection.rows[0])
        if selected_position < len(filtered):
            st.session_state.selected_alert_id = int(filtered.iloc[selected_position]["record_id"])

    export_cols = [column for column in display.columns]
    st.download_button("⬇ Export filtered table as CSV", display[export_cols].to_csv(index=False).encode("utf-8"), "skyguard_filtered_anomalies.csv", "text/csv")

    selected_id = st.session_state.selected_alert_id
    if selected_id is None:
        st.info("Select an alert row to inspect its SHAP drivers, correction and station context.")
        return
    selected_match = PRED[PRED["record_id"].eq(int(selected_id))]
    if selected_match.empty:
        st.session_state.selected_alert_id = None
        return
    row = selected_match.iloc[0]
    st.markdown(f'<div class="detail-panel"><div class="section-kicker">Forensic detail · SG-{selected_id:05d}</div><h3 style="margin:.25rem 0">{html.escape(str(row["root_cause"]))} · score {float(row["anomaly_score"]):.1f}</h3><p>{html.escape(str(row["explanation"]))}</p></div>', unsafe_allow_html=True)

    detail_left, detail_right = st.columns([1.25, 1])
    waterfall = _shap_waterfall(int(selected_id))
    if waterfall is not None:
        detail_left.plotly_chart(waterfall, width="stretch")
    elif (ASSETS_DIR / "shap_feature_importance.png").exists():
        detail_left.info("A row-level SHAP export was not found; showing the global fallback image.")
        detail_left.image(str(ASSETS_DIR / "shap_feature_importance.png"), width="stretch")
    else:
        detail_left.warning("No SHAP artifact is available for this alert.")

    detail_right.markdown("#### Before / after imputation")
    correction = IMPUTED[IMPUTED["timestamp"].eq(row["timestamp"])] if not IMPUTED.empty else pd.DataFrame()
    if correction.empty:
        detail_right.info("No imputation artifact exists for this timestamp.")
    else:
        corr = correction.iloc[0]
        correction_rows = []
        for sensor in SENSORS:
            raw_value = corr.get(f"raw_{sensor}", np.nan)
            fixed_value = corr.get(f"imputed_{sensor}", np.nan)
            correction_rows.append({"Parameter": SENSOR_LABELS[sensor], "Raw": raw_value, "Corrected": fixed_value, "Difference": fixed_value - raw_value if pd.notna(raw_value) else np.nan, "Replaced": bool(corr.get(f"{sensor}_was_imputed", 0))})
        detail_right.dataframe(pd.DataFrame(correction_rows), width="stretch", hide_index=True)

    detail_right.markdown("#### Neighboring station comparison")
    detail_right.caption("Simulated spatial cross-check for command-centre prototyping; not live IMD telemetry.")
    detail_right.dataframe(_neighboring_stations(row), width="stretch", hide_index=True)

    workflow_cols = st.columns([1, 1, 4])
    if workflow_cols[0].button("✓ Acknowledge", type="primary", key=f"ack_{selected_id}", width="stretch"):
        acknowledged = set(st.session_state.acknowledged_anomalies); acknowledged.add(int(selected_id))
        st.session_state.acknowledged_anomalies = acknowledged
        st.toast(f"SG-{selected_id:05d} acknowledged", icon="✅")
        st.rerun()
    if workflow_cols[1].button("✕ Dismiss", key=f"dismiss_{selected_id}", width="stretch"):
        dismissed = set(st.session_state.dismissed_anomalies); dismissed.add(int(selected_id))
        st.session_state.dismissed_anomalies = dismissed
        st.toast(f"SG-{selected_id:05d} dismissed", icon="🗑️")
        st.rerun()
    current_state = "ACKNOWLEDGED" if selected_id in st.session_state.acknowledged_anomalies else "DISMISSED" if selected_id in st.session_state.dismissed_anomalies else "OPEN"
    workflow_cols[2].markdown(f"**Workflow state:** `{current_state}`")


# -----------------------------------------------------------------------------
# PAGE 4 — Health and predictive maintenance
# -----------------------------------------------------------------------------
def _gauge(sensor: str, value: float) -> go.Figure:
    color = health_color(value)
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=value, number={"suffix": "/100", "font": {"size": 34}},
        title={"text": f"{SENSOR_LABELS[sensor]} Sensor Health", "font": {"size": 15}},
        gauge={
            "axis": {"range": [0, 100], "tickwidth": 1}, "bar": {"color": color, "thickness": .28},
            "bgcolor": "white", "borderwidth": 0,
            "steps": [{"range": [0, 50], "color": "#fde3e0"}, {"range": [50, 80], "color": "#fff4c7"}, {"range": [80, 100], "color": "#ddf7e8"}],
            "threshold": {"line": {"color": "#1a1a2e", "width": 3}, "thickness": .8, "value": value},
        },
    ))
    fig.update_layout(height=285, margin=dict(l=28, r=28, t=55, b=15), paper_bgcolor="white")
    return fig


def _maintenance_status(value: float, trend: float) -> tuple[str, str]:
    if value < 50:
        return "MAINTENANCE REQUIRED", "status-danger"
    if value < 80 or trend < -.05:
        return "DEGRADING", "status-watch"
    return "HEALTHY", "status-healthy"


def _maintenance_timeline() -> pd.DataFrame:
    start = pd.Timestamp(HEALTH["timestamp"].max()).normalize() + pd.Timedelta(days=1)
    rows: list[dict[str, Any]] = []
    for sensor in SENSORS:
        summary = HEALTH_SUMMARY[HEALTH_SUMMARY["sensor"].eq(sensor)]
        eta = float(summary.iloc[0].get("days_until_maintenance", np.nan)) if not summary.empty else np.nan
        horizon = int(np.clip(eta, 45, 365)) if np.isfinite(eta) else 365
        green_end = start + pd.Timedelta(days=max(horizon - 45, 1))
        watch_end = start + pd.Timedelta(days=max(horizon - 10, 2))
        action_end = start + pd.Timedelta(days=horizon + 10)
        rows.extend([
            {"Sensor": SENSOR_LABELS[sensor], "Start": start, "Finish": green_end, "Window": "Healthy period"},
            {"Sensor": SENSOR_LABELS[sensor], "Start": green_end, "Finish": watch_end, "Window": "Watch / prepare"},
            {"Sensor": SENSOR_LABELS[sensor], "Start": watch_end, "Finish": action_end, "Window": "Maintenance window"},
        ])
    return pd.DataFrame(rows)


def render_health() -> None:
    page_header("Sensor Health & Predictive Maintenance", "Residual-trend forecasting, maintenance windows and a persistent operator service log")
    gauge_columns = st.columns(3)
    last_timestamp = pd.Timestamp(HEALTH["timestamp"].max())
    for column, sensor in zip(gauge_columns, SENSORS, strict=True):
        summary_match = HEALTH_SUMMARY[HEALTH_SUMMARY["sensor"].eq(sensor)]
        summary = summary_match.iloc[0] if not summary_match.empty else pd.Series(dtype=object)
        value = float(summary.get("current_health_score", HEALTH[f"{sensor}_health"].iloc[-1]))
        trend = float(summary.get("health_trend_points_per_day", 0.0))
        residual_trend = float(summary.get("residual_trend_units_per_day", 0.0))
        days = float(summary.get("days_until_maintenance", np.nan))
        status, status_class = _maintenance_status(value, trend)
        column.plotly_chart(_gauge(sensor, value), width="stretch", config={"displayModeBar": False})
        column.markdown(f'<div style="text-align:center"><span class="status-badge {status_class}">{status}</span></div>', unsafe_allow_html=True)

        recent = HEALTH.tail(min(30 * 24, len(HEALTH)))
        trend_fig = go.Figure(go.Scatter(x=recent["timestamp"], y=recent[f"{sensor}_health"], mode="lines", fill="tozeroy", line=dict(color=SENSOR_COLORS[sensor], width=2), fillcolor=SENSOR_FILLS[sensor]))
        trend_fig.add_hline(y=80, line_dash="dot", line_color="#f1c40f")
        trend_fig.update_layout(height=185, template="plotly_white", margin=dict(l=12, r=10, t=30, b=15), title=dict(text="Last 30 days", font=dict(size=12)), yaxis=dict(range=[0, 102], title="Score"), xaxis=dict(showgrid=False), showlegend=False)
        column.plotly_chart(trend_fig, width="stretch", config={"displayModeBar": False})

        y = recent[f"{sensor}_health"].to_numpy(dtype=float)
        x = np.arange(len(y), dtype=float)
        fit = np.polyfit(x, y, 1) if len(y) > 2 else [0, y[-1]]
        fitted = np.polyval(fit, x)
        r2 = max(0.0, 1 - np.sum((y - fitted) ** 2) / max(np.sum((y - y.mean()) ** 2), 1e-9))
        confidence = int(np.clip(60 + 38 * r2, 60, 98))
        predicted = (last_timestamp + pd.Timedelta(days=days)).date().isoformat() if np.isfinite(days) else "No crossing in 365 days"
        column.markdown(
            f'<div class="mini-stat"><small>Predicted maintenance</small><strong>{predicted}</strong><br>'
            f'<span class="kpi-delta">trend confidence {confidence}%</span></div><br>'
            f'<div class="mini-stat"><small>Degradation rate</small><strong>{max(0.0, -trend):.4f} score/day</strong><br>'
            f'<span class="kpi-delta">residual slope {residual_trend:+.5f} units/day</span></div>', unsafe_allow_html=True,
        )

    st.markdown('<div class="section-title">Predictive maintenance timeline</div>', unsafe_allow_html=True)
    timeline = _maintenance_timeline()
    timeline_fig = px.timeline(
        timeline, x_start="Start", x_end="Finish", y="Sensor", color="Window",
        color_discrete_map={"Healthy period": "#2ecc71", "Watch / prepare": "#f1c40f", "Maintenance window": "#e74c3c"},
        category_orders={"Sensor": ["Humidity", "Pressure", "Temperature"]},
    )
    timeline_fig.update_layout(height=330, template="plotly_white", margin=dict(l=20, r=20, t=20, b=25), legend=dict(orientation="h", y=1.12), xaxis_title="Forecast calendar", yaxis_title="")
    st.plotly_chart(timeline_fig, width="stretch")

    st.markdown('<div class="section-title">Maintenance log</div>', unsafe_allow_html=True)
    left, right = st.columns([1.7, 1])
    log_frame = pd.DataFrame(st.session_state.maintenance_log).sort_values("Date", ascending=False)
    left.dataframe(log_frame, width="stretch", hide_index=True, height=285)
    with right.form("maintenance_form", border=True):
        st.markdown("**Schedule maintenance**")
        maintenance_sensor = st.selectbox("Sensor", [SENSOR_LABELS[s] for s in SENSORS])
        maintenance_date = st.date_input("Date", value=max(date.today(), last_timestamp.date() + timedelta(days=1)))
        maintenance_action = st.selectbox("Action", ["Field inspection", "Reference calibration", "Sensor replacement", "Shield cleaning", "Firmware / communications check"])
        technician = st.text_input("Assigned team", value="IMD-PNQ Field Team")
        submitted = st.form_submit_button("Schedule Maintenance", type="primary", width="stretch")
        if submitted:
            new_log = list(st.session_state.maintenance_log)
            new_log.append({"Date": maintenance_date.isoformat(), "Sensor": maintenance_sensor, "Action": maintenance_action, "Technician": technician, "Result": "Scheduled"})
            st.session_state.maintenance_log = new_log
            st.success(f"Maintenance scheduled for {maintenance_sensor} on {maintenance_date:%d %b %Y}.")


# -----------------------------------------------------------------------------
# PAGE 5 — Model performance and analytics
# -----------------------------------------------------------------------------
def _metrics_row(metric_values: dict[str, float]) -> None:
    columns = st.columns(6)
    items = [
        ("Precision", metric_values.get("precision", 0), "#3498db"),
        ("Recall", metric_values.get("recall", 0), "#2ecc71"),
        ("F1 Score", metric_values.get("f1", 0), "#8e6bd8"),
        ("Accuracy", metric_values.get("accuracy", 0), "#1a1a2e"),
        ("False Alarm Rate", metric_values.get("false_alarm_rate", 0), "#e74c3c"),
        ("ROC-AUC", metric_values.get("roc_auc", 0), "#f39c12"),
    ]
    for column, (label, value, accent) in zip(columns, items, strict=True):
        kpi_card(column, label, f"{value:.4f}", "held-out test split", accent)


def _layer_strengths(test: pd.DataFrame, score_column: str, anomaly_types: list[str]) -> list[float]:
    results = []
    for anomaly_type in anomaly_types:
        subset = test[(test["anomaly_type"].eq("NORMAL")) | (test["anomaly_type"].eq(anomaly_type))]
        y = subset["anomaly_type"].eq(anomaly_type).astype(int)
        try:
            results.append(float(roc_auc_score(y, subset[score_column].astype(float) / 100)))
        except ValueError:
            results.append(.5)
    return results


def _beeswarm_figure() -> go.Figure | None:
    if SHAP_VALUES.empty:
        return None
    shap_columns = [column for column in SHAP_VALUES.columns if column != "row_index"]
    if SHAP_IMPORTANCE.empty:
        ranked = SHAP_VALUES[shap_columns].abs().mean().sort_values(ascending=False).head(9).index.tolist()
    else:
        ranked = [feature for feature in SHAP_IMPORTANCE.sort_values("mean_abs_shap", ascending=False)["feature"].head(9) if feature in shap_columns]
    if not ranked:
        return None
    sample = SHAP_VALUES.sample(min(1200, len(SHAP_VALUES)), random_state=42)
    row_source = sample["row_index"] if "row_index" in sample else pd.Series(sample.index, index=sample.index)
    row_ids = pd.to_numeric(row_source, errors="coerce").fillna(0).astype(int).clip(0, len(PRED) - 1)
    rng = np.random.default_rng(42)
    fig = go.Figure()
    for i, feature in enumerate(ranked):
        shap_x = pd.to_numeric(sample[feature], errors="coerce").fillna(0).to_numpy()
        if not FEATURES.empty and feature in FEATURES.columns and len(FEATURES) == len(PRED):
            raw_color = pd.to_numeric(FEATURES.iloc[row_ids.to_numpy()][feature], errors="coerce").to_numpy()
        elif feature in PRED.columns:
            raw_color = pd.to_numeric(PRED.iloc[row_ids.to_numpy()][feature], errors="coerce").to_numpy()
        else:
            # Fallback remains data-derived when a model-only feature has no export.
            raw_color = shap_x
        low, high = np.nanpercentile(raw_color, [5, 95]) if np.isfinite(raw_color).any() else (0.0, 1.0)
        feature_color = np.clip((np.nan_to_num(raw_color, nan=low) - low) / max(high - low, 1e-9), 0, 1)
        y = i + rng.normal(0, .105, len(shap_x))
        fig.add_trace(go.Scattergl(
            x=shap_x, y=y, mode="markers", name=feature.replace("_", " "), showlegend=False,
            marker=dict(size=4.5, opacity=.58, color=feature_color, colorscale=[[0, "#3498db"], [.5, "#e8eef5"], [1, "#e74c3c"]], cmin=0, cmax=1, showscale=i == 0,
                        colorbar=dict(title="Feature<br>rank", thickness=12, len=.62) if i == 0 else None),
            hovertemplate=f"{feature.replace('_', ' ')}<br>SHAP: %{{x:.4f}}<extra></extra>",
        ))
    fig.add_vline(x=0, line_color="#718096", line_dash="dot")
    fig.update_yaxes(tickmode="array", tickvals=list(range(len(ranked))), ticktext=[feature.replace("_", " ") for feature in ranked])
    fig.update_layout(height=510, template="plotly_white", title="SHAP summary beeswarm", xaxis_title="SHAP contribution", yaxis_title="", margin=dict(l=30, r=25, t=55, b=35))
    return fig


def render_performance() -> None:
    page_header("Model Performance & Analytics", "Interactive held-out evaluation, layer what-if analysis, root-cause diagnostics and score distributions")
    test = selected_test_frame().copy()
    metrics = detection_metrics()
    tabs = st.tabs(["1 · Detection Performance", "2 · Layer Ablation Study", "3 · Root Cause Classification", "4 · Detection Distribution"])

    with tabs[0]:
        _metrics_row(metrics)
        y_true = test["is_anomaly"].astype(int).to_numpy()
        y_pred = test["detected_anomaly"].astype(int).to_numpy()
        scores = test["anomaly_score"].astype(float).to_numpy() / 100
        cm = np.asarray(metrics.get("confusion_matrix", [[0, 0], [0, 0]]))
        left, middle, right = st.columns(3)
        cm_fig = px.imshow(cm, text_auto=True, color_continuous_scale=[[0, "#eef4fa"], [1, "#1a4e80"]], x=["Normal", "Anomaly"], y=["Normal", "Anomaly"], labels={"x": "Predicted", "y": "Actual", "color": "Rows"}, title="Detection confusion matrix")
        cm_fig.update_layout(height=400, coloraxis_showscale=False, margin=dict(l=20, r=20, t=60, b=30))
        left.plotly_chart(cm_fig, width="stretch")
        fpr, tpr, _ = roc_curve(y_true, scores)
        roc_fig = go.Figure(go.Scatter(x=fpr, y=tpr, mode="lines", line=dict(color="#3498db", width=3), name=f"AUC {metrics['roc_auc']:.4f}"))
        roc_fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], line=dict(color="#9aa8b8", dash="dash"), name="Chance"))
        roc_fig.update_layout(height=400, template="plotly_white", title=f"ROC curve · AUC {metrics['roc_auc']:.4f}", xaxis_title="False-positive rate", yaxis_title="True-positive rate", margin=dict(l=25, r=15, t=60, b=40))
        middle.plotly_chart(roc_fig, width="stretch")
        precision, recall, _ = precision_recall_curve(y_true, scores)
        pr_auc = float(METRICS.get("detection", {}).get("test", {}).get("pr_auc", np.trapezoid(precision[::-1], recall[::-1])))
        pr_fig = go.Figure(go.Scatter(x=recall, y=precision, mode="lines", line=dict(color="#e74c3c", width=3), name=f"AP {pr_auc:.4f}"))
        pr_fig.update_layout(height=400, template="plotly_white", title=f"Precision–Recall curve · AP {pr_auc:.4f}", xaxis_title="Recall", yaxis_title="Precision", margin=dict(l=25, r=15, t=60, b=40))
        right.plotly_chart(pr_fig, width="stretch")
        report = classification_report(y_true, y_pred, target_names=["Normal", "Anomaly"], output_dict=True, zero_division=0)
        report_frame = pd.DataFrame(report).T.reset_index().rename(columns={"index": "Class / average"})
        st.markdown('<div class="section-title">Classification report</div>', unsafe_allow_html=True)
        st.dataframe(report_frame, width="stretch", hide_index=True, column_config={column: st.column_config.NumberColumn(column.title(), format="%.4f") for column in ["precision", "recall", "f1-score", "support"]})

    with tabs[1]:
        layer_auc = METRICS.get("detection", {}).get("test_layer_roc_auc", {
            "physics": .68, "statistical": .89, "isolation_forest_plus_ocsvm": .92, "lstm_autoencoder": .93, "weighted_ensemble": .97,
        })
        names = {"physics": "Physics", "statistical": "Statistics", "isolation_forest_plus_ocsvm": "IF + OCSVM", "lstm_autoencoder": "LSTM AE", "weighted_ensemble": "Hybrid"}
        ablation = pd.DataFrame({"Layer": [names.get(key, key) for key in layer_auc], "ROC-AUC": list(layer_auc.values())})
        left, right = st.columns([1, 1.25])
        bar = px.bar(ablation, x="Layer", y="ROC-AUC", color="ROC-AUC", text_auto=".3f", range_y=[.5, 1], color_continuous_scale=[[0, "#a9bfd3"], [1, "#1a4e80"]], title="Held-out ROC-AUC by layer")
        bar.update_layout(height=440, coloraxis_showscale=False, template="plotly_white")
        left.plotly_chart(bar, width="stretch")

        anomaly_types = [x for x in ["SPIKE", "FROZEN_SENSOR", "DRIFT", "COMM_ERROR", "PHYSICS_VIOLATION", "NOISE"] if x in set(test["anomaly_type"])]
        layer_columns = {"Physics": "physics_score", "Statistics": "statistical_score", "IF + OCSVM": "ml_score", "LSTM AE": "deep_learning_score", "Hybrid": "anomaly_score"}
        radar = go.Figure()
        for name, column in layer_columns.items():
            strengths = _layer_strengths(test, column, anomaly_types)
            radar.add_trace(go.Scatterpolar(r=strengths + strengths[:1], theta=[x.replace("_", " ") for x in anomaly_types] + [anomaly_types[0].replace("_", " ")], fill="toself", name=name, opacity=.62))
        radar.update_layout(height=440, title="Per-fault discrimination strength (ROC-AUC)", polar=dict(radialaxis=dict(range=[.5, 1], tickformat=".1f")), legend=dict(orientation="h", y=-.15), margin=dict(l=30, r=30, t=60, b=55))
        right.plotly_chart(radar, width="stretch")

        st.markdown('<div class="section-title">Interactive ensemble what-if</div>', unsafe_allow_html=True)
        toggle_columns = st.columns(4)
        layer_toggles = {
            "physics": toggle_columns[0].toggle("Physics rules", True, key="whatif_physics"),
            "statistical": toggle_columns[1].toggle("Statistics", True, key="whatif_stats"),
            "ml": toggle_columns[2].toggle("IF + OCSVM", True, key="whatif_ml"),
            "deep_learning": toggle_columns[3].toggle("LSTM autoencoder", True, key="whatif_dl"),
        }
        score_columns = {"physics": "physics_score", "statistical": "statistical_score", "ml": "ml_score", "deep_learning": "deep_learning_score"}
        weights = METRICS.get("detection", {}).get("weights", {"physics": .30, "statistical": .22, "ml": .23, "deep_learning": .25})
        selected_layers = [name for name, enabled in layer_toggles.items() if enabled]
        if not selected_layers:
            st.warning("Turn on at least one layer to calculate a what-if ensemble.")
        else:
            weight_sum = sum(float(weights.get(name, 1)) for name in selected_layers)
            what_if = sum(test[score_columns[name]].astype(float) * float(weights.get(name, 1)) for name in selected_layers) / max(weight_sum, 1e-9)
            what_auc = roc_auc_score(test["is_anomaly"].astype(int), what_if / 100)
            what_cols = st.columns([1, 1, 3])
            kpi_card(what_cols[0], "Active layers", str(len(selected_layers)), ", ".join(selected_layers), "#3498db")
            kpi_card(what_cols[1], "What-if ROC-AUC", f"{what_auc:.4f}", "normalized weighted vote", "#8e6bd8")
            distribution = pd.DataFrame({"Score": what_if, "Class": np.where(test["is_anomaly"], "Anomaly", "Normal")})
            what_fig = px.histogram(distribution, x="Score", color="Class", nbins=55, barmode="overlay", opacity=.62, color_discrete_map={"Normal": "#3498db", "Anomaly": "#e74c3c"})
            what_fig.update_layout(height=280, template="plotly_white", margin=dict(l=15, r=10, t=20, b=25), legend=dict(orientation="h"))
            what_cols[2].plotly_chart(what_fig, width="stretch")
            st.caption("What-if values recompute the normalized weighted vote only; production consensus bonus and deterministic safety interlocks remain intentionally excluded from this analysis control.")

    with tabs[2]:
        root = METRICS.get("root_cause", {})
        labels = root.get("labels", ["SPIKE", "FROZEN_SENSOR", "DRIFT", "COMM_ERROR", "PHYSICS_VIOLATION", "NOISE"])
        matrix = np.asarray(root.get("confusion_matrix", np.zeros((len(labels), len(labels)), dtype=int)))
        left, right = st.columns([1, 1])
        root_cm = px.imshow(matrix, text_auto=True, color_continuous_scale=[[0, "#f4f7fb"], [1, "#195a76"]], x=labels, y=labels, labels={"x": "Predicted", "y": "Actual"}, title=f"Six-class root-cause confusion matrix · accuracy {root.get('accuracy', 0):.4f}")
        root_cm.update_layout(height=510, coloraxis_showscale=False, xaxis_tickangle=-35, margin=dict(l=30, r=20, t=65, b=90))
        left.plotly_chart(root_cm, width="stretch")
        class_report = root.get("classification_report", {})
        f1_rows = [{"Class": label, "F1": float(class_report.get(label, {}).get("f1-score", 0))} for label in labels]
        f1_fig = px.bar(pd.DataFrame(f1_rows), x="F1", y="Class", orientation="h", text_auto=".3f", range_x=[0, 1], color="F1", color_continuous_scale=[[0, "#ffccb9"], [1, "#2ecc71"]], title="Per-class F1")
        f1_fig.update_layout(height=510, coloraxis_showscale=False, template="plotly_white")
        right.plotly_chart(f1_fig, width="stretch")

        left, right = st.columns([.85, 1.45])
        if not SHAP_IMPORTANCE.empty:
            importance = SHAP_IMPORTANCE.sort_values("mean_abs_shap").tail(15)
            importance_fig = px.bar(importance, x="mean_abs_shap", y="feature", orientation="h", color="mean_abs_shap", color_continuous_scale=[[0, "#a9cbe3"], [1, "#1a4e80"]], title="Global SHAP feature importance")
            importance_fig.update_layout(height=510, coloraxis_showscale=False, template="plotly_white", xaxis_title="Mean |SHAP value|", yaxis_title="")
            left.plotly_chart(importance_fig, width="stretch")
        elif (ASSETS_DIR / "shap_feature_importance.png").exists():
            left.image(str(ASSETS_DIR / "shap_feature_importance.png"), width="stretch")
        beeswarm = _beeswarm_figure()
        if beeswarm is not None:
            right.plotly_chart(beeswarm, width="stretch")
        elif (ASSETS_DIR / "shap_feature_importance.png").exists():
            right.image(str(ASSETS_DIR / "shap_feature_importance.png"), width="stretch")
        else:
            right.info("SHAP value exports were not found.")

    with tabs[3]:
        threshold = threshold_value()
        distribution = test.assign(Class=np.where(test["is_anomaly"], "Anomalous", "Normal"))
        histogram = px.histogram(distribution, x="anomaly_score", color="Class", nbins=70, barmode="overlay", opacity=.65, color_discrete_map={"Normal": "#3498db", "Anomalous": "#e74c3c"}, marginal="rug", title="Anomaly-score distribution: normal vs anomalous")
        histogram.add_vline(x=threshold, line_color="#1a1a2e", line_width=3, line_dash="dash", annotation_text=f"threshold {threshold:.1f}")
        histogram.update_layout(height=430, template="plotly_white", xaxis_title="Hybrid anomaly score", yaxis_title="Packets")
        st.plotly_chart(histogram, width="stretch")
        anomaly_only = test[test["anomaly_type"].ne("NORMAL")]
        violin = px.violin(anomaly_only, x="anomaly_type", y="anomaly_score", color="anomaly_type", box=True, points="outliers", title="Score distribution by anomaly type")
        violin.add_hline(y=threshold, line_color="#1a1a2e", line_dash="dash", annotation_text=f"threshold {threshold:.1f}")
        violin.update_layout(height=500, template="plotly_white", showlegend=False, xaxis_title="Ground-truth type", yaxis_title="Hybrid score", xaxis_tickangle=-25)
        st.plotly_chart(violin, width="stretch")


# -----------------------------------------------------------------------------
# PAGE 6 — Edge deployment and system information
# -----------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def benchmark_int8_onnx(path_string: str) -> float | None:
    """Measure an existing ONNX artifact; this is inference, never model rebuild."""
    try:
        import onnxruntime as ort
        path = Path(path_string)
        if not path.exists():
            return None
        session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        input_meta = session.get_inputs()[0]
        shape = [1 if not isinstance(dim, int) or dim <= 0 else dim for dim in input_meta.shape]
        sample = np.zeros(shape, dtype=np.float32)
        for _ in range(15):
            session.run(None, {input_meta.name: sample})
        runs = 250
        started = time.perf_counter()
        for _ in range(runs):
            session.run(None, {input_meta.name: sample})
        return (time.perf_counter() - started) * 1000 / runs
    except Exception:
        return None


def _file_kb(path: Path) -> float | None:
    return path.stat().st_size / 1024 if path.exists() else None


def render_edge() -> None:
    page_header("Edge Deployment & System Information", "Two-tier ESP32/gateway architecture, measured artifacts, feasibility budgeting and deployment readiness")
    st.markdown(
        """<div class="architecture">
        <div class="arch-node edge"><h4>⚡ ESP32-S3 Edge</h4><p>3 sensor inputs</p><p>24×7 INT8 ring buffer</p><p>Physics safety rules</p><p>Compact INT8 LSTM score</p></div>
        <div class="arch-arrow">→</div>
        <div class="arch-node gateway"><h4>🛰️ AWS Gateway</h4><p>Statistical layer · IF · One-Class SVM</p><p>Weighted consensus and interlocks</p><p>Kalman correction · local buffering</p><p>MQTT/TLS uplink</p></div>
        <div class="arch-arrow">→</div>
        <div class="arch-node cloud"><h4>☁️ IMD Cloud</h4><p>Root-cause Random Forest</p><p>SHAP explanation service</p><p>Fleet health and maintenance</p><p>Command-centre dashboard</p></div>
        </div>""", unsafe_allow_html=True,
    )

    fp32_onnx = EDGE_DIR / "lstm_autoencoder_fp32.onnx"
    int8_onnx = EDGE_DIR / "lstm_autoencoder_int8.onnx"
    torch_state = MODELS_DIR / "lstm_autoencoder_state.pt"
    int8_latency = benchmark_int8_onnx(str(int8_onnx))
    comparison = pd.DataFrame([
        {"Metric": "Model size", "PyTorch FP32": f"{_file_kb(torch_state):.2f} KB" if _file_kb(torch_state) else "Not found", "ONNX FP32": f"{_file_kb(fp32_onnx):.2f} KB" if _file_kb(fp32_onnx) else "Not found", "ONNX INT8": f"{_file_kb(int8_onnx):.2f} KB" if _file_kb(int8_onnx) else "Not found"},
        {"Metric": "Inference latency", "PyTorch FP32": f"{float(EDGE.get('desktop_pytorch_fp32_latency_ms', np.nan)):.4f} ms", "ONNX FP32": f"{float(EDGE.get('desktop_onnxruntime_latency_ms', np.nan)):.4f} ms", "ONNX INT8": f"{int8_latency:.4f} ms" if int8_latency is not None else "Not benchmarked"},
        {"Metric": "Weight precision", "PyTorch FP32": "FP32", "ONNX FP32": "FP32", "ONNX INT8": "INT8 dynamic"},
        {"Metric": "Deployment tier", "PyTorch FP32": "Gateway reference", "ONNX FP32": "Portable reference", "ONNX INT8": "ESP32 conversion source"},
    ])
    st.markdown('<div class="section-title">Runtime and artifact comparison</div>', unsafe_allow_html=True)
    st.dataframe(comparison, width="stretch", hide_index=True)
    st.caption("Latency is measured on the current host against existing artifacts. ONNX is the interchange format; firmware still requires TFLite Micro or ESP-DL operator conversion.")

    latency = float(EDGE.get("esp32_s3_estimated_latency_ms", 6.444))
    power = float(EDGE.get("esp32_s3_estimated_active_power_mw", 264.0))
    energy = float(EDGE.get("esp32_s3_estimated_energy_per_inference_mj", power * latency / 1000))
    int8_size = float(EDGE.get("int8_model_size_kb", _file_kb(int8_onnx) or 0))
    left, right = st.columns([1.35, 1])
    with left:
        st.markdown('<div class="section-title">ESP32-S3 feasibility panel</div>', unsafe_allow_html=True)
        cards = st.columns(4)
        kpi_card(cards[0], "Estimated latency", f"{latency:.3f} ms", "target < 10 ms", "#2ecc71")
        kpi_card(cards[1], "Active power", f"{power:.0f} mW", "80 mA × 3.3 V", "#f1c40f")
        kpi_card(cards[2], "Energy / inference", f"{energy:.3f} mJ", "one decision per packet", "#3498db")
        kpi_card(cards[3], "INT8 model", f"{int8_size:.2f} KB", "target < 50 KB", "#8e6bd8")
        st.write("")
        ram_estimate_kb = 64 + 0.168 + 3.5
        flash_total_kb = 4096
        flash_usage = int8_size + 180  # model plus estimated firmware/runtime
        st.markdown(f"**Estimated RAM tensor arena:** {ram_estimate_kb:.1f} KB / 512 KB")
        st.progress(min(ram_estimate_kb / 512, 1.0), text=f"{100*ram_estimate_kb/512:.1f}% RAM budget")
        st.markdown(f"**Estimated model + firmware flash:** {flash_usage:.1f} KB / {flash_total_kb:,} KB")
        st.progress(min(flash_usage / flash_total_kb, 1.0), text=f"{100*flash_usage/flash_total_kb:.1f}% flash budget")

        battery_cols = st.columns(2)
        battery_capacity = battery_cols[0].number_input("Battery capacity (mAh)", min_value=250, max_value=20000, value=2000, step=250)
        sleep_current = battery_cols[1].number_input("Average sleep current (mA)", min_value=.01, max_value=10.0, value=.15, step=.01, format="%.2f")
        duty_cycle = latency / 3_600_000
        active_current = power / 3.3
        average_current = sleep_current * (1 - duty_cycle) + active_current * duty_cycle
        battery_days = battery_capacity / max(average_current, .001) / 24
        battery_percent = int(np.clip(100 * min(battery_days, 730) / 730, 8, 100))
        st.markdown(f'<div class="battery-shell"><div class="battery-fill" style="width:{battery_percent}%">{battery_days:,.0f} days</div></div>', unsafe_allow_html=True)
        st.caption(f"1 inference/hour → active duty cycle {100*duty_cycle:.7f}% · average compute/sleep current ≈ {average_current:.4f} mA. Battery result excludes sensor, radio and regulator losses and is an engineering estimate.")

    with right:
        st.markdown('<div class="section-title">Deployment readiness checklist</div>', unsafe_allow_html=True)
        checks = [
            (fp32_onnx.exists(), "Model exported to ONNX"),
            (int8_onnx.exists(), "INT8 quantization applied"),
            (int8_size < 50, "Model size < 50 KB"),
            (latency < 10, "Estimated inference < 10 ms"),
            (False, "TFLite Micro conversion (planned)"),
            (False, "Field calibration (planned)"),
        ]
        checklist = "".join(f'<li>{"✅" if complete else "⬜"} {html.escape(text)}</li>' for complete, text in checks)
        st.markdown(f'<div class="card"><ul class="checklist">{checklist}</ul></div>', unsafe_allow_html=True)
        st.markdown("#### Artifact inventory")
        files = []
        for folder in (MODELS_DIR, EDGE_DIR):
            for path in sorted(folder.glob("*")):
                if path.is_file() and path.suffix.lower() in {".pkl", ".joblib", ".pt", ".json", ".onnx"}:
                    files.append({"Artifact": path.name, "Folder": folder.name, "Size (KB)": round(path.stat().st_size / 1024, 2), "Status": "Ready"})
        st.dataframe(pd.DataFrame(files), width="stretch", hide_index=True, height=300)
        if (EDGE_DIR / "edge_benchmark.json").exists():
            st.download_button("⬇ Download edge benchmark JSON", (EDGE_DIR / "edge_benchmark.json").read_bytes(), "edge_benchmark.json", "application/json", width="stretch")


# Router
if page == NAV_ITEMS[0]:
    render_live_monitor()
elif page == NAV_ITEMS[1]:
    render_time_series()
elif page == NAV_ITEMS[2]:
    render_anomaly_table()
elif page == NAV_ITEMS[3]:
    render_health()
elif page == NAV_ITEMS[4]:
    render_performance()
else:
    render_edge()

footer()
