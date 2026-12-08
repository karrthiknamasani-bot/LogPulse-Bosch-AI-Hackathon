"""
LogPulse — Infrastructure Intelligence & Observability Platform.
Run: streamlit run app.py
"""
from __future__ import annotations

import json
import time
from collections import deque

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from agents.realtime_log_agent import REPLAY_MODE_LABEL, RealtimeLogAnalysisAgent
from models.feature_engineering import CORE_FEATURE_NAMES
from models.hybrid_anomaly_engine import SCORE_SEMANTICS, load_engine
from utils.config import OUT
from utils.data_interface import (
    DATASET_CAPABILITIES,
    get_api_latency_metrics,
    get_component_summary,
    get_dataset_metrics,
    get_event_summary,
    get_timeline,
    get_vm_sequences,
    load_overview,
    load_parsing_summary,
    query_logs,
)

# ---------------------------------------------------------------------------
# Monochrome Black Design System
# ---------------------------------------------------------------------------
BG = "#090909"
SIDEBAR_BG = "#0C0C0C"
CARD_BG = "#111111"
ELEVATED = "#171717"
ACTIVE_BG = "#242424"
HOVER_BG = "#1A1A1A"
BORDER = "#292929"
TEXT = "#FAFAFA"
TEXT_SEC = "#A3A3A3"
TEXT_MUTED = "#737373"
SUCCESS = "#22C55E"
WARNING = "#F59E0B"
CRITICAL = "#EF4444"
MONO_BAR = "#D4D4D4"

st.set_page_config(
    page_title="LogPulse — Infrastructure Intelligence",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap');

html, body, [class*="css"] {{
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
    color: {TEXT};
    font-size: 13.5px;
}}
.stApp {{
    background-color: {BG};
    color: {TEXT};
}}
section[data-testid="stSidebar"] {{
    background-color: {SIDEBAR_BG};
    border-right: 1px solid {BORDER};
    min-width: 220px;
    max-width: 240px;
}}
section[data-testid="stSidebar"] * {{
    color: {TEXT};
}}
/* Fix active & inactive sidebar navigation buttons (Streamlit 1.30–1.68+) */
section[data-testid="stSidebar"] button[kind="primary"],
section[data-testid="stSidebar"] button[data-testid="stBaseButton-primary"] {{
    background-color: {ACTIVE_BG} !important;
    color: {TEXT} !important;
    border: 1px solid {BORDER} !important;
    border-radius: 6px !important;
    justify-content: flex-start !important;
    text-align: left !important;
    font-weight: 600 !important;
}}
section[data-testid="stSidebar"] button[kind="primary"] p,
section[data-testid="stSidebar"] button[data-testid="stBaseButton-primary"] p {{
    color: {TEXT} !important;
}}
section[data-testid="stSidebar"] button[kind="secondary"],
section[data-testid="stSidebar"] button[data-testid="stBaseButton-secondary"] {{
    background-color: transparent !important;
    color: {TEXT_SEC} !important;
    border: 1px solid transparent !important;
    border-radius: 6px !important;
    justify-content: flex-start !important;
    text-align: left !important;
}}
section[data-testid="stSidebar"] button[kind="secondary"] p,
section[data-testid="stSidebar"] button[data-testid="stBaseButton-secondary"] p {{
    color: {TEXT_SEC} !important;
}}
section[data-testid="stSidebar"] button[kind="secondary"]:hover,
section[data-testid="stSidebar"] button[data-testid="stBaseButton-secondary"]:hover {{
    background-color: {HOVER_BG} !important;
    color: {TEXT} !important;
    border: 1px solid {BORDER} !important;
}}
section[data-testid="stSidebar"] button[kind="secondary"]:hover p,
section[data-testid="stSidebar"] button[data-testid="stBaseButton-secondary"]:hover p {{
    color: {TEXT} !important;
}}
.block-container {{
    padding-top: 2.5rem;
    padding-bottom: 1.5rem;
    padding-left: 1.5rem;
    padding-right: 1.5rem;
    max-width: 100%;
}}
h1, .lp-page-title {{
    font-size: 24px !important;
    font-weight: 700 !important;
    color: {TEXT} !important;
    margin: 0 0 8px 0 !important;
}}
h2, h3, h4 {{
    font-size: 16px !important;
    font-weight: 600 !important;
    color: {TEXT} !important;
}}
p, li, label, .stMarkdown {{
    color: {TEXT};
    font-size: 13.5px;
}}
code, pre, .lp-mono {{
    font-family: 'JetBrains Mono', Consolas, monospace !important;
    font-variant-numeric: tabular-nums;
}}
.lp-nav-group {{
    font-size: 10px;
    font-weight: 600;
    letter-spacing: 0.08em;
    color: {TEXT_MUTED} !important;
    text-transform: uppercase;
    margin: 10px 0 4px 2px;
}}
.lp-topbar {{
    background: {CARD_BG};
    border: 1px solid {BORDER};
    border-radius: 6px;
    padding: 9px 14px;
    margin-bottom: 10px;
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 8px;
}}
.lp-crumb {{
    font-size: 13px;
    font-weight: 600;
    color: {TEXT};
}}
.lp-crumb-muted {{
    color: {TEXT_MUTED};
    font-weight: 500;
}}
.lp-badge {{
    display: inline-block;
    padding: 2px 8px;
    border-radius: 6px;
    font-size: 11px;
    font-weight: 500;
    font-family: 'JetBrains Mono', monospace;
    border: 1px solid {BORDER};
    background: {ELEVATED};
    color: {TEXT_SEC};
}}
.lp-badge-ok {{ color: {SUCCESS}; border-color: rgba(34, 197, 94, 0.35); }}
.lp-badge-warn {{ color: {WARNING}; border-color: rgba(245, 158, 11, 0.35); }}
.lp-badge-crit {{ color: {CRITICAL}; border-color: rgba(239, 68, 68, 0.35); }}
.lp-card {{
    background: {CARD_BG};
    border: 1px solid {BORDER};
    border-radius: 6px;
    padding: 12px 14px;
    margin-bottom: 10px;
}}
.lp-card-title {{
    font-size: 13px;
    font-weight: 600;
    color: {TEXT_SEC};
    margin-bottom: 6px;
}}
.lp-term {{
    background: #060606;
    border: 1px solid {BORDER};
    border-radius: 6px;
    padding: 8px 10px;
    font-family: 'JetBrains Mono', Consolas, monospace;
    font-size: 11.5px;
    line-height: 1.48;
    max-height: 310px;
    overflow-y: auto;
}}
.lp-log-line {{
    border-bottom: 1px solid #1A1A1A;
    padding: 3px 0;
    white-space: pre-wrap;
    word-break: break-word;
}}
div[data-testid="stMetric"] {{
    background: {CARD_BG};
    border: 1px solid {BORDER};
    border-radius: 6px;
    padding: 10px 12px;
}}
div[data-testid="stMetricLabel"] p {{
    color: {TEXT_MUTED} !important;
    font-size: 12px !important;
    font-weight: 500 !important;
}}
div[data-testid="stMetricValue"] {{
    color: {TEXT} !important;
    font-size: 24px !important;
    font-weight: 600 !important;
    font-family: 'JetBrains Mono', Consolas, monospace !important;
    font-variant-numeric: tabular-nums !important;
}}
div[data-testid="stExpander"] {{
    background: {CARD_BG};
    border: 1px solid {BORDER};
    border-radius: 6px;
}}
.stTabs [data-baseweb="tab-list"] {{
    gap: 6px;
    border-bottom: 1px solid {BORDER};
}}
.stTabs [data-baseweb="tab"] {{
    background: {CARD_BG};
    border: 1px solid {BORDER};
    border-radius: 6px 6px 0 0;
    color: {TEXT_SEC};
    padding: 6px 14px;
    font-size: 12.5px;
}}
.stTabs [aria-selected="true"] {{
    background: {ACTIVE_BG} !important;
    color: {TEXT} !important;
    border-bottom-color: {TEXT} !important;
}}
.stCaption, [data-testid="stCaptionContainer"] {{
    color: {TEXT_MUTED} !important;
}}
</style>
""",
    unsafe_allow_html=True,
)


def style_fig(fig: go.Figure, height: int = 280) -> go.Figure:
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor=CARD_BG,
        plot_bgcolor=CARD_BG,
        font=dict(color=TEXT, size=12, family="Inter, sans-serif"),
        title_font=dict(color=TEXT, size=13),
        height=height,
        margin=dict(l=14, r=14, t=40, b=14),
        legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color=TEXT_SEC, size=11)),
    )
    fig.update_xaxes(gridcolor="#1C1C1C", zerolinecolor=BORDER, tickfont=dict(color=TEXT_MUTED, size=11), title_font=dict(color=TEXT_SEC, size=12))
    fig.update_yaxes(gridcolor="#1C1C1C", zerolinecolor=BORDER, tickfont=dict(color=TEXT_MUTED, size=11), title_font=dict(color=TEXT_SEC, size=12))
    return fig


def _timeline_with_gaps(tl_df: pd.DataFrame) -> pd.DataFrame:
    """Reindex LogHub 1-min timeline onto a continuous grid so missing intervals are NaN (never connected by diagonal lines)."""
    if tl_df.empty:
        return tl_df
    return tl_df.asfreq("1min")


@st.cache_data
def load_phase2_eval():
    p = OUT / "phase2_evaluation.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


@st.cache_data
def load_phase2_comp():
    p = OUT / "phase2_model_comparison.csv"
    return pd.read_csv(p) if p.exists() else pd.DataFrame()


@st.cache_data
def load_phase2_preds():
    p = OUT / "phase2_kalaki_predictions.csv"
    return pd.read_csv(p) if p.exists() else pd.DataFrame()


@st.cache_data
def load_saved_realtime_alerts():
    p = OUT / "realtime_alerts.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else []


@st.cache_data
def load_feature_catalog():
    p = OUT / "phase2_feature_catalog.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else []


@st.cache_data
def load_feature_comparison(dataset: str = "kalaki"):
    fname = "phase2_feature_comparison.csv" if dataset == "kalaki" else "phase2_loghub_feature_comparison.csv"
    p = OUT / fname
    return pd.read_csv(p) if p.exists() else pd.DataFrame()


@st.cache_data
def load_feature_vectors(dataset: str = "kalaki"):
    fname = "phase2_kalaki_feature_vectors.parquet" if dataset == "kalaki" else "phase2_loghub_feature_vectors.parquet"
    p = OUT / fname
    return pd.read_parquet(p) if p.exists() else pd.DataFrame()


@st.cache_resource
def get_cached_engine(dataset: str):
    fname = "kalaki_hybrid_engine.pkl" if dataset == "kalaki" else "loghub_timewindow_engine.pkl"
    p = OUT / "models" / fname
    return load_engine(p) if p.exists() else None


# ---------------------------------------------------------------------------
# Persistent Streaming State (preserved across page navigation)
# ---------------------------------------------------------------------------
SCENARIOS_BY_DATASET = {
    "kalaki": ["dhcp_off", "undefine_vm_after_create", "destroy_vm_immediately_after_create", "normal_vm_create", "all"],
    "loghub": ["injected_failure", "normal", "all"],
}

NAV_SECTIONS = {
    "OVERVIEW": [("Command Center", "▪")],
    "MILESTONE 1": [("Dataset Explorer", "▪"), ("Structured Logs", "▪"), ("Events & Metrics", "▪")],
    "MILESTONE 2": [("Feature Explorer", "▪"), ("Detection Engine", "▪"), ("Live Monitoring", "▪"), ("Log Analysis Agent", "▪")],
    "REPORTS": [("Findings & Insights", "▪")],
}
PAGE_TO_GROUP = {p: g for g, ps in NAV_SECTIONS.items() for p, _ in ps}


def _init_replay_state(dataset: str = "kalaki", scenario: str = "dhcp_off", speed: int = 100):
    agent = RealtimeLogAnalysisAgent(dataset=dataset, scenario=scenario, replay_speed=speed)
    st.session_state.replay_agent = agent
    st.session_state.replay_dataset = dataset
    st.session_state.replay_scenario = scenario
    st.session_state.replay_speed = speed
    st.session_state.replay_history = []
    st.session_state.live_feed = deque(maxlen=250)
    st.session_state.last_inference_ms = 0.0
    st.session_state.last_anomaly_score = 0
    st.session_state.last_error_rate = 0.0
    st.session_state.last_batch_size = 0
    st.session_state.feed_paused = False


if "replay_agent" not in st.session_state:
    _init_replay_state()
if "active_page" not in st.session_state:
    st.session_state.active_page = "Command Center"
if "global_dataset" not in st.session_state:
    st.session_state.global_dataset = "kalaki"


def _run_replay_step():
    agent: RealtimeLogAnalysisAgent = st.session_state.replay_agent
    if agent.cursor >= agent.total_records:
        agent.state = "COMPLETED"
        return
    prev_cursor = agent.cursor
    t0 = time.perf_counter()
    new_alerts = agent.step()
    inf_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    batch = agent._stream_df.iloc[prev_cursor:agent.cursor]
    if not batch.empty:
        if not st.session_state.feed_paused:
            for rec in batch.tail(40).to_dict("records"):
                st.session_state.live_feed.append(rec)
        err_rate = round(float(batch["level"].isin(["ERROR", "CRITICAL"]).mean() * 1000.0), 1)
        api_ms = float(batch["api_latency_s"].dropna().median() * 1000.0) if batch["api_latency_s"].notna().any() else None
    else:
        err_rate = 0.0
        api_ms = None

    latest_score = new_alerts[0]["anomaly_score"] if new_alerts else (
        agent.alerts[0]["anomaly_score"] if agent.alerts else 0
    )
    st.session_state.last_inference_ms = inf_ms
    st.session_state.last_anomaly_score = latest_score
    st.session_state.last_error_rate = err_rate
    st.session_state.last_batch_size = len(batch)

    st.session_state.replay_history.append({
        "tick": agent.batch_num,
        "position": agent.current_position_label,
        "processed_logs": agent.cursor,
        "log_rate": len(batch),
        "error_rate_per_1k": err_rate,
        "anomaly_score": latest_score,
        "new_alerts": len(new_alerts),
        "api_latency_ms": api_ms,
        "inference_ms": inf_ms,
    })
    if len(st.session_state.replay_history) > 200:
        st.session_state.replay_history = st.session_state.replay_history[-200:]


# ---------------------------------------------------------------------------
# Sidebar (~220px, Grouped Navigation, Clean Active Contrast)
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown(f"<div style='font-size:15px;font-weight:700;color:{TEXT};'>LogPulse</div>", unsafe_allow_html=True)
    st.markdown(f"<div style='font-size:11.5px;color:{TEXT_MUTED};margin-bottom:8px;'>Infrastructure Intelligence</div>", unsafe_allow_html=True)
    st.markdown(f"<div style='border-top:1px solid {BORDER};margin:6px 0;'></div>", unsafe_allow_html=True)

    for grp_name, pages in NAV_SECTIONS.items():
        st.markdown(f"<div class='lp-nav-group'>{grp_name}</div>", unsafe_allow_html=True)
        for p_name, icon in pages:
            is_active = st.session_state.active_page == p_name
            btn_type = "primary" if is_active else "secondary"
            if st.button(f"{icon}  {p_name}", key=f"nav_{p_name}", use_container_width=True, type=btn_type):
                st.session_state.active_page = p_name
                st.rerun()

    st.markdown(f"<div style='border-top:1px solid {BORDER};margin:14px 0 8px 0;'></div>", unsafe_allow_html=True)
    eng_ok = (OUT / "models" / "kalaki_hybrid_engine.pkl").exists()
    eng_txt = "● Hybrid Engine Ready" if eng_ok else "○ Engine Not Found"
    eng_col = SUCCESS if eng_ok else CRITICAL
    st.markdown(f"<div style='font-size:11px;color:{eng_col};font-family:JetBrains Mono,monospace;'>{eng_txt}</div>", unsafe_allow_html=True)
    st.markdown(f"<div style='font-size:11px;color:{TEXT_MUTED};margin-top:4px;'>Version 1.0.0</div>", unsafe_allow_html=True)
    st.markdown(f"<div style='font-size:11px;color:{TEXT_MUTED};'>Bosch AI Hackathon — Day 1</div>", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Compact Top Navigation Bar
# ---------------------------------------------------------------------------
page = st.session_state.active_page
group = PAGE_TO_GROUP[page]
ag: RealtimeLogAnalysisAgent = st.session_state.replay_agent
replay_cls = "lp-badge-ok" if ag.state == "RUNNING" else ("lp-badge-warn" if ag.state == "PAUSED" else "")
eng_ready = (OUT / "models" / "kalaki_hybrid_engine.pkl").exists()

tb1, tb2, tb3, tb4 = st.columns([3.4, 1.3, 1.9, 0.9])
with tb1:
    st.markdown(
        f"""
        <div class="lp-topbar" style="margin-bottom:0;">
            <div class="lp-crumb">
                <span class="lp-crumb-muted">{group} / </span>{page}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with tb2:
    st.session_state.global_dataset = st.selectbox(
        "Dataset", ["kalaki", "loghub"],
        index=0 if st.session_state.global_dataset == "kalaki" else 1,
        label_visibility="collapsed",
        key="topbar_ds",
    )
    # Synchronize IDLE replay stream when global dataset switches
    if ag.state == "IDLE" and st.session_state.replay_dataset != st.session_state.global_dataset:
        new_ds = st.session_state.global_dataset
        _init_replay_state(new_ds, SCENARIOS_BY_DATASET[new_ds][0], st.session_state.replay_speed)
        st.rerun()
with tb3:
    st.markdown(
        f"""
        <div class="lp-topbar" style="margin-bottom:0;justify-content:flex-end;">
            <span class="lp-badge {replay_cls}">REPLAY: {ag.state}</span>
            <span class="lp-badge {'lp-badge-ok' if eng_ready else 'lp-badge-crit'}">ENGINE: {'READY' if eng_ready else 'MISSING'}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )
with tb4:
    with st.popover("Settings", use_container_width=True):
        new_sp = st.select_slider("Default Replay Speed", options=[25, 100, 250, 500], value=st.session_state.replay_speed)
        if new_sp != st.session_state.replay_speed:
            st.session_state.replay_speed = new_sp
            ag.set_speed(new_sp)
        st.caption("Theme: Monochrome Black (#090909)")
        st.caption("Runtime: CPU-only / Parquet")

st.markdown("<div style='height:6px;'></div>", unsafe_allow_html=True)


# ===========================================================================
# 1. COMMAND CENTER (Dataset-Scoped + Clearly Labelled Cross-Dataset Strip)
# ===========================================================================
if page == "Command Center":
    ds_cur = st.session_state.global_dataset
    ps = load_parsing_summary()
    ev = load_phase2_eval()
    dm_cur = get_dataset_metrics(ds_cur)
    seq_cur = get_vm_sequences(dataset=ds_cur)
    tot = ps.get("totals", {})

    # Dataset-specific model F1 (never present Kalaki F1 as LogHub F1)
    eval_key = "kalaki_vm_sequences" if ds_cur == "kalaki" else "loghub_5min_windows"
    ds_eval = ev.get("evaluations", {}).get(eval_key, {})
    ds_f1 = ds_eval.get("hybrid", {}).get("f1")

    live_alerts = list(ag.alerts) if ag.alerts else load_saved_realtime_alerts()
    alert_scope_lbl = "Live Replay Alerts" if ag.alerts else "Saved Replay Alerts (dhcp_off)"

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric(f"Records ({ds_cur})", f"{dm_cur.get('total_records', 0):,}")
    k2.metric(f"VM Sequences ({ds_cur})", f"{len(seq_cur):,}")
    k3.metric("Global Template Match", f"{ps.get('template_match_rate', 0):.1%}")
    k4.metric(alert_scope_lbl, f"{len(live_alerts)}")
    k5.metric(f"Hybrid F1 ({ds_cur})", f"{ds_f1:.4f}" if ds_f1 is not None else "Not Verified")

    c_left, c_right = st.columns(2)
    with c_left:
        if ds_cur == "loghub":
            tl = _timeline_with_gaps(get_timeline("loghub"))
            fig_act = go.Figure()
            fig_act.add_trace(go.Scatter(x=tl.index, y=tl["INFO"], name="INFO", line=dict(color=MONO_BAR, width=1.4), connectgaps=False))
            fig_act.add_trace(go.Scatter(x=tl.index, y=tl["WARNING"], name="WARNING", line=dict(color=WARNING, width=1.4), connectgaps=False))
            fig_act.add_trace(go.Scatter(x=tl.index, y=tl["ERROR"], name="ERROR", line=dict(color=CRITICAL, width=1.6), connectgaps=False))
            fig_act.update_layout(title="LogHub 1-min Activity (gaps = unrecorded intervals)", yaxis_title="Records / min")
            st.plotly_chart(style_fig(fig_act, 270), use_container_width=True)
        else:
            ef_k = get_event_summary(dataset="kalaki")
            ef_k_m = ef_k[ef_k["event_id"] > 0].head(8).copy()
            ef_k_m["lbl"] = "E" + ef_k_m["event_id"].astype(str) + " " + ef_k_m["event_template"].str[:32]
            st.plotly_chart(style_fig(px.bar(ef_k_m.iloc[::-1], x="count", y="lbl", orientation="h", title="Kalaki Top Matched Event Templates", color_discrete_sequence=[MONO_BAR]), 270), use_container_width=True)

        err_sc = pd.Series(dm_cur.get("errors_per_1000_records_by_scenario", {})).rename("errors_per_1k").reset_index()
        err_sc.columns = ["Scenario", "Errors / 1k"]
        colors_err = [SUCCESS if "normal" in s else CRITICAL for s in err_sc["Scenario"]]
        fig_ef = go.Figure(go.Bar(x=err_sc["Scenario"], y=err_sc["Errors / 1k"], marker_color=colors_err))
        fig_ef.update_layout(title=f"Error Rate by Scenario ({ds_cur}, per 1,000 records)", yaxis_title="Errors / 1k")
        st.plotly_chart(style_fig(fig_ef, 250), use_container_width=True)

    with c_right:
        comp_df = get_component_summary(ds_cur).head(8).iloc[::-1]
        fig_comp = px.bar(comp_df, x="records", y="component", orientation="h", title=f"Component Activity ({ds_cur})", color_discrete_sequence=[MONO_BAR], labels={"records": "Records", "component": "Component"})
        st.plotly_chart(style_fig(fig_comp, 270), use_container_width=True)

        st.markdown(f"<div class='lp-card'><div class='lp-card-title'>Recent Alerts ({alert_scope_lbl})</div>", unsafe_allow_html=True)
        if live_alerts:
            rec_df = pd.DataFrame(live_alerts[:6])[["alert_id", "severity", "component", "anomaly_category", "anomaly_score"]].rename(columns={
                "alert_id": "Alert ID", "severity": "Severity", "component": "Component",
                "anomaly_category": "Category", "anomaly_score": "Score",
            })
            st.dataframe(rec_df, use_container_width=True, height=165, hide_index=True)
        else:
            st.caption("No alerts flagged yet.")
        st.markdown("</div>", unsafe_allow_html=True)

    m1_ok = (OUT / "structured_logs.parquet").exists() and tot.get("parsed", 0) > 0
    m2_ok = bool(ev) and (OUT / "models" / "kalaki_hybrid_engine.pkl").exists()
    st.markdown(
        f"""
        <div class="lp-card" style="display:flex;justify-content:space-between;flex-wrap:wrap;gap:12px;">
            <div><span class="lp-badge {'lp-badge-ok' if m1_ok else 'lp-badge-warn'}">MILESTONE 1 · {'VERIFIED' if m1_ok else 'PENDING'}</span> &nbsp; <span style="color:{TEXT_SEC};">{tot.get('parsed', 0):,} total records (Kalaki + LogHub) · {ps.get('template_match_rate', 0):.1%} template match</span></div>
            <div><span class="lp-badge {'lp-badge-ok' if m2_ok else 'lp-badge-warn'}">MILESTONE 2 · {'VERIFIED' if m2_ok else 'PENDING'}</span> &nbsp; <span style="color:{TEXT_SEC};">Kalaki F1 {ev.get('evaluations', {}).get('kalaki_vm_sequences', {}).get('hybrid', {}).get('f1', 0):.4f} · LogHub 5-min F1 {ev.get('evaluations', {}).get('loghub_5min_windows', {}).get('hybrid', {}).get('f1', 0):.4f}</span></div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ===========================================================================
# 2. DATASET EXPLORER
# ===========================================================================
elif page == "Dataset Explorer":
    ov = load_overview()
    ps = load_parsing_summary()
    seq = get_vm_sequences()
    files_df = pd.DataFrame(ov.get("files", []))
    tot = ps.get("totals", {})

    t1, t2, t3, t4 = st.tabs(["Overview", "Dataset Comparison", "Raw Logs", "Data Quality"])

    with t1:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Raw Lines", f"{tot.get('lines', 0):,}")
        c2.metric("Parsed Records", f"{tot.get('parsed', 0):,}")
        c3.metric("VM Sequences", f"{len(seq):,}")
        c4.metric("Raw Files", f"{len(files_df)}")

        if not files_df.empty:
            fig = px.bar(files_df, x="log_records", y="file", color="dataset", orientation="h",
                         title="Parsed Records per Source File (Scenario-Level Labels)",
                         color_discrete_map={"kalaki": MONO_BAR, "loghub": TEXT_MUTED},
                         labels={"log_records": "Parsed Records", "file": "Source File"})
            st.plotly_chart(style_fig(fig, 300), use_container_width=True)
            inv_disp = files_df.drop(columns=["sample_records", "sample_non_record_lines"], errors="ignore").rename(columns={
                "dataset": "Dataset", "file": "Source File", "label": "Scenario Label", "scenario": "Scenario",
                "size_mb": "Size (MB)", "total_lines": "Raw Lines", "blank_lines": "Blank",
                "log_records": "Parsed Records", "non_record_lines": "Non-Record Lines", "exact_duplicate_records": "Exact Duplicates",
            })
            st.dataframe(inv_disp, use_container_width=True, hide_index=True)

    with t2:
        st.markdown("#### Kalaki vs. LogHub Feature Availability & Evaluation Context")
        cap_rows = []
        for ds_name, caps in DATASET_CAPABILITIES.items():
            cap_rows.append({
                "Dataset": ds_name,
                "Timestamps": "Available" if caps["has_timestamps"] else "Not Available",
                "Process ID (PID)": "Available" if caps["has_pid"] else "Not Available",
                "Service Name": "Available" if caps["has_service"] else "Not Available",
                "API Latency": "Available" if caps["has_api_latency"] else "Not Available",
                "Spawn Duration": "Available" if caps["has_spawn_seconds"] else "Not Available",
                "Sequence Overlap Evidence": "0/651 abnormal sequences match normal" if ds_name == "kalaki" else "195/198 abnormal AIT sequences match normal (98.5% overlap)",
            })
        st.dataframe(pd.DataFrame(cap_rows), use_container_width=True, hide_index=True)

        sl = seq.groupby(["dataset", "label", "scenario"], as_index=False).agg(
            sequences=("seq_id", "size"), mean_length=("length", "mean"), mean_errors=("n_error", "mean")
        ).round(2).rename(columns={
            "dataset": "Dataset", "label": "Scenario Label", "scenario": "Scenario",
            "sequences": "VM Sequences", "mean_length": "Mean Length", "mean_errors": "Mean Errors",
        })
        st.markdown("#### VM Sequence Counts by Dataset & Scenario")
        st.dataframe(sl, use_container_width=True, hide_index=True)

    with t3:
        raw_q = st.text_input("Filter raw sample files", placeholder="e.g. dhcpoff or normal1")
        for r in ov.get("files", []):
            if raw_q and raw_q.lower() not in r["file"].lower() and raw_q.lower() not in " ".join(r.get("sample_records", [])).lower():
                continue
            with st.expander(f"{r['file']} · {r['dataset']} · Scenario: {r['label']} ({r['log_records']:,} records)"):
                st.code("\n".join(r.get("sample_records", [])), language="text")
                if r.get("sample_non_record_lines"):
                    st.caption("Non-record lines (multi-line tracebacks / XML):")
                    st.code("\n".join(r["sample_non_record_lines"]), language="text")

    with t4:
        q_df = pd.DataFrame([
            {"Category": "Matched AIT Template (E1–E92)", "Lines": tot.get("template_matched", 0)},
            {"Category": "Unmatched Template (E0)", "Lines": max(tot.get("parsed", 0) - tot.get("template_matched", 0), 0)},
            {"Category": "Continuation / Traceback", "Lines": tot.get("continuation", 0)},
            {"Category": "Blank & Malformed", "Lines": tot.get("blank", 0) + tot.get("malformed", 0)},
        ])
        fig_q = px.bar(q_df, x="Lines", y="Category", orientation="h", title="Raw Line Accounting (All 7 Files)", color_discrete_sequence=[MONO_BAR])
        st.plotly_chart(style_fig(fig_q, 260), use_container_width=True)
        fa_raw = ov.get("fields_available", {})
        fa_disp = {ds: {k: ("Available" if v else "Not Available") for k, v in cols.items()} for ds, cols in fa_raw.items()}
        st.dataframe(pd.DataFrame(fa_disp), use_container_width=True)


# ===========================================================================
# 3. STRUCTURED LOGS (Kibana-style)
# ===========================================================================
elif page == "Structured Logs":
    f1, f2, f3 = st.columns([2.0, 1.0, 1.0])
    s_txt = f1.text_input("Search message", placeholder="Search log content...")
    s_ds = f2.selectbox("Dataset", ["kalaki", "loghub"], index=0 if st.session_state.global_dataset == "kalaki" else 1)
    s_lv = f3.multiselect("Severity", ["INFO", "WARNING", "ERROR", "CRITICAL"])

    f4, f5, f6 = st.columns([1.4, 1.3, 1.3])
    comps = get_component_summary(s_ds)["component"].tolist()
    s_comp = f4.selectbox("Component", ["All"] + comps)
    s_inst = f5.text_input("Instance ID", placeholder="UUID...")
    s_req = f6.text_input("Request ID", placeholder="req-...")

    logs_res = query_logs(
        dataset=s_ds,
        level=s_lv or None,
        component=None if s_comp == "All" else s_comp,
        instance_id=s_inst.strip() or None,
        request_id=s_req.strip() or None,
        search=s_txt.strip() or None,
        columns=["source_file", "line_no", "timestamp", "level", "component", "event_id", "event_template", "instance_id", "request_id", "content"],
        limit=500,
    )

    p1, p2, p3 = st.columns([1.0, 1.0, 2.0])
    page_size = p1.selectbox("Rows per page", [25, 50, 100], index=0)
    total_found = len(logs_res)
    max_pg = max(1, (total_found - 1) // page_size + 1)
    pg_num = p2.number_input("Page", min_value=1, max_value=max_pg, value=1, step=1)
    p3.caption(f"Page {pg_num} of {max_pg} · Filtering applied before 500-row display cap ({total_found:,} returned)")

    start_i = (pg_num - 1) * page_size
    page_df = logs_res.iloc[start_i:start_i + page_size].copy()
    if not page_df.empty:
        page_df["time_or_pos"] = page_df.apply(
            lambda r: str(r["timestamp"]) if pd.notna(r["timestamp"]) else f"{r['source_file']}:{r['line_no']}", axis=1
        )
        disp = page_df[["time_or_pos", "level", "component", "event_template", "instance_id", "content"]].rename(columns={
            "time_or_pos": "Timestamp / Pos",
            "level": "Severity",
            "component": "Component",
            "event_template": "Event Template",
            "instance_id": "Instance ID",
            "content": "Message",
        })
        st.dataframe(disp, use_container_width=True, height=340, hide_index=True)

        row_labels = [f"Row {i}: [{r.level}] {r.component} — {str(r.content)[:60]}" for i, r in enumerate(page_df.itertuples())]
        sel_label = st.selectbox("Inspect Row Details", row_labels)
        sel_idx = row_labels.index(sel_label)
        row_obj = page_df.iloc[sel_idx]
        with st.expander("Full Raw Log & Parsed Attributes", expanded=True):
            st.code(str(row_obj["content"]), language="text")
            st.json({k: (None if pd.isna(v) or v == "" else str(v)) for k, v in row_obj.to_dict().items() if k != "content"})
    else:
        st.info("No records match the current filters.")


# ===========================================================================
# 4. EVENTS & METRICS
# ===========================================================================
elif page == "Events & Metrics":
    ds_m = st.session_state.global_dataset
    dm = get_dataset_metrics(ds_m)
    ef = get_event_summary(dataset=ds_m)
    comp_s = get_component_summary(ds_m)
    seq = get_vm_sequences(dataset=ds_m)

    # Separate E0 unmatched events from matched templates (E1-E92)
    ef_matched = ef[ef["event_id"] > 0]
    ef_unmatched = ef[ef["event_id"] == 0]
    unmatched_cnt = int(ef_unmatched["count"].sum()) if not ef_unmatched.empty else 0

    c1, c2 = st.columns(2)
    with c1:
        top_c = comp_s.head(10).iloc[::-1]
        st.plotly_chart(style_fig(px.bar(top_c, x="records", y="component", orientation="h", title=f"Service & Component Activity ({ds_m})", color_discrete_sequence=[MONO_BAR], labels={"records": "Records", "component": "Component"}), 300), use_container_width=True)
    with c2:
        top_e = ef_matched.head(10).copy()
        top_e["lbl"] = "E" + top_e["event_id"].astype(str) + " " + top_e["event_template"].str[:38]
        st.plotly_chart(style_fig(px.bar(top_e.iloc[::-1], x="count", y="lbl", orientation="h", title=f"Top 10 Matched Event Templates ({ds_m}, E0 unmatched={unmatched_cnt:,})", color_discrete_sequence=[MONO_BAR], labels={"count": "Occurrences", "lbl": "Template"}), 300), use_container_width=True)

    c3, c4 = st.columns(2)
    with c3:
        lv_s = pd.Series(dm.get("level_distribution", {})).rename("records").reset_index()
        lv_s.columns = ["Severity", "Records"]
        fig_lv = px.bar(lv_s, x="Severity", y="Records", log_y=True, color="Severity", title="Severity Distribution (Log Scale)",
                        color_discrete_map={"INFO": SUCCESS, "WARNING": WARNING, "ERROR": CRITICAL, "CRITICAL": CRITICAL})
        st.plotly_chart(style_fig(fig_lv, 290), use_container_width=True)
    with c4:
        err_l = pd.Series(dm.get("errors_per_1000_records_by_label", {})).rename("errors_per_1k").reset_index()
        err_l.columns = ["Scenario Label", "Errors / 1k"]
        fig_ec = px.bar(err_l, x="Scenario Label", y="Errors / 1k", color="Scenario Label", title="Error Rate by Scenario Label (/1k records)",
                        color_discrete_map={"Normal": SUCCESS, "Anomaly": CRITICAL, "unlabelled": TEXT_MUTED})
        st.plotly_chart(style_fig(fig_ec, 290), use_container_width=True)

    c5, c6 = st.columns(2)
    with c5:
        if ds_m == "loghub":
            api_m = get_api_latency_metrics("loghub")
            if api_m.get("available"):
                a1, a2, a3 = st.columns(3)
                a1.metric("API Requests", f"{api_m['requests']:,}")
                a2.metric("Median Latency", f"{api_m['median_ms']:.2f} ms")
                a3.metric("P95 Latency", f"{api_m['p95_ms']:.2f} ms")
                tl = _timeline_with_gaps(get_timeline("loghub"))
                if not tl.empty:
                    fig_tl = go.Figure()
                    fig_tl.add_trace(go.Scatter(x=tl.index, y=tl["INFO"], name="INFO", line=dict(color=MONO_BAR, width=1.4), connectgaps=False))
                    fig_tl.add_trace(go.Scatter(x=tl.index, y=tl["WARNING"], name="WARNING", line=dict(color=WARNING, width=1.4), connectgaps=False))
                    fig_tl.add_trace(go.Scatter(x=tl.index, y=tl["ERROR"], name="ERROR", line=dict(color=CRITICAL, width=1.6), connectgaps=False))
                    fig_tl.update_layout(title="LogHub Per-Minute Activity (gaps = unrecorded intervals)", yaxis_title="Records / min")
                    st.plotly_chart(style_fig(fig_tl, 240), use_container_width=True)
        else:
            abn_ev = get_event_summary(dataset="kalaki", only_in_abnormal=True)
            st.markdown(f"**Abnormal-Only Kalaki Event Templates ({len(abn_ev)})**")
            st.dataframe(abn_ev[["event_id", "event_template", "count_anomaly", "levels"]].head(12).rename(columns={
                "event_id": "Event ID", "event_template": "Template", "count_anomaly": "Anomaly Count", "levels": "Levels",
            }), use_container_width=True, height=270, hide_index=True)

    with c6:
        s_lab = seq[seq["label"].isin(["Normal", "Anomaly"])]
        fig_len = px.histogram(s_lab, x="length", color="label", barmode="overlay", nbins=45, title=f"VM Sequence Length Distribution ({ds_m})",
                               color_discrete_map={"Normal": SUCCESS, "Anomaly": CRITICAL},
                               labels={"length": "Events per VM Sequence", "label": "Scenario Label"})
        st.plotly_chart(style_fig(fig_len, 290), use_container_width=True)


# ===========================================================================
# 5A. FEATURE EXPLORER (MILESTONE 2 — Synced to Global Dataset)
# ===========================================================================
elif page == "Feature Explorer":
    ds_fe = st.session_state.global_dataset
    cat_list = load_feature_catalog()
    fe_comp = load_feature_comparison(ds_fe)
    fv_df = load_feature_vectors(ds_fe)
    als_fe = list(ag.alerts) if (ag.alerts and ag.dataset == ds_fe) else (
        load_saved_realtime_alerts() if ds_fe == "kalaki" else []
    )

    st.caption(f"Dataset Scope: `{ds_fe}` ({'VM-sequence windows' if ds_fe == 'kalaki' else '5-minute rolling time windows'})")
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Engineered Features", f"{len(cat_list)}")
    k2.metric("Feature Categories", "7")
    k3.metric(f"Held-Out Vectors ({ds_fe})", f"{len(fv_df):,}")
    k4.metric("Label Leakage", "0 Features")

    st.markdown("#### Raw Log to Numerical Feature Transformation")
    if not fv_df.empty:
        anom_rows = fv_df[fv_df["true_label_eval_only"] == "Anomaly"]
        sample_row = anom_rows.iloc[0] if not anom_rows.empty else fv_df.iloc[0]
        if ds_fe == "kalaki":
            raw_sample = query_logs(dataset="kalaki", instance_id=sample_row["window_id"], columns=["line_no", "level", "component", "instance_id", "event_id", "content"], limit=3)
        else:
            src_file = str(sample_row["window_id"]).split("@")[0]
            raw_sample = query_logs(dataset="loghub", columns=["source_file", "line_no", "timestamp", "level", "component", "event_id", "content"], limit=3)
        t_l, t_r = st.columns(2)
        with t_l:
            st.caption(f"Sample Raw Logs for `{sample_row['window_id']}`")
            st.dataframe(raw_sample, use_container_width=True, hide_index=True)
        with t_r:
            st.caption("Extracted Numerical Feature Vector (No IDs/Labels)")
            vec_preview = {k: round(float(sample_row[k]), 4) for k in ["log_volume", "error_count", "error_rate", "api_latency_median_ms", "window_duration_s", "unique_transition_count"] if k in sample_row}
            st.json(vec_preview)

    c_f1, c_f2 = st.columns(2)
    with c_f1:
        if not fe_comp.empty:
            st.markdown(f"#### Normal vs. Abnormal Feature Comparison ({ds_fe})")
            st.dataframe(fe_comp, use_container_width=True, height=280, hide_index=True)
    with c_f2:
        if not fv_df.empty:
            feat_opts = [c for c in CORE_FEATURE_NAMES if c in fv_df.columns]
            sel_feat = st.selectbox("Inspect Feature Distribution", feat_opts, index=feat_opts.index("error_rate") if "error_rate" in feat_opts else 0, key="fe_dist_sel")
            fig_fd = px.histogram(fv_df, x=sel_feat, color="true_label_eval_only", barmode="overlay", nbins=30,
                                  title=f"Distribution: {sel_feat} ({ds_fe})",
                                  color_discrete_map={"Normal": SUCCESS, "Anomaly": CRITICAL})
            st.plotly_chart(style_fig(fig_fd, 260), use_container_width=True)

    st.markdown("#### Feature Catalog & Dataset Availability (Kalaki vs. LogHub)")
    if cat_list:
        cat_df = pd.DataFrame(cat_list)
        cat_df["kalaki"] = cat_df["kalaki"].map({True: "Available", False: "Not Available"})
        cat_df["loghub"] = cat_df["loghub"].map({True: "Available", False: "Not Available"})
        st.dataframe(cat_df.rename(columns={
            "name": "Feature", "category": "Category", "unit": "Unit",
            "kalaki": "Kalaki", "loghub": "LogHub", "description": "Definition",
        }), use_container_width=True, height=240, hide_index=True)

    c_v1, c_v2 = st.columns(2)
    with c_v1:
        st.markdown(f"#### Pure ML Input Matrix ({ds_fe}, 25 Numeric Features Only)")
        if not fv_df.empty:
            ml_cols = [c for c in CORE_FEATURE_NAMES if c in fv_df.columns]
            st.dataframe(fv_df[ml_cols].head(20), use_container_width=True, height=230, hide_index=True)
            with st.expander("Evaluation Metadata (Held-Out Ground Truth — Excluded from ML Matrix)"):
                st.dataframe(fv_df[["window_id", "true_label_eval_only", "anomaly_score", "alert_decision"]].head(20), use_container_width=True, hide_index=True)
    with c_v2:
        st.markdown(f"#### Features Contributing to Alerts vs. Baseline ({ds_fe})")
        if als_fe:
            top_a = als_fe[0]
            obs = top_a.get("observed_value", {})
            base = top_a.get("normal_baseline", {})
            contrib = pd.DataFrame([
                {"Feature": k, "Observed": obs.get(k), "Normal Baseline": base.get(k)}
                for k in ("log_volume", "error_count", "error_rate", "compute_error_count", "unseen_event_count", "unseen_transition_count")
                if k in obs
            ])
            st.caption(f"Alert `{top_a['alert_id']}` ({top_a['component']}, score {top_a['anomaly_score']}/100)")
            st.dataframe(contrib, use_container_width=True, hide_index=True)
        else:
            st.info(f"No {ds_fe} alerts active yet. Run Live Monitoring on `{ds_fe}` to inspect alert feature contributions.")


# ===========================================================================
# 5B. DETECTION ENGINE
# ===========================================================================
elif page == "Detection Engine":
    ev = load_phase2_eval()
    comp_df = load_phase2_comp()
    preds_df = load_phase2_preds()

    if not ev:
        st.error("Phase 2 evaluation missing. Run `python -m agents.phase2_anomaly_runner`.")
        st.stop()

    eval_opts = list(ev["evaluations"].keys())
    default_eval = "kalaki_vm_sequences" if st.session_state.global_dataset == "kalaki" else "loghub_5min_windows"
    eval_key = st.selectbox(
        f"Evaluation Benchmark (Default synced to Global Dataset `{st.session_state.global_dataset}`)",
        eval_opts,
        index=eval_opts.index(default_eval) if default_eval in eval_opts else 0,
    )
    e_data = ev["evaluations"][eval_key]
    hyb = e_data["hybrid"]
    sub_c = comp_df[comp_df["evaluation"] == eval_key]

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Benchmark", eval_key.split("_")[0].upper())
    k2.metric("Precision", f"{hyb.get('precision', 0):.4f}")
    k3.metric("Recall", f"{hyb.get('recall', 0):.4f}")
    k4.metric("F1-Score", f"{hyb.get('f1', 0):.4f}")
    k5.metric("False Positive Rate", f"{hyb.get('false_positive_rate', 0):.2%}")

    st.caption(f"Score Semantics: {ev.get('score_semantics', SCORE_SEMANTICS)}")

    c1, c2 = st.columns(2)
    with c1:
        cm = hyb["confusion_matrix"]
        fig_cm = px.imshow([[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]], text_auto=True,
                           x=["Pred Normal", "Pred Anomaly"], y=["True Normal", "True Anomaly"],
                           color_continuous_scale=[[0, "#111111"], [1, "#FAFAFA"]],
                           title=f"Hybrid Confusion Matrix — {eval_key}")
        st.plotly_chart(style_fig(fig_cm, 290), use_container_width=True)
    with c2:
        fig_det = px.bar(sub_c, x="detector", y=["precision", "recall", "f1"], barmode="group",
                         title=f"Detector Comparison — {eval_key}",
                         color_discrete_sequence=[MONO_BAR, TEXT_MUTED, SUCCESS])
        st.plotly_chart(style_fig(fig_det, 290), use_container_width=True)

    st.dataframe(sub_c, use_container_width=True, hide_index=True)

    c3, c4 = st.columns(2)
    with c3:
        if not preds_df.empty and eval_key == "kalaki_vm_sequences":
            fig_dist = px.histogram(preds_df, x="anomaly_score", color="true_label_eval_only", barmode="group", nbins=15,
                                    title="Anomaly Score Distribution (Kalaki Held-Out)",
                                    color_discrete_map={"Normal": SUCCESS, "Anomaly": CRITICAL})
            st.plotly_chart(style_fig(fig_dist, 270), use_container_width=True)
        else:
            st.info("Score distribution histogram is generated for the primary Kalaki held-out benchmark; LogHub has 195/198 identical abnormal AIT sequences.")
    with c4:
        st.markdown(
            """
            <div class="lp-card">
                <div class="lp-card-title">Hybrid Architecture &amp; Partition Integrity</div>
                <ul style="color:#A3A3A3;font-size:12.5px;margin:0;padding-left:18px;">
                    <li><b>Isolation Forest (ML):</b> 200 trees on robust-scaled engineered + template features.</li>
                    <li><b>Statistical (MAD / Z-score):</b> Robust rolling MAD &amp; sequence-length/frequency Z-scores.</li>
                    <li><b>Event Novelty:</b> Unseen AIT event templates &amp; unseen transition bigrams.</li>
                    <li><b>Split Integrity:</b> 60/20/20 normal train/val/test; 0 VM ID overlap across splits.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )


# ===========================================================================
# 6. LIVE MONITORING (Main Evaluator Demo Page)
# ===========================================================================
elif page == "Live Monitoring":
    agent: RealtimeLogAnalysisAgent = st.session_state.replay_agent
    if st.session_state.replay_dataset != st.session_state.global_dataset:
        st.info(f"Independent Replay Stream: `{st.session_state.replay_dataset}` (Global Dataset selector is `{st.session_state.global_dataset}`).")

    c1, c2, c3, b1, b2, b3, b4 = st.columns([1.1, 2.0, 1.0, 0.75, 0.85, 0.75, 0.75])
    sel_ds = c1.selectbox("Dataset", ["kalaki", "loghub"], index=0 if st.session_state.replay_dataset == "kalaki" else 1, key="lm_ds")
    sc_opts = SCENARIOS_BY_DATASET[sel_ds]
    cur_sc = st.session_state.replay_scenario if st.session_state.replay_scenario in sc_opts else sc_opts[0]
    sel_sc = c2.selectbox("Scenario", sc_opts, index=sc_opts.index(cur_sc), key="lm_sc")
    sel_sp = c3.selectbox("Speed", [25, 100, 250, 500], index=[25, 100, 250, 500].index(st.session_state.replay_speed) if st.session_state.replay_speed in [25, 100, 250, 500] else 1, key="lm_sp")

    if sel_ds != st.session_state.replay_dataset or sel_sc != st.session_state.replay_scenario:
        _init_replay_state(sel_ds, sel_sc, sel_sp)
        st.rerun()
    elif sel_sp != st.session_state.replay_speed:
        st.session_state.replay_speed = sel_sp
        agent.set_speed(sel_sp)

    if b1.button("Start", use_container_width=True, key="lm_start"):
        agent.start()
        _run_replay_step()
        st.rerun()
    if agent.state == "RUNNING":
        if b2.button("Pause", use_container_width=True, key="lm_pause"):
            agent.pause()
            st.rerun()
    else:
        if b2.button("Resume", use_container_width=True, key="lm_resume"):
            if agent.state == "IDLE":
                agent.start()
            else:
                agent.resume()
            st.rerun()
    if b3.button("Step", use_container_width=True, key="lm_step"):
        if agent.state == "IDLE":
            agent.start()
        elif agent.state == "PAUSED":
            agent.resume()
        _run_replay_step()
        agent.pause()
        st.rerun()
    if b4.button("Reset", use_container_width=True, key="lm_reset"):
        _init_replay_state(sel_ds, sel_sc, sel_sp)
        st.rerun()

    @st.fragment(run_every=1.0 if agent.state == "RUNNING" else None)
    def render_live_monitoring():
        ag_l: RealtimeLogAnalysisAgent = st.session_state.replay_agent
        if ag_l.state == "RUNNING":
            _run_replay_step()

        st.progress(min(ag_l.progress_pct / 100.0, 1.0))
        st.caption(f"Position: `{ag_l.current_position_label}` · `{ag_l.cursor:,} / {ag_l.total_records:,}` (`{ag_l.progress_pct:.1f}%`)")

        k1, k2, k3, k4, k5, k6 = st.columns(6)
        k1.metric("Processed Logs", f"{ag_l.cursor:,}")
        k2.metric("Records / Tick", f"{st.session_state.last_batch_size}")
        k3.metric("Error Rate", f"{st.session_state.last_error_rate:.1f}/1k")
        k4.metric("Replay Alerts", f"{len(ag_l.alerts)}")
        k5.metric("Latest Score", f"{st.session_state.last_anomaly_score}/100")
        k6.metric("Latency", f"{st.session_state.last_inference_ms:.1f} ms")

        left_col, right_col = st.columns([7, 3])
        hist_df = pd.DataFrame(st.session_state.replay_history)

        with left_col:
            ca, cb = st.columns(2)
            with ca:
                if not hist_df.empty:
                    f_v = go.Figure()
                    f_v.add_trace(go.Scatter(x=hist_df["tick"], y=hist_df["log_rate"], name="Log Volume", line=dict(color=MONO_BAR, width=1.8)))
                    f_v.add_trace(go.Scatter(x=hist_df["tick"], y=hist_df["error_rate_per_1k"], name="Errors/1k", line=dict(color=CRITICAL, width=1.8), yaxis="y2"))
                    f_v.update_layout(title="Live Log Volume & Error Rate", yaxis2=dict(overlaying="y", side="right", showgrid=False))
                    st.plotly_chart(style_fig(f_v, 230), use_container_width=True)
                else:
                    st.info("Press Start or Step to begin replay.")
            with cb:
                if not hist_df.empty:
                    f_s = go.Figure()
                    f_s.add_trace(go.Scatter(x=hist_df["tick"], y=hist_df["anomaly_score"], name="Score", line=dict(color=MONO_BAR, width=1.8)))
                    f_s.add_hline(y=50, line_dash="dash", line_color=WARNING, annotation_text="Warning (50)")
                    f_s.add_hline(y=65, line_dash="dash", line_color=CRITICAL, annotation_text="High severity (65)")
                    f_s.update_layout(title="Anomaly Score Trend (0–100 Deviation)", yaxis=dict(range=[0, 105]))
                    st.plotly_chart(style_fig(f_s, 230), use_container_width=True)

            if not hist_df.empty and ag_l.dataset == "loghub" and hist_df["api_latency_ms"].notna().any():
                st.plotly_chart(style_fig(px.line(hist_df.dropna(subset=["api_latency_ms"]), x="tick", y="api_latency_ms", title="Observed API Latency (ms)", color_discrete_sequence=[MONO_BAR]), 190), use_container_width=True)

            tf1, tf2, tf3 = st.columns([2.0, 1.3, 1.0])
            lq = tf1.text_input("Filter terminal", placeholder="Search logs...", label_visibility="collapsed", key="lm_tq")
            llv = tf2.multiselect("Level", ["INFO", "WARNING", "ERROR", "CRITICAL"], label_visibility="collapsed", placeholder="All levels", key="lm_tlv")
            st.session_state.feed_paused = tf3.checkbox("Pause Feed", value=st.session_state.feed_paused, key="lm_fp")

            feed = list(st.session_state.live_feed)[::-1]
            if llv:
                feed = [r for r in feed if r.get("level") in llv]
            if lq:
                feed = [r for r in feed if lq.lower() in str(r.get("content", "")).lower()]

            rows_h = []
            for r in feed[:50]:
                lv = r.get("level", "INFO")
                c = CRITICAL if lv in ("ERROR", "CRITICAL") else (WARNING if lv == "WARNING" else TEXT_SEC)
                ts_ln = r.get("timestamp") if pd.notna(r.get("timestamp")) else f"L{r.get('line_no')}"
                msg = str(r.get("content", ""))[:140].replace("<", "&lt;").replace(">", "&gt;")
                rows_h.append(f"<div class='lp-log-line'><span style='color:{TEXT_MUTED};'>[{ts_ln}]</span> <span style='color:{c};font-weight:600;'>{lv:<7}</span> <span style='color:{TEXT_SEC};'>{r.get('component', '')}</span> <span style='color:{TEXT};'>{msg}</span></div>")
            st.markdown(f"<div class='lp-term'>{''.join(rows_h) if rows_h else '<span style=color:#737373>Waiting for logs...</span>'}</div>", unsafe_allow_html=True)

        with right_col:
            st.markdown("<div class='lp-card'><div class='lp-card-title'>Recent Anomalies</div>", unsafe_allow_html=True)
            als = list(ag_l.alerts)
            if not als:
                st.caption("No anomalies detected yet.")
            else:
                for al in als[:6]:
                    sev = al["severity"]
                    b_cls = "lp-badge-crit" if sev in ("High severity", "High") else "lp-badge-warn"
                    st.markdown(f"<span class='lp-badge {b_cls}'>{sev}</span> &nbsp; <span class='lp-mono' style='font-size:11.5px;'>{al['alert_id']} · {al['anomaly_score']}/100</span><div style='font-size:11px;color:{TEXT_MUTED};margin-bottom:6px;'>{al['component']}</div>", unsafe_allow_html=True)
                sel_al = st.selectbox("Inspect evidence", [a["alert_id"] for a in als[:15]], label_visibility="collapsed")
                chosen = next(a for a in als if a["alert_id"] == sel_al)
                st.caption(f"Detectors: {', '.join(chosen['triggered_detectors'])}")
                st.code("\n".join(chosen["supporting_raw_logs"][:2]), language="text")
                st.caption(f"Refs: {', '.join(chosen['source_references'])}")
            st.markdown("</div>", unsafe_allow_html=True)

            if ag_l.rolling_buffer:
                b_df = pd.DataFrame(list(ag_l.rolling_buffer))
                ac = b_df["component"].value_counts().head(5).reset_index()
                ac.columns = ["component", "count"]
                st.plotly_chart(style_fig(px.bar(ac, x="count", y="component", orientation="h", title="Affected Components", color_discrete_sequence=[MONO_BAR]), 210), use_container_width=True)

    render_live_monitoring()


# ===========================================================================
# 7. LOG ANALYSIS AGENT
# ===========================================================================
elif page == "Log Analysis Agent":
    als = list(ag.alerts) if ag.alerts else (load_saved_realtime_alerts() if st.session_state.global_dataset == "kalaki" else [])
    als_label = f"Live Replay Alerts ({ag.dataset})" if ag.alerts else f"Saved Replay Alerts ({st.session_state.global_dataset})"
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Agent Status", ag.state)
    k2.metric(als_label, f"{len(als)}")
    k3.metric("Dedup Suppressed", f"{ag.dedup_suppressed}")
    k4.metric("Stream", f"{ag.dataset}/{ag.scenario}")

    if not als:
        st.info("No anomalies available. Run Live Monitoring first.")
    else:
        for al in als[:15]:
            with st.expander(f"[{al['severity']}] {al['alert_id']} · {al['component']} · Score {al['anomaly_score']}/100"):
                m1, m2 = st.columns(2)
                with m1:
                    st.markdown("**Observed Signals & Identifiers**")
                    st.markdown(
                        f"- **Instance ID:** `{al.get('instance_id') or 'N/A'}`\n"
                        f"- **Request ID:** `{al.get('request_id') or 'N/A'}`\n"
                        f"- **Position:** `{al.get('timestamp_or_position')}`\n"
                        f"- **First Flagged Event Pos:** `{al.get('first_flagged_event_pos')}`\n"
                        f"- **Triggered Detectors:** `{', '.join(al.get('triggered_detectors', []))}`"
                    )
                    obs = al.get("observed_value", {})
                    base = al.get("normal_baseline", {})
                    cmp_df = pd.DataFrame([
                        {"Metric": k, "Observed": obs.get(k), "Normal Baseline": base.get(k)}
                        for k in ("log_volume", "error_count", "warning_count", "error_rate", "api_latency_median_ms", "unseen_event_count", "unseen_transition_count")
                        if k in obs
                    ])
                    st.dataframe(cmp_df, use_container_width=True, hide_index=True)
                with m2:
                    st.markdown("**Supporting Raw Log Evidence (Actual Data)**")
                    st.code("\n".join(al.get("supporting_raw_logs", [])), language="text")
                    st.caption(f"Source refs: {', '.join(al.get('source_references', []))}")
                    st.markdown(f"**Agent Explanation (`{al.get('explanation_source', 'deterministic')}`)**")
                    st.info(al.get("explanation", ""))


# ===========================================================================
# 8. FINDINGS & INSIGHTS
# ===========================================================================
elif page == "Findings & Insights":
    ev = load_phase2_eval()
    als = list(ag.alerts) if ag.alerts else load_saved_realtime_alerts()

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("<div class='lp-card'><div class='lp-card-title'>Milestone 1 Findings (Setup &amp; Exploration)</div>", unsafe_allow_html=True)
        fp = OUT.parent / "colab_outputs" / "milestone1_findings.md"
        st.markdown(fp.read_text(encoding="utf-8") if fp.exists() else "Not Available")
        st.markdown("</div>", unsafe_allow_html=True)
    with c2:
        st.markdown("<div class='lp-card'><div class='lp-card-title'>Milestone 2 Findings (Hybrid Detection)</div>", unsafe_allow_html=True)
        k_m = ev.get("evaluations", {}).get("kalaki_vm_sequences", {}).get("hybrid", {})
        l_m = ev.get("evaluations", {}).get("loghub_5min_windows", {}).get("hybrid", {})
        st.markdown(
            f"- **Kalaki Held-Out (`kalaki_vm_sequences`):** `F1={k_m.get('f1', 0):.4f}`, `Precision={k_m.get('precision', 0):.4f}`, `Recall={k_m.get('recall', 0):.4f}`, `FPR={k_m.get('false_positive_rate', 0):.2%}`\n"
            f"- **LogHub Held-Out (`loghub_5min_windows`):** `F1={l_m.get('f1', 0):.4f}`, `Precision={l_m.get('precision', 0):.4f}`, `Recall={l_m.get('recall', 0):.4f}`, `FPR={l_m.get('false_positive_rate', 0):.2%}`\n"
            f"- **Dataset Limitations:** Kalaki lacks timestamps; LogHub has `195/198` identical abnormal AIT sequences; no CPU/memory metrics exist in either dataset.\n"
            f"- **Model Limitations:** `anomaly_score` (`0–100`) is a baseline deviation index, not a failure probability.\n"
            f"- **Day 2 Handoff:** `outputs/realtime_alerts.json`, `outputs/realtime_alerts.csv`, `outputs/sequences.csv`, `outputs/structured_logs.parquet`."
        )
        st.markdown("</div>", unsafe_allow_html=True)

    if als:
        al_df = pd.DataFrame(als)
        st.markdown("#### Top Detected Anomalies & Affected Components")
        st.dataframe(al_df[["alert_id", "severity", "component", "anomaly_category", "anomaly_score", "instance_id"]].head(15), use_container_width=True, hide_index=True)

        d1, d2 = st.columns(2)
        d1.download_button("Export Anomalies (JSON)", data=json.dumps(als, indent=2), file_name="logpulse_anomalies.json", mime="application/json", use_container_width=True)
        d2.download_button("Export Anomalies (CSV)", data=al_df.drop(columns=["observed_value", "normal_baseline"], errors="ignore").to_csv(index=False), file_name="logpulse_anomalies.csv", mime="text/csv", use_container_width=True)
