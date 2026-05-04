import streamlit as st
from .config import COLORS


def apply_theme():
    st.markdown(f"""
    <style>
        /* Global */
        .stApp {{ background-color: {COLORS['bg_dark']}; color: {COLORS['text_primary']}; }}
        section[data-testid="stSidebar"] {{ background-color: {COLORS['bg_card']}; border-right: 1px solid {COLORS['border']}; }}

        /* Metric cards */
        [data-testid="stMetric"] {{
            background: {COLORS['bg_card']};
            border: 1px solid {COLORS['border']};
            border-radius: 8px;
            padding: 16px 20px;
        }}
        [data-testid="stMetricLabel"] {{ color: {COLORS['text_secondary']} !important; font-size: 0.8rem; text-transform: uppercase; letter-spacing: 0.08em; }}
        [data-testid="stMetricValue"] {{ color: {COLORS['text_primary']} !important; font-size: 2rem; font-weight: 600; }}
        [data-testid="stMetricDelta"] {{ font-size: 0.85rem; }}

        /* Dataframes */
        [data-testid="stDataFrame"] {{ border: 1px solid {COLORS['border']}; border-radius: 8px; }}

        /* Headers */
        h1, h2, h3 {{ color: {COLORS['text_primary']}; }}
        h1 {{ font-size: 1.8rem; font-weight: 700; border-bottom: 2px solid {COLORS['primary']}; padding-bottom: 8px; }}
        h2 {{ font-size: 1.3rem; font-weight: 600; color: {COLORS['text_secondary']}; }}

        /* Divider */
        hr {{ border-color: {COLORS['border']}; }}

        /* Tabs */
        button[data-baseweb="tab"] {{ color: {COLORS['text_secondary']}; }}
        button[data-baseweb="tab"][aria-selected="true"] {{ color: {COLORS['primary']}; border-bottom-color: {COLORS['primary']}; }}

        /* Select/Input */
        [data-baseweb="select"] > div {{ background-color: {COLORS['bg_surface']}; border-color: {COLORS['border']}; }}

        /* Insight box */
        .insight-box {{
            background: {COLORS['bg_surface']};
            border-left: 4px solid {COLORS['primary']};
            border-radius: 0 8px 8px 0;
            padding: 12px 16px;
            margin: 8px 0;
            font-size: 0.9rem;
        }}
        .insight-warning {{ border-left-color: {COLORS['warning']}; }}
        .insight-success {{ border-left-color: {COLORS['success']}; }}
        .insight-danger {{ border-left-color: {COLORS['danger']}; }}

        /* Data source badge */
        .data-badge {{
            display: inline-block;
            padding: 2px 10px;
            border-radius: 12px;
            font-size: 0.75rem;
            font-weight: 600;
            letter-spacing: 0.05em;
        }}
        .data-badge-real {{ background: {COLORS['success']}22; color: {COLORS['success']}; border: 1px solid {COLORS['success']}44; }}
        .data-badge-synthetic {{ background: {COLORS['warning']}22; color: {COLORS['warning']}; border: 1px solid {COLORS['warning']}44; }}
    </style>
    """, unsafe_allow_html=True)


def kpi_card(label: str, value: str, delta: str = None, delta_good: bool = True):
    delta_color = COLORS["success"] if delta_good else COLORS["danger"]
    delta_html = f'<div style="color:{delta_color};font-size:0.85rem;margin-top:4px">{delta}</div>' if delta else ""
    st.markdown(f"""
    <div style="background:{COLORS['bg_card']};border:1px solid {COLORS['border']};border-radius:8px;padding:20px;text-align:center">
        <div style="color:{COLORS['text_secondary']};font-size:0.75rem;text-transform:uppercase;letter-spacing:0.08em">{label}</div>
        <div style="color:{COLORS['text_primary']};font-size:2rem;font-weight:700;margin-top:8px">{value}</div>
        {delta_html}
    </div>
    """, unsafe_allow_html=True)


def status_badge(text: str, status: str = "neutral"):
    color_map = {
        "good": COLORS["success"],
        "warning": COLORS["warning"],
        "bad": COLORS["danger"],
        "neutral": COLORS["neutral"],
        "info": COLORS["primary"],
    }
    c = color_map.get(status, COLORS["neutral"])
    st.markdown(f'<span style="background:{c}22;color:{c};border:1px solid {c}44;padding:3px 10px;border-radius:12px;font-size:0.8rem;font-weight:600">{text}</span>', unsafe_allow_html=True)


def insight_box(text: str, kind: str = "info"):
    cls = {"info": "", "warning": "insight-warning", "success": "insight-success", "danger": "insight-danger"}.get(kind, "")
    st.markdown(f'<div class="insight-box {cls}">{text}</div>', unsafe_allow_html=True)


def data_source_badge(is_real: bool):
    if is_real:
        st.markdown('<span class="data-badge data-badge-real">● LIVE DATA</span>', unsafe_allow_html=True)
    else:
        st.markdown('<span class="data-badge data-badge-synthetic">◎ SYNTHETIC DATA</span>', unsafe_allow_html=True)
