"""
Shared theme utilities for the Last Mile Fulfillment Analytics app.
Provides consistent dark-themed styling, KPI cards, and insight components.
"""

import streamlit as st


def apply_theme():
    """Inject global CSS for dark theme, card styles, and metric overrides."""
    st.markdown(
        """
        <style>
        /* ── Base ── */
        html, body, [data-testid="stAppViewContainer"] {
            background-color: #0F1117;
            color: #F4F4F4;
        }
        [data-testid="stSidebar"] {
            background-color: #161B27;
            border-right: 1px solid #2A2F3E;
        }
        [data-testid="stSidebar"] .stMarkdown p,
        [data-testid="stSidebar"] label {
            color: #C8CDD8;
        }

        /* ── Section headers ── */
        h1, h2, h3, h4 {
            color: #F4F4F4;
            font-family: 'Inter', 'Segoe UI', sans-serif;
        }
        h1 { font-size: 2.0rem; font-weight: 700; }
        h2 { font-size: 1.5rem; font-weight: 600; }
        h3 { font-size: 1.15rem; font-weight: 600; }

        /* ── KPI Card ── */
        .kpi-card {
            background: linear-gradient(135deg, #1A1F2E 0%, #222840 100%);
            border: 1px solid #2A3050;
            border-radius: 12px;
            padding: 20px 24px;
            text-align: center;
            position: relative;
            overflow: hidden;
        }
        .kpi-card::before {
            content: '';
            position: absolute;
            top: 0; left: 0; right: 0;
            height: 3px;
            background: linear-gradient(90deg, #4E9AF1, #7B61FF);
        }
        .kpi-label {
            font-size: 0.78rem;
            font-weight: 600;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            color: #8B93A8;
            margin-bottom: 8px;
        }
        .kpi-value {
            font-size: 2.2rem;
            font-weight: 700;
            color: #F4F4F4;
            line-height: 1.1;
        }
        .kpi-delta-pos {
            font-size: 0.82rem;
            color: #4CAF7D;
            margin-top: 6px;
            font-weight: 500;
        }
        .kpi-delta-neg {
            font-size: 0.82rem;
            color: #F05A5A;
            margin-top: 6px;
            font-weight: 500;
        }
        .kpi-delta-neutral {
            font-size: 0.82rem;
            color: #8B93A8;
            margin-top: 6px;
            font-weight: 500;
        }

        /* ── Insight Box ── */
        .insight-box {
            background: linear-gradient(135deg, #1A2340 0%, #1E2850 100%);
            border-left: 4px solid #4E9AF1;
            border-radius: 0 10px 10px 0;
            padding: 16px 20px;
            margin: 8px 0;
        }
        .insight-box.warning {
            border-left-color: #F0A020;
            background: linear-gradient(135deg, #2A1E10 0%, #302415 100%);
        }
        .insight-box.success {
            border-left-color: #4CAF7D;
            background: linear-gradient(135deg, #0F2A1A 0%, #142E1E 100%);
        }
        .insight-box.critical {
            border-left-color: #F05A5A;
            background: linear-gradient(135deg, #2A1010 0%, #301414 100%);
        }
        .insight-title {
            font-size: 0.85rem;
            font-weight: 700;
            letter-spacing: 0.05em;
            text-transform: uppercase;
            color: #8B93A8;
            margin-bottom: 6px;
        }
        .insight-text {
            font-size: 0.95rem;
            color: #D0D5E8;
            line-height: 1.5;
        }

        /* ── Data Source Badge ── */
        .badge-real {
            display: inline-block;
            background: #0D2B1A;
            border: 1px solid #4CAF7D;
            color: #4CAF7D;
            font-size: 0.75rem;
            font-weight: 600;
            padding: 3px 10px;
            border-radius: 20px;
            letter-spacing: 0.05em;
        }
        .badge-synthetic {
            display: inline-block;
            background: #2A1E0A;
            border: 1px solid #F0A020;
            color: #F0A020;
            font-size: 0.75rem;
            font-weight: 600;
            padding: 3px 10px;
            border-radius: 20px;
            letter-spacing: 0.05em;
        }

        /* ── Streamlit metric override ── */
        [data-testid="metric-container"] {
            background: #1A1F2E;
            border: 1px solid #2A3050;
            border-radius: 10px;
            padding: 12px 16px;
        }
        [data-testid="stMetricLabel"] { color: #8B93A8; }
        [data-testid="stMetricValue"] { color: #F4F4F4; }
        [data-testid="stMetricDelta"] svg { display: none; }

        /* ── Tables ── */
        .dataframe thead th {
            background-color: #1A1F2E !important;
            color: #8B93A8 !important;
            font-size: 0.78rem !important;
            letter-spacing: 0.05em;
        }
        .dataframe tbody tr:nth-child(even) { background-color: #161B27; }
        .dataframe tbody tr:hover { background-color: #222840 !important; }

        /* ── Divider ── */
        hr { border-color: #2A2F3E; }

        /* ── Scrollbar ── */
        ::-webkit-scrollbar { width: 6px; height: 6px; }
        ::-webkit-scrollbar-track { background: #0F1117; }
        ::-webkit-scrollbar-thumb { background: #2A3050; border-radius: 3px; }
        </style>
        """,
        unsafe_allow_html=True,
    )


def kpi_card(label: str, value: str, delta: str = "", delta_direction: str = "neutral") -> str:
    """
    Return HTML for a styled KPI card.

    Parameters
    ----------
    label : str
        Short metric name shown above the value.
    value : str
        Formatted metric value (e.g. '87.3%').
    delta : str
        Delta string (e.g. '+2.1% vs prior month'). Empty to hide.
    delta_direction : str
        'pos', 'neg', or 'neutral' controls delta colour.
    """
    delta_class = {
        "pos": "kpi-delta-pos",
        "neg": "kpi-delta-neg",
        "neutral": "kpi-delta-neutral",
    }.get(delta_direction, "kpi-delta-neutral")

    delta_html = f'<div class="{delta_class}">{delta}</div>' if delta else ""

    return f"""
    <div class="kpi-card">
        <div class="kpi-label">{label}</div>
        <div class="kpi-value">{value}</div>
        {delta_html}
    </div>
    """


def insight_box(title: str, text: str, variant: str = "info") -> str:
    """
    Return HTML for a styled insight callout box.

    Parameters
    ----------
    title : str
        Short header for the insight.
    text : str
        Body of the insight.
    variant : str
        'info' (default blue), 'warning' (amber), 'success' (green), 'critical' (red).
    """
    css_class = "insight-box"
    if variant in ("warning", "success", "critical"):
        css_class += f" {variant}"

    return f"""
    <div class="{css_class}">
        <div class="insight-title">{title}</div>
        <div class="insight-text">{text}</div>
    </div>
    """


def data_source_badge(is_real: bool) -> str:
    """Return HTML badge indicating data source."""
    if is_real:
        return '<span class="badge-real">&#9679; LIVE DATA — Olist Dataset</span>'
    return '<span class="badge-synthetic">&#9651; SYNTHETIC DATA — Demo Mode</span>'
