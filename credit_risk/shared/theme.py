"""
Shared Streamlit theme utilities: CSS injection, KPI cards, insight boxes.
"""

import streamlit as st
from shared.config import COLORS, TIER_COLORS, fmt_currency, fmt_pct


def apply_theme():
    """Inject global CSS for dark finance theme."""
    st.markdown(
        """
        <style>
        /* ── Root Variables ── */
        :root {
            --bg-dark: #0f172a;
            --bg-card: #1e293b;
            --bg-surface: #1e1e2e;
            --color-primary: #3b82f6;
            --color-secondary: #8b5cf6;
            --color-accent: #06b6d4;
            --text-primary: #f8fafc;
            --text-secondary: #94a3b8;
            --risk-low: #22c55e;
            --risk-medium: #eab308;
            --risk-high: #f97316;
            --risk-critical: #ef4444;
        }

        /* ── App Background ── */
        .stApp {
            background: linear-gradient(135deg, #0f172a 0%, #1e1e2e 100%);
        }

        /* ── Sidebar ── */
        [data-testid="stSidebar"] {
            background: #1e293b;
            border-right: 1px solid rgba(59,130,246,0.2);
        }
        [data-testid="stSidebar"] .stMarkdown {
            color: var(--text-primary);
        }

        /* ── Main content ── */
        .main .block-container {
            padding-top: 1.5rem;
        }

        /* ── KPI Card ── */
        .kpi-card {
            background: linear-gradient(135deg, #1e293b 0%, #0f172a 100%);
            border: 1px solid rgba(59,130,246,0.25);
            border-radius: 12px;
            padding: 1.2rem 1.4rem;
            text-align: center;
            transition: border-color 0.2s;
        }
        .kpi-card:hover {
            border-color: rgba(59,130,246,0.6);
        }
        .kpi-label {
            font-size: 0.78rem;
            font-weight: 600;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            color: #94a3b8;
            margin-bottom: 0.35rem;
        }
        .kpi-value {
            font-size: 2rem;
            font-weight: 700;
            color: #f8fafc;
            line-height: 1.1;
        }
        .kpi-delta-pos {
            font-size: 0.8rem;
            color: #22c55e;
            margin-top: 0.25rem;
        }
        .kpi-delta-neg {
            font-size: 0.8rem;
            color: #ef4444;
            margin-top: 0.25rem;
        }
        .kpi-delta-neutral {
            font-size: 0.8rem;
            color: #94a3b8;
            margin-top: 0.25rem;
        }

        /* ── Insight Box ── */
        .insight-box {
            background: rgba(59,130,246,0.08);
            border-left: 3px solid #3b82f6;
            border-radius: 0 8px 8px 0;
            padding: 0.8rem 1rem;
            margin: 0.5rem 0;
            color: #e2e8f0;
            font-size: 0.9rem;
            line-height: 1.5;
        }
        .insight-box.warning {
            background: rgba(234,179,8,0.08);
            border-left-color: #eab308;
        }
        .insight-box.danger {
            background: rgba(239,68,68,0.08);
            border-left-color: #ef4444;
        }
        .insight-box.success {
            background: rgba(34,197,94,0.08);
            border-left-color: #22c55e;
        }

        /* ── Data Source Badge ── */
        .data-badge {
            display: inline-block;
            font-size: 0.7rem;
            font-weight: 600;
            letter-spacing: 0.06em;
            padding: 0.2rem 0.6rem;
            border-radius: 999px;
            text-transform: uppercase;
        }
        .data-badge.real {
            background: rgba(34,197,94,0.15);
            color: #22c55e;
            border: 1px solid rgba(34,197,94,0.3);
        }
        .data-badge.synthetic {
            background: rgba(234,179,8,0.15);
            color: #eab308;
            border: 1px solid rgba(234,179,8,0.3);
        }

        /* ── Risk Tier Badges ── */
        .risk-low      { color: #22c55e; font-weight: 600; }
        .risk-medium   { color: #eab308; font-weight: 600; }
        .risk-high     { color: #f97316; font-weight: 600; }
        .risk-critical { color: #ef4444; font-weight: 600; }

        /* ── Section Headers ── */
        .section-header {
            font-size: 1.1rem;
            font-weight: 700;
            color: #f8fafc;
            padding-bottom: 0.4rem;
            border-bottom: 2px solid rgba(59,130,246,0.3);
            margin-bottom: 1rem;
        }

        /* ── Table styling ── */
        .dataframe thead th {
            background: #1e293b !important;
            color: #94a3b8 !important;
            font-size: 0.8rem !important;
            text-transform: uppercase;
            letter-spacing: 0.05em;
        }

        /* ── Hide Streamlit branding ── */
        #MainMenu { visibility: hidden; }
        footer { visibility: hidden; }
        </style>
        """,
        unsafe_allow_html=True,
    )


def kpi_card(
    label: str,
    value: str,
    delta: str | None = None,
    delta_positive: bool | None = None,
    help_text: str | None = None,
) -> None:
    """
    Render a styled KPI card.

    Parameters
    ----------
    label : metric name
    value : formatted value string
    delta : optional delta text (e.g. "+2.3% QoQ")
    delta_positive : True=green, False=red, None=neutral
    help_text : optional tooltip text
    """
    if delta:
        if delta_positive is True:
            delta_html = f'<div class="kpi-delta-pos">&#9650; {delta}</div>'
        elif delta_positive is False:
            delta_html = f'<div class="kpi-delta-neg">&#9660; {delta}</div>'
        else:
            delta_html = f'<div class="kpi-delta-neutral">&#8212; {delta}</div>'
    else:
        delta_html = ""

    help_attr = f'title="{help_text}"' if help_text else ""

    st.markdown(
        f"""
        <div class="kpi-card" {help_attr}>
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            {delta_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def insight_box(text: str, level: str = "info") -> None:
    """
    Render an insight/callout box.

    Parameters
    ----------
    text : insight text (HTML allowed)
    level : "info" (blue) | "warning" (yellow) | "danger" (red) | "success" (green)
    """
    css_class = {
        "info": "insight-box",
        "warning": "insight-box warning",
        "danger": "insight-box danger",
        "success": "insight-box success",
    }.get(level, "insight-box")

    st.markdown(
        f'<div class="{css_class}">{text}</div>',
        unsafe_allow_html=True,
    )


def data_source_badge(is_real: bool) -> None:
    """Display data source indicator badge."""
    if is_real:
        st.markdown(
            '<span class="data-badge real">&#9679; Live Data — Home Credit Dataset</span>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            '<span class="data-badge synthetic">&#9650; Synthetic Data — Demo Mode</span>',
            unsafe_allow_html=True,
        )


def section_header(title: str) -> None:
    """Render a styled section header."""
    st.markdown(
        f'<div class="section-header">{title}</div>',
        unsafe_allow_html=True,
    )


def render_sidebar_nav(current_page: str = "") -> None:
    """Render sidebar branding and navigation links."""
    st.sidebar.markdown(
        """
        <div style="text-align:center; padding: 1rem 0 1.5rem 0;">
            <div style="font-size: 2.5rem;">💳</div>
            <div style="font-size: 1.1rem; font-weight: 700; color: #f8fafc; margin-top:0.3rem;">
                Credit Risk Analytics
            </div>
            <div style="font-size: 0.75rem; color: #94a3b8; margin-top:0.2rem;">
                Portfolio Intelligence Platform
            </div>
        </div>
        <hr style="border:none; border-top:1px solid rgba(59,130,246,0.2); margin:0 0 1rem 0;">
        """,
        unsafe_allow_html=True,
    )

    nav_items = [
        ("🏠", "Home", "app"),
        ("📊", "Portfolio Overview", "1_Portfolio_Overview"),
        ("🎯", "Default Scorecard", "2_Default_Scorecard"),
        ("👥", "Customer Segmentation", "3_Customer_Segmentation"),
        ("📈", "Performance Analytics", "4_Performance_Analytics"),
        ("⚠️", "Stress Testing", "5_Stress_Testing"),
    ]

    for icon, label, key in nav_items:
        active = "background:rgba(59,130,246,0.15); border-radius:6px;" if key in current_page else ""
        st.sidebar.markdown(
            f"""
            <div style="padding:0.4rem 0.8rem; margin:0.15rem 0; {active}">
                <span style="font-size:1rem;">{icon}</span>
                <span style="font-size:0.9rem; color:#e2e8f0; margin-left:0.5rem;">{label}</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.sidebar.markdown(
        """
        <hr style="border:none; border-top:1px solid rgba(59,130,246,0.15); margin:1rem 0 0.5rem 0;">
        <div style="font-size:0.7rem; color:#475569; text-align:center;">
            Home Credit Default Risk<br>Dataset (Kaggle) or Synthetic
        </div>
        """,
        unsafe_allow_html=True,
    )
