"""
Last Mile Fulfillment Analytics — Main Entry Point
===================================================
Run with:  streamlit run app.py
"""

import sys
from pathlib import Path

import streamlit as st

# ── Path setup ────────────────────────────────────────────────────────────────
ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))

from shared.theme import apply_theme, kpi_card, data_source_badge
from shared.config import COLORS

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Last Mile Fulfillment Analytics",
    page_icon="🚚",
    layout="wide",
    initial_sidebar_state="expanded",
)

apply_theme()

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown(
        f"""
        <div style="
            text-align:center;
            padding: 20px 10px 16px;
            border-bottom: 1px solid {COLORS['border']};
            margin-bottom: 16px;
        ">
            <div style="font-size:2.4rem; margin-bottom:6px;">🚚</div>
            <div style="
                font-size:1.05rem;
                font-weight:700;
                color:{COLORS['text_primary']};
                letter-spacing:0.02em;
            ">Fulfillment Analytics</div>
            <div style="
                font-size:0.75rem;
                color:{COLORS['text_muted']};
                margin-top:4px;
            ">Last Mile Intelligence Platform</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("#### Navigation")
    st.markdown(
        f"""
        <div style="color:{COLORS['text_secondary']}; font-size:0.88rem; line-height:1.8;">
        <b style="color:{COLORS['accent_blue']};">01</b> Executive Summary<br>
        <b style="color:{COLORS['accent_blue']};">02</b> Delivery Performance<br>
        <b style="color:{COLORS['accent_blue']};">03</b> CSAT Drivers<br>
        <b style="color:{COLORS['accent_blue']};">04</b> Predictive Risk Board<br>
        <b style="color:{COLORS['accent_blue']};">05</b> Seller Benchmarking
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("---")

    # Data source indicator
    try:
        from pipelines.data_loader import get_data
        _df, _is_real = get_data()
        st.markdown(data_source_badge(_is_real), unsafe_allow_html=True)
        st.markdown(
            f"<p style='color:{COLORS['text_muted']};font-size:0.8rem;margin-top:6px;'>"
            f"{len(_df):,} orders loaded</p>",
            unsafe_allow_html=True,
        )
    except Exception:
        st.markdown(
            f"<span style='color:{COLORS['accent_amber']};font-size:0.8rem;'>Data loading…</span>",
            unsafe_allow_html=True,
        )

    st.markdown("---")
    st.markdown(
        f"<p style='color:{COLORS['text_muted']};font-size:0.75rem;'>"
        "Built with Streamlit · XGBoost · Plotly<br>"
        "Portfolio project — Matt Hammack"
        "</p>",
        unsafe_allow_html=True,
    )

# ── Main area ─────────────────────────────────────────────────────────────────

# Hero section
st.markdown(
    f"""
    <div style="
        background: linear-gradient(135deg, #1A1F2E 0%, #0F1420 50%, #14192A 100%);
        border: 1px solid {COLORS['border_accent']};
        border-radius: 16px;
        padding: 40px 48px;
        margin-bottom: 32px;
        position: relative;
        overflow: hidden;
    ">
        <div style="
            position:absolute; top:0; left:0; right:0; height:4px;
            background: linear-gradient(90deg, {COLORS['accent_blue']}, {COLORS['accent_purple']}, {COLORS['accent_teal']});
        "></div>
        <div style="font-size:0.8rem; color:{COLORS['accent_teal']}; font-weight:600;
                    letter-spacing:0.12em; text-transform:uppercase; margin-bottom:12px;">
            Senior Manager Analytics — Portfolio Project
        </div>
        <h1 style="
            font-size:2.6rem; font-weight:800; color:{COLORS['text_primary']};
            margin:0 0 12px; line-height:1.15;
        ">Last Mile Fulfillment<br>Analytics Platform</h1>
        <p style="
            font-size:1.1rem; color:{COLORS['text_secondary']};
            max-width:640px; line-height:1.6; margin:0;
        ">
            End-to-end visibility into delivery performance, customer satisfaction drivers,
            predictive SLA risk scoring, and seller benchmarking — powered by the
            <b style="color:{COLORS['accent_blue']};">Olist Brazilian E-Commerce</b> dataset
            with ML-driven insights.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

# KPI preview row
try:
    from pipelines.data_loader import get_data as _gd
    _df2, _real2 = _gd()
    on_time = (~_df2["is_late"]).mean() * 100
    avg_csat = _df2["review_score"].mean()
    sla_br = _df2["sla_breach"].mean() * 100

    kc1, kc2, kc3 = st.columns(3)
    with kc1:
        st.markdown(
            kpi_card("On-Time Delivery", f"{on_time:.1f}%", "All-time network rate", "pos" if on_time > 75 else "neg"),
            unsafe_allow_html=True,
        )
    with kc2:
        st.markdown(
            kpi_card("Avg CSAT Score", f"{avg_csat:.2f} / 5", "Customer review average", "pos" if avg_csat >= 4 else "neutral"),
            unsafe_allow_html=True,
        )
    with kc3:
        st.markdown(
            kpi_card("SLA Breach Rate", f"{sla_br:.1f}%", "Deliveries > 3 days late", "neg" if sla_br > 10 else "pos"),
            unsafe_allow_html=True,
        )
except Exception:
    st.info("Loading data… Please wait a moment then refresh.")

st.markdown("<br>", unsafe_allow_html=True)

# Navigation instructions
st.markdown(
    f"""
    <div style="
        background:{COLORS['bg_card']};
        border:1px solid {COLORS['border']};
        border-radius:12px;
        padding:24px 32px;
    ">
        <h3 style="margin-top:0; color:{COLORS['text_primary']};">How to Use This App</h3>
        <div style="display:grid; grid-template-columns: repeat(3, 1fr); gap:20px; margin-top:16px;">
            <div>
                <div style="color:{COLORS['accent_blue']}; font-weight:700; font-size:0.85rem;
                            text-transform:uppercase; letter-spacing:0.05em; margin-bottom:8px;">
                    📊 Executive Summary
                </div>
                <div style="color:{COLORS['text_secondary']}; font-size:0.88rem; line-height:1.5;">
                    High-level KPIs, monthly on-time trends, CSAT distribution,
                    and top-3 network insights for leadership briefings.
                </div>
            </div>
            <div>
                <div style="color:{COLORS['accent_blue']}; font-weight:700; font-size:0.85rem;
                            text-transform:uppercase; letter-spacing:0.05em; margin-bottom:8px;">
                    🚚 Delivery Performance
                </div>
                <div style="color:{COLORS['text_secondary']}; font-size:0.88rem; line-height:1.5;">
                    Drill into delivery distributions, day-of-week heatmaps,
                    state-level on-time rates, and worst delay cases.
                </div>
            </div>
            <div>
                <div style="color:{COLORS['accent_blue']}; font-weight:700; font-size:0.85rem;
                            text-transform:uppercase; letter-spacing:0.05em; margin-bottom:8px;">
                    ⭐ CSAT Drivers
                </div>
                <div style="color:{COLORS['text_secondary']}; font-size:0.88rem; line-height:1.5;">
                    ML model showing what drives customer satisfaction,
                    with feature importances and regression analysis.
                </div>
            </div>
            <div>
                <div style="color:{COLORS['accent_purple']}; font-weight:700; font-size:0.85rem;
                            text-transform:uppercase; letter-spacing:0.05em; margin-bottom:8px;">
                    ⚠️ Predictive Risk Board
                </div>
                <div style="color:{COLORS['text_secondary']}; font-size:0.88rem; line-height:1.5;">
                    Real-time SLA risk scoring with Critical/High/Medium/Low tiers
                    and top 20 highest-risk orders for proactive escalation.
                </div>
            </div>
            <div>
                <div style="color:{COLORS['accent_purple']}; font-weight:700; font-size:0.85rem;
                            text-transform:uppercase; letter-spacing:0.05em; margin-bottom:8px;">
                    🏪 Seller Benchmarking
                </div>
                <div style="color:{COLORS['text_secondary']}; font-size:0.88rem; line-height:1.5;">
                    Quadrant analysis of all sellers — identify stars, improvement
                    targets, and SLA breach outliers at a glance.
                </div>
            </div>
            <div>
                <div style="color:{COLORS['accent_teal']}; font-weight:700; font-size:0.85rem;
                            text-transform:uppercase; letter-spacing:0.05em; margin-bottom:8px;">
                    🔧 Getting Started
                </div>
                <div style="color:{COLORS['text_secondary']}; font-size:0.88rem; line-height:1.5;">
                    Place Olist CSVs in <code>data/</code> for real data,
                    or run as-is with synthetic demo data. See <code>data/README.md</code>.
                </div>
            </div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown("<br>", unsafe_allow_html=True)
st.markdown(
    f"<p style='color:{COLORS['text_muted']};font-size:0.8rem;text-align:center;'>"
    "Use the sidebar to navigate between pages · Data refreshes automatically on file change"
    "</p>",
    unsafe_allow_html=True,
)
