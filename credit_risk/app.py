"""
Credit Risk & Performance Analytics — Main Entry Point
Run with:  streamlit run app.py
"""

import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).parent))

from shared.theme import apply_theme, kpi_card, data_source_badge
from shared.config import COLORS, fmt_currency, fmt_pct, APP_TITLE, APP_ICON

st.set_page_config(
    page_title="Credit Risk Analytics",
    page_icon="💳",
    layout="wide",
    initial_sidebar_state="expanded",
)

apply_theme()

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown(
        f"""
        <div style="text-align:center;padding:16px 8px 20px;
                    border-bottom:1px solid rgba(59,130,246,0.2);margin-bottom:16px;">
            <div style="font-size:2.2rem;margin-bottom:6px;">💳</div>
            <div style="font-size:1.05rem;font-weight:700;color:{COLORS['text_primary']};">
                Credit Risk Analytics
            </div>
            <div style="font-size:0.73rem;color:{COLORS['text_muted']};margin-top:4px;">
                Portfolio Intelligence Platform
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown("#### Navigation")
    st.markdown(
        f"""
        <div style="color:{COLORS['text_secondary']};font-size:0.88rem;line-height:2.0;">
        <b style="color:{COLORS['primary']};">01</b> Portfolio Overview<br>
        <b style="color:{COLORS['primary']};">02</b> Default Scorecard<br>
        <b style="color:{COLORS['primary']};">03</b> Customer Segmentation<br>
        <b style="color:{COLORS['primary']};">04</b> Performance Analytics<br>
        <b style="color:{COLORS['primary']};">05</b> Stress Testing
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.divider()
    try:
        from pipelines.data_loader import get_data
        df, is_real = get_data()
        data_source_badge(is_real)
        total_exposure = df["AMT_CREDIT"].sum()
        st.markdown(
            f"<p style='color:{COLORS['text_muted']};font-size:0.8rem;margin-top:6px;'>"
            f"{len(df):,} applications · {fmt_currency(total_exposure)} exposure</p>",
            unsafe_allow_html=True,
        )
    except Exception:
        pass
    st.divider()
    st.markdown(
        f"<p style='color:{COLORS['text_muted']};font-size:0.75rem;'>"
        "Built with Streamlit · LightGBM · SHAP<br>"
        "Portfolio Project — Matt Hammack"
        "</p>",
        unsafe_allow_html=True,
    )

# ── Hero ──────────────────────────────────────────────────────────────────────
st.markdown(
    f"""
    <div style="
        background: linear-gradient(135deg, #0f172a 0%, #1e1e2e 50%, #0f172a 100%);
        border: 1px solid rgba(59,130,246,0.2);
        border-radius: 16px;
        padding: 40px 48px;
        margin-bottom: 32px;
        position: relative;
        overflow: hidden;
    ">
        <div style="position:absolute;top:0;left:0;right:0;height:3px;
                    background:linear-gradient(90deg,{COLORS['primary']},{COLORS['secondary']},{COLORS['accent']});"></div>
        <div style="font-size:0.78rem;color:{COLORS['accent']};font-weight:700;
                    letter-spacing:0.14em;text-transform:uppercase;margin-bottom:12px;">
            Senior Manager Analytics · Portfolio Project
        </div>
        <h1 style="font-size:2.6rem;font-weight:800;color:{COLORS['text_primary']};
                   margin:0 0 14px;line-height:1.15;">
            Credit Risk &amp;<br>Performance Analytics
        </h1>
        <p style="font-size:1.05rem;color:{COLORS['text_secondary']};
                  max-width:680px;line-height:1.65;margin:0;">
            End-to-end credit portfolio intelligence — LightGBM default prediction,
            traditional scorecards, customer segmentation, vintage analysis, and
            stress testing powered by the
            <b style="color:{COLORS['primary']};">Home Credit Default Risk</b> dataset.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ── KPI Preview ───────────────────────────────────────────────────────────────
try:
    from pipelines.data_loader import get_data as _gd
    _df, _real = _gd()
    total_exp = _df["AMT_CREDIT"].sum()
    default_rate = _df["TARGET"].mean()
    avg_pd = 1 - _df[["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"]].mean(axis=1).mean()
    n_apps = len(_df)

    cols = st.columns(4)
    cards = [
        ("Total Exposure", fmt_currency(total_exp), f"{n_apps:,} applications"),
        ("Portfolio Default Rate", fmt_pct(default_rate), "Actual target rate"),
        ("Avg Estimated PD", fmt_pct(avg_pd), "Model-implied probability"),
        ("High-Risk Accounts", f"{int((_df['risk_tier'] == 'Critical').sum()):,}", "Critical tier applicants"),
    ]
    for col, (label, value, delta) in zip(cols, cards):
        with col:
            st.markdown(kpi_card(label, value, delta), unsafe_allow_html=True)
except Exception:
    st.info("Loading data… navigate to any page to initialize.")

st.markdown("<br>", unsafe_allow_html=True)

# ── Module Cards ──────────────────────────────────────────────────────────────
st.markdown(
    f"""
    <div style="background:{COLORS['bg_card']};border:1px solid rgba(59,130,246,0.15);
                border-radius:12px;padding:28px 32px;">
        <h3 style="margin-top:0;color:{COLORS['text_primary']};">Platform Modules</h3>
        <div style="display:grid;grid-template-columns:repeat(3,1fr);gap:20px;margin-top:16px;">
            <div style="border-left:3px solid {COLORS['primary']};padding-left:14px;">
                <div style="color:{COLORS['primary']};font-weight:700;font-size:0.85rem;
                            text-transform:uppercase;letter-spacing:0.05em;margin-bottom:6px;">
                    📊 Portfolio Overview
                </div>
                <div style="color:{COLORS['text_secondary']};font-size:0.85rem;line-height:1.55;">
                    Risk tier distribution, total exposure by segment, income type
                    breakdown, and treemap of loan volume — leadership-ready.
                </div>
            </div>
            <div style="border-left:3px solid {COLORS['secondary']};padding-left:14px;">
                <div style="color:{COLORS['secondary']};font-weight:700;font-size:0.85rem;
                            text-transform:uppercase;letter-spacing:0.05em;margin-bottom:6px;">
                    🎯 Default Scorecard
                </div>
                <div style="color:{COLORS['text_secondary']};font-size:0.85rem;line-height:1.55;">
                    LightGBM model AUC, SHAP feature importances, ROC curve,
                    score distribution, and traditional WoE scorecard points.
                </div>
            </div>
            <div style="border-left:3px solid {COLORS['accent']};padding-left:14px;">
                <div style="color:{COLORS['accent']};font-weight:700;font-size:0.85rem;
                            text-transform:uppercase;letter-spacing:0.05em;margin-bottom:6px;">
                    👥 Customer Segmentation
                </div>
                <div style="color:{COLORS['text_secondary']};font-size:0.85rem;line-height:1.55;">
                    K-means risk-based segments, radar profile comparisons,
                    migration matrix, and actionable segment recommendations.
                </div>
            </div>
            <div style="border-left:3px solid {COLORS['risk_medium']};padding-left:14px;">
                <div style="color:{COLORS['risk_medium']};font-weight:700;font-size:0.85rem;
                            text-transform:uppercase;letter-spacing:0.05em;margin-bottom:6px;">
                    📈 Performance Analytics
                </div>
                <div style="color:{COLORS['text_secondary']};font-size:0.85rem;line-height:1.55;">
                    Vintage curves by cohort, roll rate transition matrix, recovery
                    analysis, profitability by risk tier, and YoY KPI trends.
                </div>
            </div>
            <div style="border-left:3px solid {COLORS['risk_critical']};padding-left:14px;">
                <div style="color:{COLORS['risk_critical']};font-weight:700;font-size:0.85rem;
                            text-transform:uppercase;letter-spacing:0.05em;margin-bottom:6px;">
                    ⚡ Stress Testing
                </div>
                <div style="color:{COLORS['text_secondary']};font-size:0.85rem;line-height:1.55;">
                    Base / mild / severe / rate-shock scenarios, Monte Carlo VaR,
                    sensitivity tables, and capital reserve requirements.
                </div>
            </div>
            <div style="border-left:3px solid rgba(255,255,255,0.15);padding-left:14px;">
                <div style="color:{COLORS['text_primary']};font-weight:700;font-size:0.85rem;
                            text-transform:uppercase;letter-spacing:0.05em;margin-bottom:6px;">
                    🔧 Data Setup
                </div>
                <div style="color:{COLORS['text_secondary']};font-size:0.85rem;line-height:1.55;">
                    Place Home Credit CSVs in <code>data/</code> for real data,
                    or run immediately with realistic synthetic data. See <code>data/README.md</code>.
                </div>
            </div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    f"<p style='color:{COLORS['text_muted']};font-size:0.78rem;text-align:center;margin-top:20px;'>"
    "Use the sidebar to navigate between pages · LGD=45% assumed · EAD=loan amount"
    "</p>",
    unsafe_allow_html=True,
)
