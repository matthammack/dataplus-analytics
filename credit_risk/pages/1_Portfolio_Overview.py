"""
Portfolio Overview — aggregated exposure, risk tier distribution, and segment breakdowns.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).parent.parent))

from shared.theme import apply_theme, kpi_card, insight_box, data_source_badge, section_header
from shared.config import COLORS, TIER_COLORS, fmt_currency, fmt_pct, PLOTLY_LAYOUT


st.set_page_config(
    page_title="Portfolio Overview | Credit Risk Analytics",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

apply_theme()


@st.cache_data(show_spinner="Loading credit data...")
def load_portfolio():
    from pipelines.data_loader import load_data
    from models.default_probability import get_or_train

    df, is_real = load_data()
    model, auc, importances, encoders, pd_series = get_or_train(df)
    df["pd_score"] = pd_series
    return df, is_real


def compute_prior_quarter_slice(df: pd.DataFrame) -> pd.DataFrame:
    """Simulate prior-quarter data by perturbing current values slightly."""
    rng = np.random.default_rng(7)
    pq = df.copy()
    pq["pd_score"] = (pq["pd_score"] * rng.uniform(0.88, 1.08, len(pq))).clip(0, 1)
    pq["AMT_CREDIT"] = pq["AMT_CREDIT"] * rng.uniform(0.92, 1.02, len(pq))
    return pq


def build_kpis(df: pd.DataFrame, df_pq: pd.DataFrame) -> dict:
    total_exposure = df["AMT_CREDIT"].sum()
    pq_exposure = df_pq["AMT_CREDIT"].sum()

    default_rate = df["TARGET"].mean() if "TARGET" in df.columns else df["pd_score"].mean()
    pq_default_rate = df_pq["TARGET"].mean() if "TARGET" in df_pq.columns else df_pq["pd_score"].mean()

    # Expected Loss
    from models.stress_test import compute_expected_loss
    df_el = compute_expected_loss(df, ead_col="AMT_CREDIT", pd_col="pd_score")
    pq_el = compute_expected_loss(df_pq, ead_col="AMT_CREDIT", pd_col="pd_score")
    expected_loss = df_el.sum()
    pq_expected_loss = pq_el.sum()

    # Weighted avg PD (weighted by exposure)
    wavg_pd = (df["pd_score"] * df["AMT_CREDIT"]).sum() / max(df["AMT_CREDIT"].sum(), 1)
    pq_wavg_pd = (df_pq["pd_score"] * df_pq["AMT_CREDIT"]).sum() / max(df_pq["AMT_CREDIT"].sum(), 1)

    return {
        "total_exposure": total_exposure,
        "pq_exposure": pq_exposure,
        "default_rate": default_rate,
        "pq_default_rate": pq_default_rate,
        "expected_loss": expected_loss,
        "pq_expected_loss": pq_expected_loss,
        "wavg_pd": wavg_pd,
        "pq_wavg_pd": pq_wavg_pd,
    }


# ── Load Data ──────────────────────────────────────────────────────────────
df, is_real = load_portfolio()
df_pq = compute_prior_quarter_slice(df)
from models.stress_test import compute_expected_loss
df["el"] = compute_expected_loss(df, ead_col="AMT_CREDIT", pd_col="pd_score")
kpis = build_kpis(df, df_pq)

# ── Sidebar ────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### Filters")
    income_filter = st.multiselect(
        "Income Type",
        options=sorted(df["NAME_INCOME_TYPE"].unique()),
        default=sorted(df["NAME_INCOME_TYPE"].unique()),
    )
    contract_filter = st.multiselect(
        "Contract Type",
        options=sorted(df["NAME_CONTRACT_TYPE"].unique()),
        default=sorted(df["NAME_CONTRACT_TYPE"].unique()),
    )
    tier_filter = st.multiselect(
        "Risk Tier",
        options=["Low", "Medium", "High", "Critical"],
        default=["Low", "Medium", "High", "Critical"],
    )

filt = (
    df["NAME_INCOME_TYPE"].isin(income_filter)
    & df["NAME_CONTRACT_TYPE"].isin(contract_filter)
    & df["risk_tier"].isin(tier_filter)
)
df_view = df[filt].copy()

# ── Page Header ────────────────────────────────────────────────────────────
col_title, col_badge = st.columns([6, 1])
with col_title:
    st.title("📊 Portfolio Overview")
    st.caption("Aggregate credit risk exposure, tier distribution, and segment analysis")
with col_badge:
    st.write("")
    st.write("")
    data_source_badge(is_real)

# ── KPI Row ────────────────────────────────────────────────────────────────
k1, k2, k3, k4 = st.columns(4)

exposure_delta = (df_view["AMT_CREDIT"].sum() - kpis["pq_exposure"]) / max(kpis["pq_exposure"], 1)
dr = df_view["TARGET"].mean() if "TARGET" in df_view.columns else df_view["pd_score"].mean()
dr_delta = dr - kpis["pq_default_rate"]
el_val = compute_expected_loss(df_view, ead_col="AMT_CREDIT", pd_col="pd_score").sum()
el_delta = el_val - kpis["pq_expected_loss"]
wavg = (df_view["pd_score"] * df_view["AMT_CREDIT"]).sum() / max(df_view["AMT_CREDIT"].sum(), 1)
wavg_delta = wavg - kpis["pq_wavg_pd"]

with k1:
    kpi_card(
        "Total Portfolio Exposure",
        fmt_currency(df_view["AMT_CREDIT"].sum()),
        delta=f"{abs(exposure_delta):.1%} QoQ",
        delta_positive=exposure_delta >= 0,
        help_text="Sum of all loan exposure amounts in filtered portfolio",
    )
with k2:
    kpi_card(
        "Portfolio Default Rate",
        fmt_pct(dr),
        delta=f"{abs(dr_delta * 100):.2f}pp QoQ",
        delta_positive=dr_delta <= 0,
        help_text="Actual default rate (TARGET=1) or model-predicted average PD",
    )
with k3:
    kpi_card(
        "Expected Loss",
        fmt_currency(el_val),
        delta=f"{abs(el_delta / max(kpis['pq_expected_loss'], 1)):.1%} QoQ",
        delta_positive=el_delta <= 0,
        help_text="EL = PD × LGD × EAD, summed across all accounts",
    )
with k4:
    kpi_card(
        "Weighted Avg PD",
        fmt_pct(wavg),
        delta=f"{abs(wavg_delta * 100):.2f}pp QoQ",
        delta_positive=wavg_delta <= 0,
        help_text="Portfolio PD weighted by loan exposure amount",
    )

st.markdown("<br>", unsafe_allow_html=True)

# ── Charts Row 1: Risk Tier Donut + Exposure by Income Type ───────────────
col_donut, col_bar = st.columns([4, 6])

with col_donut:
    section_header("Risk Tier Distribution")

    tier_order = ["Low", "Medium", "High", "Critical"]
    tier_exp = (
        df_view.groupby("risk_tier")["AMT_CREDIT"]
        .sum()
        .reindex(tier_order)
        .fillna(0)
        .reset_index()
    )
    tier_exp.columns = ["risk_tier", "exposure"]
    tier_exp["exposure_fmt"] = tier_exp["exposure"].apply(fmt_currency)
    tier_exp["pct"] = tier_exp["exposure"] / max(tier_exp["exposure"].sum(), 1) * 100

    fig_donut = go.Figure(
        go.Pie(
            labels=tier_exp["risk_tier"],
            values=tier_exp["exposure"],
            hole=0.62,
            marker_colors=[TIER_COLORS.get(t, "#888") for t in tier_exp["risk_tier"]],
            textinfo="label+percent",
            hovertemplate="<b>%{label}</b><br>Exposure: %{customdata}<br>Share: %{percent}<extra></extra>",
            customdata=tier_exp["exposure_fmt"],
            textfont_size=12,
            sort=False,
        )
    )

    total_exp = df_view["AMT_CREDIT"].sum()
    fig_donut.add_annotation(
        text=f"<b>{fmt_currency(total_exp)}</b><br><span style='font-size:11px'>Total</span>",
        x=0.5, y=0.5, font_size=16, showarrow=False, font_color="#f8fafc",
    )

    fig_donut.update_layout(
        **PLOTLY_LAYOUT,
        height=360,
        showlegend=True,
        legend=dict(
            orientation="v",
            x=1.0,
            y=0.5,
            font_size=11,
            font_color="#e2e8f0",
        ),
        margin=dict(l=0, r=80, t=30, b=0),
    )
    st.plotly_chart(fig_donut, use_container_width=True)

with col_bar:
    section_header("Exposure by Income Type & Risk Tier")

    inc_tier = (
        df_view.groupby(["NAME_INCOME_TYPE", "risk_tier"])["AMT_CREDIT"]
        .sum()
        .reset_index()
    )

    fig_bar = go.Figure()
    for tier in tier_order:
        subset = inc_tier[inc_tier["risk_tier"] == tier]
        if subset.empty:
            continue
        fig_bar.add_trace(
            go.Bar(
                name=tier,
                x=subset["NAME_INCOME_TYPE"],
                y=subset["AMT_CREDIT"] / 1e6,
                marker_color=TIER_COLORS.get(tier, "#888"),
                hovertemplate=f"<b>{tier}</b><br>%{{x}}<br>Exposure: $%{{y:.1f}}M<extra></extra>",
            )
        )

    fig_bar.update_layout(
        **PLOTLY_LAYOUT,
        barmode="group",
        height=360,
        xaxis_title="Income Type",
        yaxis_title="Exposure ($M)",
        legend_title="Risk Tier",
        legend=dict(font_size=11),
    )
    st.plotly_chart(fig_bar, use_container_width=True)

# ── Treemap: Loan Volume by Education × Contract Type ─────────────────────
st.markdown("<br>", unsafe_allow_html=True)
section_header("Loan Volume by Education Level & Contract Type")

edu_contract = (
    df_view.groupby(["NAME_EDUCATION_TYPE", "NAME_CONTRACT_TYPE"])["AMT_CREDIT"]
    .agg(["sum", "count"])
    .reset_index()
)
edu_contract.columns = ["education", "contract", "total_exposure", "count"]
edu_contract["hover"] = edu_contract.apply(
    lambda r: f"{r['education']}<br>{r['contract']}<br>Count: {r['count']:,}<br>Exposure: {fmt_currency(r['total_exposure'])}",
    axis=1,
)

fig_tree = px.treemap(
    edu_contract,
    path=["education", "contract"],
    values="total_exposure",
    color="total_exposure",
    color_continuous_scale=["#1e293b", "#3b82f6", "#8b5cf6"],
    hover_data={"total_exposure": ":.0f"},
    custom_data=["hover"],
)

fig_tree.update_traces(
    hovertemplate="%{customdata[0]}<extra></extra>",
    textfont_size=13,
)

fig_tree.update_layout(
    **PLOTLY_LAYOUT,
    height=350,
    coloraxis_showscale=False,
    margin=dict(l=10, r=10, t=30, b=10),
)
st.plotly_chart(fig_tree, use_container_width=True)

# ── Insight Boxes ──────────────────────────────────────────────────────────
st.markdown("<br>", unsafe_allow_html=True)
section_header("Key Portfolio Insights")

critical_pct = (df_view["risk_tier"] == "Critical").mean()
high_plus_pct = df_view["risk_tier"].isin(["High", "Critical"]).mean()
top_income = (
    df_view.groupby("NAME_INCOME_TYPE")["AMT_CREDIT"].sum()
    .idxmax()
)
highest_default_income = (
    df_view.groupby("NAME_INCOME_TYPE")["pd_score"].mean()
    .idxmax()
)
highest_default_pd = df_view.groupby("NAME_INCOME_TYPE")["pd_score"].mean().max()

insight1_level = "danger" if critical_pct > 0.20 else "warning" if critical_pct > 0.10 else "success"
insight_box(
    f"<b>Risk Concentration:</b> {critical_pct:.1%} of the portfolio is classified as <b>Critical</b> risk. "
    f"Combined High + Critical exposure accounts for {high_plus_pct:.1%} of total accounts — "
    f"{'exceeding' if high_plus_pct > 0.40 else 'within'} the 40% concentration threshold.",
    level=insight1_level,
)

insight_box(
    f"<b>Largest Segment:</b> <b>{top_income}</b> borrowers represent the largest exposure by income type. "
    f"Segment diversification across income types reduces concentration risk.",
    level="info",
)

insight_box(
    f"<b>Highest Default Risk Segment:</b> <b>{highest_default_income}</b> borrowers carry the highest average PD "
    f"at {highest_default_pd:.2%}. Consider tightening approval criteria or adjusting pricing for this segment.",
    level="warning" if highest_default_pd > 0.15 else "info",
)

# ── Bottom Summary Table ───────────────────────────────────────────────────
st.markdown("<br>", unsafe_allow_html=True)
section_header("Segment Summary Table")

summary = (
    df_view.groupby("risk_tier")
    .agg(
        Accounts=("SK_ID_CURR", "count"),
        Total_Exposure=("AMT_CREDIT", "sum"),
        Avg_PD=("pd_score", "mean"),
        Avg_Loan=("AMT_CREDIT", "mean"),
        Default_Rate=("TARGET", "mean") if "TARGET" in df_view.columns else ("pd_score", "mean"),
        Expected_Loss=("el", "sum"),
    )
    .reindex(tier_order)
    .fillna(0)
    .reset_index()
)

summary["Total_Exposure"] = summary["Total_Exposure"].apply(fmt_currency)
summary["Expected_Loss"] = summary["Expected_Loss"].apply(fmt_currency)
summary["Avg_PD"] = summary["Avg_PD"].apply(lambda x: f"{x:.2%}")
summary["Avg_Loan"] = summary["Avg_Loan"].apply(fmt_currency)
summary["Default_Rate"] = summary["Default_Rate"].apply(lambda x: f"{x:.2%}")
summary.columns = ["Risk Tier", "Accounts", "Total Exposure", "Avg PD",
                   "Avg Loan Size", "Default Rate", "Expected Loss"]

st.dataframe(
    summary,
    use_container_width=True,
    hide_index=True,
)
