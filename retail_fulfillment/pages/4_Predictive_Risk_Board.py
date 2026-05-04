"""
Predictive Risk Board — Last Mile Fulfillment Analytics
========================================================
SLA risk scoring, high-risk order triage, and model performance metrics.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from shared.theme import apply_theme, kpi_card, insight_box, data_source_badge
from shared.config import COLORS, PLOTLY_BASE

st.set_page_config(
    page_title="Predictive Risk Board | Fulfillment Analytics",
    page_icon="⚠️",
    layout="wide",
)
apply_theme()

from pipelines.data_loader import get_data
import models.sla_scorer as sla_scorer
import models.csat_predictor as csat_pred

df_raw, is_real_data = get_data()

# ── Score all orders ──────────────────────────────────────────────────────────
with st.spinner("Scoring order risk…"):
    df = sla_scorer.score_orders(df_raw)

with st.spinner("Loading CSAT model…"):
    _csat_model, csat_metrics = csat_pred.get_or_train(df)

# ── Page header ───────────────────────────────────────────────────────────────
col_title, col_badge = st.columns([5, 1])
with col_title:
    st.markdown("## Predictive Risk Board")
    st.markdown(
        "<p style='color:#8B93A8;font-size:0.95rem;margin-top:-10px;'>"
        "SLA risk scoring · High-risk order triage · Model performance"
        "</p>",
        unsafe_allow_html=True,
    )
with col_badge:
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown(data_source_badge(is_real_data), unsafe_allow_html=True)

st.markdown("---")

# ── Risk tier counts ──────────────────────────────────────────────────────────
tier_counts = df["risk_tier"].value_counts()
n_critical = int(tier_counts.get("Critical", 0))
n_high = int(tier_counts.get("High", 0))
n_medium = int(tier_counts.get("Medium", 0))
n_low = int(tier_counts.get("Low", 0))
n_high_plus = n_critical + n_high

projected_late_pct = df[df["risk_score"] >= 50]["is_late"].mean() * 100 if n_high_plus > 0 else 0.0
high_risk_csat = df[df["risk_score"] >= 50]["review_score"].mean() if n_high_plus > 0 else df["review_score"].mean()
baseline_csat = df["review_score"].mean()
csat_impact = baseline_csat - high_risk_csat

# ── KPIs ──────────────────────────────────────────────────────────────────────
k1, k2, k3, k4 = st.columns(4)
with k1:
    st.markdown(
        kpi_card(
            "High-Risk Orders",
            f"{n_high_plus:,}",
            f"{n_high_plus / len(df) * 100:.1f}% of all orders",
            "neg" if n_high_plus / len(df) > 0.20 else "neutral",
        ),
        unsafe_allow_html=True,
    )
with k2:
    st.markdown(
        kpi_card(
            "Critical Orders",
            f"{n_critical:,}",
            f"{n_critical / len(df) * 100:.1f}% of all orders",
            "neg" if n_critical > 0 else "pos",
        ),
        unsafe_allow_html=True,
    )
with k3:
    st.markdown(
        kpi_card(
            "Projected Late %",
            f"{projected_late_pct:.1f}%",
            "Among High/Critical risk orders",
            "neg" if projected_late_pct > 50 else "neutral",
        ),
        unsafe_allow_html=True,
    )
with k4:
    st.markdown(
        kpi_card(
            "Est. CSAT Impact",
            f"-{csat_impact:.2f} pts",
            "High-risk vs overall avg CSAT",
            "neg" if csat_impact > 0.3 else "neutral",
        ),
        unsafe_allow_html=True,
    )

st.markdown("<br>", unsafe_allow_html=True)

# ── Row 1: Risk tier distribution + Risk scatter ─────────────────────────────
col_bar, col_scat = st.columns(2)

TIER_ORDER = ["Low", "Medium", "High", "Critical"]
TIER_COLORS = {
    "Low": COLORS["risk_low"],
    "Medium": COLORS["risk_medium"],
    "High": COLORS["risk_high"],
    "Critical": COLORS["risk_critical"],
}

with col_bar:
    tier_df = pd.DataFrame({
        "tier": TIER_ORDER,
        "count": [int(tier_counts.get(t, 0)) for t in TIER_ORDER],
    })

    fig_tier = go.Figure(
        go.Bar(
            x=tier_df["tier"],
            y=tier_df["count"],
            marker_color=[TIER_COLORS.get(t, COLORS["accent_blue"]) for t in tier_df["tier"]],
            text=tier_df["count"].apply(lambda v: f"{v:,}"),
            textposition="outside",
            hovertemplate="<b>%{x}</b><br>Orders: %{y:,}<extra></extra>",
        )
    )
    fig_tier.update_layout(
        **PLOTLY_BASE,
        title="Risk Tier Distribution",
        xaxis=dict(title="Risk Tier", showgrid=False, categoryorder="array", categoryarray=TIER_ORDER),
        yaxis=dict(title="Order Count", gridcolor="#2A2F3E"),
        height=360,
        showlegend=False,
    )
    st.plotly_chart(fig_tier, use_container_width=True)

with col_scat:
    sample_n = min(6000, len(df))
    df_samp = df.sample(n=sample_n, random_state=42)

    fig_risk_scat = px.scatter(
        df_samp,
        x="estimated_days",
        y="risk_score",
        color="risk_tier",
        color_discrete_map=TIER_COLORS,
        category_orders={"risk_tier": TIER_ORDER},
        opacity=0.6,
        labels={
            "estimated_days": "Estimated Delivery Days",
            "risk_score": "Risk Score (0-100)",
            "risk_tier": "Risk Tier",
        },
        hover_data={"order_id": True, "delay_days": ":.1f"},
    )
    fig_risk_scat.update_layout(
        **PLOTLY_BASE,
        title="Risk Score vs Estimated Delivery Days",
        height=360,
        legend=dict(**PLOTLY_BASE["legend"], title="Risk Tier"),
    )
    st.plotly_chart(fig_risk_scat, use_container_width=True)

# ── Top 20 high-risk orders table ─────────────────────────────────────────────
st.markdown("#### Top 20 High-Risk Orders")

top_20 = sla_scorer.get_top_risk_orders(df, n=20)[
    [
        "order_id", "seller_id", "seller_state", "customer_state",
        "risk_score", "risk_tier", "estimated_days", "delay_days",
        "freight_ratio", "review_score",
    ]
].rename(
    columns={
        "order_id": "Order ID",
        "seller_id": "Seller ID",
        "seller_state": "Seller State",
        "customer_state": "Cust. State",
        "risk_score": "Risk Score",
        "risk_tier": "Risk Tier",
        "estimated_days": "Est. Days",
        "delay_days": "Delay (d)",
        "freight_ratio": "Freight Ratio",
        "review_score": "CSAT",
    }
)
top_20["Risk Score"] = top_20["Risk Score"].round(1)
top_20["Delay (d)"] = top_20["Delay (d)"].round(1)
top_20["Freight Ratio"] = top_20["Freight Ratio"].round(3)


def _color_tier(val: str) -> str:
    mapping = {
        "Critical": f"background-color:#3A1010; color:{COLORS['risk_critical']}; font-weight:700",
        "High": f"background-color:#2A1010; color:{COLORS['risk_high']}; font-weight:600",
        "Medium": f"background-color:#2A1A08; color:{COLORS['risk_medium']}",
        "Low": f"background-color:#0A200F; color:{COLORS['risk_low']}",
    }
    return mapping.get(val, "")


def _color_risk_score(val: float) -> str:
    if val >= 75:
        return f"color:{COLORS['risk_critical']}; font-weight:700"
    if val >= 50:
        return f"color:{COLORS['risk_high']}; font-weight:600"
    if val >= 25:
        return f"color:{COLORS['risk_medium']}"
    return f"color:{COLORS['risk_low']}"


st.dataframe(
    top_20.style
    .applymap(_color_tier, subset=["Risk Tier"])
    .applymap(_color_risk_score, subset=["Risk Score"]),
    use_container_width=True,
    height=500,
)

# ── Model performance section ─────────────────────────────────────────────────
st.markdown("---")
st.markdown("#### CSAT Model Performance (predicting CSAT ≥ 4)")
mp1, mp2, mp3, mp4 = st.columns(4)
mp1.metric("AUC-ROC", f"{csat_metrics['auc']:.3f}")
mp2.metric("Precision", f"{csat_metrics['precision']:.3f}")
mp3.metric("Recall", f"{csat_metrics['recall']:.3f}")
f1 = (
    2 * csat_metrics["precision"] * csat_metrics["recall"]
    / (csat_metrics["precision"] + csat_metrics["recall"] + 1e-9)
)
mp4.metric("F1 Score", f"{f1:.3f}")

# Insight
st.markdown(
    insight_box(
        "Actionable Risk Triage",
        f"<b>{n_critical:,} Critical</b> and <b>{n_high:,} High</b>-risk orders represent "
        f"<b>{n_high_plus / len(df) * 100:.1f}%</b> of the order book. "
        f"Proactive carrier escalation on these orders could prevent an estimated "
        f"<b>{projected_late_pct:.0f}%</b> late-delivery rate in this cohort. "
        f"The CSAT model (AUC={csat_metrics['auc']:.3f}) confirms high-risk orders "
        f"are likely to generate low satisfaction scores.",
        "critical" if n_critical > len(df) * 0.05 else "warning",
    ),
    unsafe_allow_html=True,
)
