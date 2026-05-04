"""
Executive Summary — Last Mile Fulfillment Analytics
====================================================
KPIs, monthly trends, CSAT distribution, and top insights.
"""

import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# ── Path setup ────────────────────────────────────────────────────────────────
ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from shared.theme import apply_theme, kpi_card, insight_box, data_source_badge
from shared.config import COLORS, PLOTLY_BASE, TARGET_ON_TIME_RATE, TARGET_CSAT

st.set_page_config(
    page_title="Executive Summary | Fulfillment Analytics",
    page_icon="📊",
    layout="wide",
)
apply_theme()

# ── Data ──────────────────────────────────────────────────────────────────────
from pipelines.data_loader import get_data

df, is_real_data = get_data()


# ── Helper: compute KPIs for a date slice ─────────────────────────────────────
def _kpis(data: pd.DataFrame) -> dict:
    if len(data) == 0:
        return {"on_time_pct": 0.0, "avg_delivery": 0.0, "avg_csat": 0.0, "sla_breach_rate": 0.0}
    return {
        "on_time_pct": (~data["is_late"]).mean() * 100,
        "avg_delivery": data["delivery_days"].mean(),
        "avg_csat": data["review_score"].mean(),
        "sla_breach_rate": data["sla_breach"].mean() * 100,
    }


# ── KPI deltas: current month vs prior month ──────────────────────────────────
df["_month_dt"] = pd.to_datetime(df["purchase_month"] + "-01", errors="coerce")
df_sorted = df.sort_values("_month_dt")
all_months = df_sorted["_month_dt"].dropna().unique()
all_months.sort()

if len(all_months) >= 2:
    cur_month = all_months[-1]
    prev_month = all_months[-2]
    cur_kpis = _kpis(df[df["_month_dt"] == cur_month])
    prev_kpis = _kpis(df[df["_month_dt"] == prev_month])
else:
    cur_kpis = _kpis(df)
    prev_kpis = cur_kpis

# ── Page header ───────────────────────────────────────────────────────────────
col_title, col_badge = st.columns([5, 1])
with col_title:
    st.markdown("## Executive Summary")
    st.markdown(
        "<p style='color:#8B93A8;font-size:0.95rem;margin-top:-10px;'>"
        "Last-mile delivery performance overview · All-time data"
        "</p>",
        unsafe_allow_html=True,
    )
with col_badge:
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown(data_source_badge(is_real_data), unsafe_allow_html=True)

st.markdown("---")

# ── KPI Row ───────────────────────────────────────────────────────────────────
def _delta_dir(current: float, prior: float, higher_is_better: bool = True) -> str:
    diff = current - prior
    if abs(diff) < 0.01:
        return "neutral"
    return ("pos" if diff > 0 else "neg") if higher_is_better else ("pos" if diff < 0 else "neg")


k1, k2, k3, k4 = st.columns(4)

# On-Time Delivery %
ot_delta = cur_kpis["on_time_pct"] - prev_kpis["on_time_pct"]
ot_dir = _delta_dir(cur_kpis["on_time_pct"], prev_kpis["on_time_pct"])
with k1:
    st.markdown(
        kpi_card(
            "On-Time Delivery",
            f"{cur_kpis['on_time_pct']:.1f}%",
            f"{ot_delta:+.1f}% vs prior month",
            ot_dir,
        ),
        unsafe_allow_html=True,
    )

# Avg Delivery Days
ad_delta = cur_kpis["avg_delivery"] - prev_kpis["avg_delivery"]
ad_dir = _delta_dir(cur_kpis["avg_delivery"], prev_kpis["avg_delivery"], higher_is_better=False)
with k2:
    st.markdown(
        kpi_card(
            "Avg Delivery Days",
            f"{cur_kpis['avg_delivery']:.1f}",
            f"{ad_delta:+.1f} days vs prior month",
            ad_dir,
        ),
        unsafe_allow_html=True,
    )

# Avg CSAT Score
cs_delta = cur_kpis["avg_csat"] - prev_kpis["avg_csat"]
cs_dir = _delta_dir(cur_kpis["avg_csat"], prev_kpis["avg_csat"])
with k3:
    st.markdown(
        kpi_card(
            "Avg CSAT Score",
            f"{cur_kpis['avg_csat']:.2f} / 5",
            f"{cs_delta:+.2f} vs prior month",
            cs_dir,
        ),
        unsafe_allow_html=True,
    )

# SLA Breach Rate
sb_delta = cur_kpis["sla_breach_rate"] - prev_kpis["sla_breach_rate"]
sb_dir = _delta_dir(cur_kpis["sla_breach_rate"], prev_kpis["sla_breach_rate"], higher_is_better=False)
with k4:
    st.markdown(
        kpi_card(
            "SLA Breach Rate",
            f"{cur_kpis['sla_breach_rate']:.1f}%",
            f"{sb_delta:+.1f}% vs prior month",
            sb_dir,
        ),
        unsafe_allow_html=True,
    )

st.markdown("<br>", unsafe_allow_html=True)

# ── Monthly on-time trend (last 18 months) ───────────────────────────────────
monthly = (
    df.groupby("_month_dt")
    .agg(
        on_time_pct=("is_late", lambda x: (~x).mean() * 100),
        order_count=("order_id", "count"),
    )
    .reset_index()
    .rename(columns={"_month_dt": "month"})
    .sort_values("month")
)
monthly_18 = monthly.tail(18)

fig_trend = go.Figure()

# Target line
fig_trend.add_hline(
    y=TARGET_ON_TIME_RATE * 100,
    line_dash="dot",
    line_color=COLORS["accent_amber"],
    annotation_text=f" Target {TARGET_ON_TIME_RATE*100:.0f}%",
    annotation_position="right",
    annotation_font_color=COLORS["accent_amber"],
)

# Area fill
fig_trend.add_trace(
    go.Scatter(
        x=monthly_18["month"],
        y=monthly_18["on_time_pct"],
        mode="lines+markers",
        name="On-Time %",
        line=dict(color=COLORS["accent_blue"], width=2.5),
        marker=dict(size=7, color=COLORS["accent_blue"]),
        fill="tozeroy",
        fillcolor="rgba(78,154,241,0.12)",
        hovertemplate="%{x|%b %Y}: <b>%{y:.1f}%</b><extra></extra>",
    )
)

fig_trend.update_layout(
    **PLOTLY_BASE,
    title=dict(text="Monthly On-Time Delivery % — Last 18 Months", font=dict(size=15)),
    xaxis=dict(title="", showgrid=False, tickformat="%b %Y"),
    yaxis=dict(title="On-Time %", gridcolor="#2A2F3E", range=[50, 100]),
    height=340,
    showlegend=False,
)

st.plotly_chart(fig_trend, use_container_width=True)

# ── CSAT Distribution ────────────────────────────────────────────────────────
col_csat, col_insights = st.columns([1, 1])

with col_csat:
    csat_counts = (
        df["review_score"]
        .value_counts()
        .sort_index()
        .reset_index()
        .rename(columns={"index": "score", "review_score": "count"})
    )
    # Handle different pandas versions
    if "score" not in csat_counts.columns:
        csat_counts.columns = ["score", "count"]

    star_colors = [
        COLORS["accent_red"],
        "#F07840",
        COLORS["accent_amber"],
        "#8BC34A",
        COLORS["accent_green"],
    ]

    fig_csat = go.Figure(
        go.Bar(
            x=csat_counts.iloc[:, 0].astype(str) + " ★",
            y=csat_counts.iloc[:, 1],
            marker_color=star_colors[: len(csat_counts)],
            hovertemplate="<b>%{x}</b><br>Orders: %{y:,}<extra></extra>",
        )
    )
    fig_csat.update_layout(
        **PLOTLY_BASE,
        title=dict(text="CSAT Score Distribution", font=dict(size=15)),
        xaxis=dict(title="Review Score", showgrid=False),
        yaxis=dict(title="Order Count", gridcolor="#2A2F3E"),
        height=340,
        showlegend=False,
    )
    st.plotly_chart(fig_csat, use_container_width=True)

# ── Insight Boxes ─────────────────────────────────────────────────────────────
with col_insights:
    st.markdown("#### Key Insights")

    # Insight 1: state with highest late rate
    state_late = df.groupby("customer_state")["is_late"].mean()
    overall_late = df["is_late"].mean()
    worst_state = state_late.idxmax()
    worst_rate = state_late.max()
    worst_state_diff = worst_rate - overall_late
    pct_higher = worst_state_diff / max(overall_late, 1e-6) * 100

    st.markdown(
        insight_box(
            "Regional Delivery Gap",
            f"<b>{worst_state}</b> has a late-delivery rate of "
            f"<b>{worst_rate*100:.1f}%</b> — "
            f"<b>{pct_higher:.0f}% higher</b> than the network average "
            f"({overall_late*100:.1f}%). Targeted carrier negotiations recommended.",
            "warning",
        ),
        unsafe_allow_html=True,
    )

    # Insight 2: CSAT vs late correlation
    late_csat = df[df["is_late"]]["review_score"].mean()
    ontime_csat = df[~df["is_late"]]["review_score"].mean()
    csat_diff = ontime_csat - late_csat
    st.markdown(
        insight_box(
            "On-Time = Higher CSAT",
            f"On-time deliveries average <b>{ontime_csat:.2f} stars</b> vs "
            f"<b>{late_csat:.2f} stars</b> for late orders — a "
            f"<b>{csat_diff:.2f}-point gap</b>. Reducing lateness is the "
            "fastest path to improving customer satisfaction.",
            "info",
        ),
        unsafe_allow_html=True,
    )

    # Insight 3: SLA breach impact
    sla_pct = df["sla_breach"].mean() * 100
    sla_csat = df[df["sla_breach"]]["review_score"].mean()
    st.markdown(
        insight_box(
            "SLA Breach Risk",
            f"<b>{sla_pct:.1f}%</b> of orders breach the 3-day SLA buffer. "
            f"Breached orders average only <b>{sla_csat:.2f} stars</b>. "
            "Addressing carrier performance in high-breach corridors could "
            "recover significant CSAT points.",
            "critical" if sla_pct > 15 else "warning",
        ),
        unsafe_allow_html=True,
    )

st.markdown("<br>", unsafe_allow_html=True)

# ── Footer stats ──────────────────────────────────────────────────────────────
st.markdown("---")
fc1, fc2, fc3, fc4 = st.columns(4)
fc1.metric("Total Orders", f"{len(df):,}")
fc2.metric("Unique Sellers", f"{df['seller_id'].nunique():,}")
fc3.metric("States Covered", f"{df['customer_state'].nunique()}")
date_range = f"{df['_month_dt'].min().strftime('%b %Y')} – {df['_month_dt'].max().strftime('%b %Y')}"
fc4.metric("Date Range", date_range)
