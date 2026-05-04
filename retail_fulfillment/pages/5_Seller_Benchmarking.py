"""
Seller Benchmarking — Last Mile Fulfillment Analytics
======================================================
Quadrant analysis, scorecards, and pattern insights for seller performance.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from shared.theme import apply_theme, insight_box, data_source_badge
from shared.config import COLORS, PLOTLY_BASE

st.set_page_config(
    page_title="Seller Benchmarking | Fulfillment Analytics",
    page_icon="🏪",
    layout="wide",
)
apply_theme()

from pipelines.data_loader import get_data

df, is_real_data = get_data()

# ── Per-seller metrics ────────────────────────────────────────────────────────
seller_stats = (
    df.groupby("seller_id")
    .agg(
        total_orders=("order_id", "count"),
        on_time_rate=("is_late", lambda x: (~x).mean()),
        avg_delay_days=("delay_days", "mean"),
        avg_csat=("review_score", "mean"),
        sla_breach_rate=("sla_breach", "mean"),
        seller_state=("seller_state", "first"),
    )
    .reset_index()
)

# Only include sellers with at least 10 orders for statistical reliability
seller_stats = seller_stats[seller_stats["total_orders"] >= 10].copy()
seller_stats["on_time_rate_pct"] = (seller_stats["on_time_rate"] * 100).round(1)
seller_stats["sla_breach_pct"] = (seller_stats["sla_breach_rate"] * 100).round(1)
seller_stats["avg_csat"] = seller_stats["avg_csat"].round(2)
seller_stats["avg_delay_days"] = seller_stats["avg_delay_days"].round(2)

# Quadrant thresholds (network medians)
median_on_time = seller_stats["on_time_rate_pct"].median()
median_csat = seller_stats["avg_csat"].median()

# ── Page header ───────────────────────────────────────────────────────────────
col_title, col_badge = st.columns([5, 1])
with col_title:
    st.markdown("## Seller Benchmarking")
    st.markdown(
        f"<p style='color:#8B93A8;font-size:0.95rem;margin-top:-10px;'>"
        f"Analysing <b style='color:#F4F4F4;'>{len(seller_stats):,}</b> sellers with ≥ 10 orders"
        f"</p>",
        unsafe_allow_html=True,
    )
with col_badge:
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown(data_source_badge(is_real_data), unsafe_allow_html=True)

st.markdown("---")

# ── Network summary KPIs ──────────────────────────────────────────────────────
s1, s2, s3, s4 = st.columns(4)
s1.metric("Active Sellers", f"{len(seller_stats):,}")
s2.metric("Network On-Time %", f"{seller_stats['on_time_rate_pct'].mean():.1f}%")
s3.metric("Avg Seller CSAT", f"{seller_stats['avg_csat'].mean():.2f}")
star_count = len(seller_stats[
    (seller_stats["on_time_rate_pct"] > median_on_time) &
    (seller_stats["avg_csat"] > median_csat)
])
s4.metric("Star Sellers", f"{star_count}")

st.markdown("<br>", unsafe_allow_html=True)

# ── Quadrant scatter ──────────────────────────────────────────────────────────
st.markdown("#### Seller Performance Quadrant")

# Assign quadrant labels
def _quadrant(row: pd.Series) -> str:
    above_ot = row["on_time_rate_pct"] >= median_on_time
    above_cs = row["avg_csat"] >= median_csat
    if above_ot and above_cs:
        return "Star Sellers"
    if above_ot and not above_cs:
        return "Satisfaction Issues"
    if not above_ot and above_cs:
        return "Speed Issues"
    return "Needs Improvement"

seller_stats["quadrant"] = seller_stats.apply(_quadrant, axis=1)

QUAD_COLORS = {
    "Star Sellers": COLORS["accent_green"],
    "Satisfaction Issues": COLORS["accent_amber"],
    "Speed Issues": COLORS["accent_blue"],
    "Needs Improvement": COLORS["accent_red"],
}

# Normalise bubble size
max_orders = seller_stats["total_orders"].max()
bubble_sizes = (seller_stats["total_orders"] / max_orders * 40 + 6).clip(upper=50)

fig_quad = go.Figure()

for quad, color in QUAD_COLORS.items():
    mask = seller_stats["quadrant"] == quad
    sub = seller_stats[mask]
    if len(sub) == 0:
        continue
    fig_quad.add_trace(
        go.Scatter(
            x=sub["on_time_rate_pct"],
            y=sub["avg_csat"],
            mode="markers",
            name=quad,
            marker=dict(
                size=bubble_sizes[mask],
                color=color,
                opacity=0.7,
                line=dict(color="rgba(255,255,255,0.3)", width=0.5),
            ),
            hovertemplate=(
                "<b>%{customdata[0]}</b><br>"
                "State: %{customdata[1]}<br>"
                "On-Time: %{x:.1f}%<br>"
                "Avg CSAT: %{y:.2f}<br>"
                "Orders: %{customdata[2]:,}<br>"
                "SLA Breach: %{customdata[3]:.1f}%"
                "<extra></extra>"
            ),
            customdata=sub[["seller_id", "seller_state", "total_orders", "sla_breach_pct"]].values,
        )
    )

# Quadrant divider lines
fig_quad.add_vline(
    x=median_on_time,
    line_dash="dot",
    line_color="#555",
    annotation_text=f" Median OT: {median_on_time:.0f}%",
    annotation_font_color="#8B93A8",
)
fig_quad.add_hline(
    y=median_csat,
    line_dash="dot",
    line_color="#555",
    annotation_text=f" Median CSAT: {median_csat:.2f}",
    annotation_font_color="#8B93A8",
)

# Quadrant labels
label_positions = {
    "Star Sellers": (median_on_time + (seller_stats["on_time_rate_pct"].max() - median_on_time) * 0.7,
                     median_csat + (seller_stats["avg_csat"].max() - median_csat) * 0.85),
    "Satisfaction Issues": (median_on_time + (seller_stats["on_time_rate_pct"].max() - median_on_time) * 0.7,
                            seller_stats["avg_csat"].min() + (median_csat - seller_stats["avg_csat"].min()) * 0.15),
    "Speed Issues": (seller_stats["on_time_rate_pct"].min() + (median_on_time - seller_stats["on_time_rate_pct"].min()) * 0.1,
                     median_csat + (seller_stats["avg_csat"].max() - median_csat) * 0.85),
    "Needs Improvement": (seller_stats["on_time_rate_pct"].min() + (median_on_time - seller_stats["on_time_rate_pct"].min()) * 0.1,
                          seller_stats["avg_csat"].min() + (median_csat - seller_stats["avg_csat"].min()) * 0.15),
}

for label, (lx, ly) in label_positions.items():
    fig_quad.add_annotation(
        x=lx, y=ly,
        text=f"<b>{label}</b>",
        showarrow=False,
        font=dict(size=11, color=QUAD_COLORS[label]),
        bgcolor="rgba(15,17,23,0.6)",
        borderpad=4,
    )

fig_quad.update_layout(
    **PLOTLY_BASE,
    xaxis=dict(title="On-Time Delivery Rate (%)", showgrid=False),
    yaxis=dict(title="Avg CSAT Score", gridcolor="#2A2F3E"),
    height=500,
    legend=dict(**PLOTLY_BASE["legend"], title="Quadrant"),
)
st.plotly_chart(fig_quad, use_container_width=True)

# ── Top 10 / Bottom 5 tables ──────────────────────────────────────────────────
col_top, col_bot = st.columns([3, 2])

with col_top:
    st.markdown("#### Top 10 Seller Scorecard")
    top_10 = (
        seller_stats.nlargest(10, "on_time_rate_pct")[
            ["seller_id", "seller_state", "total_orders", "on_time_rate_pct",
             "avg_delay_days", "avg_csat", "sla_breach_pct"]
        ]
        .rename(
            columns={
                "seller_id": "Seller ID",
                "seller_state": "State",
                "total_orders": "Orders",
                "on_time_rate_pct": "On-Time %",
                "avg_delay_days": "Avg Delay (d)",
                "avg_csat": "Avg CSAT",
                "sla_breach_pct": "SLA Breach %",
            }
        )
        .reset_index(drop=True)
    )

    def _hl_good(val):
        return f"color:{COLORS['accent_green']}; font-weight:600"

    def _hl_csat_good(val):
        if val >= 4.0:
            return f"color:{COLORS['accent_green']}; font-weight:600"
        if val >= 3.5:
            return f"color:{COLORS['accent_amber']}"
        return f"color:{COLORS['accent_red']}"

    st.dataframe(
        top_10.style
        .applymap(_hl_good, subset=["On-Time %"])
        .applymap(_hl_csat_good, subset=["Avg CSAT"]),
        use_container_width=True,
        height=380,
    )

with col_bot:
    st.markdown("#### Bottom 5 Worst Performers")
    bottom_5 = (
        seller_stats.nsmallest(5, "on_time_rate_pct")[
            ["seller_id", "seller_state", "total_orders", "on_time_rate_pct",
             "avg_delay_days", "avg_csat", "sla_breach_pct"]
        ]
        .rename(
            columns={
                "seller_id": "Seller ID",
                "seller_state": "State",
                "total_orders": "Orders",
                "on_time_rate_pct": "On-Time %",
                "avg_delay_days": "Avg Delay (d)",
                "avg_csat": "Avg CSAT",
                "sla_breach_pct": "SLA Breach %",
            }
        )
        .reset_index(drop=True)
    )

    def _hl_bad(val):
        return f"color:{COLORS['accent_red']}; font-weight:600"

    def _hl_csat_bad(val):
        if val < 2.5:
            return f"color:{COLORS['accent_red']}; font-weight:700"
        if val < 3.5:
            return f"color:{COLORS['accent_amber']}"
        return ""

    st.dataframe(
        bottom_5.style
        .applymap(_hl_bad, subset=["On-Time %"])
        .applymap(_hl_csat_bad, subset=["Avg CSAT"]),
        use_container_width=True,
        height=220,
    )

# ── Insight boxes ─────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown("#### Seller Network Insights")

ic1, ic2, ic3 = st.columns(3)

# Insight 1: concentration
top_20_pct_sellers = seller_stats.nlargest(
    max(1, int(len(seller_stats) * 0.2)), "total_orders"
)
top_20_order_share = top_20_pct_sellers["total_orders"].sum() / seller_stats["total_orders"].sum() * 100

with ic1:
    st.markdown(
        insight_box(
            "Volume Concentration",
            f"The top <b>20%</b> of sellers ({len(top_20_pct_sellers)} sellers) handle "
            f"<b>{top_20_order_share:.0f}%</b> of all orders. "
            "Their performance disproportionately drives network-level KPIs.",
            "info",
        ),
        unsafe_allow_html=True,
    )

# Insight 2: needs improvement size
needs_improvement = (seller_stats["quadrant"] == "Needs Improvement").sum()
ni_pct = needs_improvement / len(seller_stats) * 100
with ic2:
    st.markdown(
        insight_box(
            "Improvement Opportunity",
            f"<b>{needs_improvement}</b> sellers (<b>{ni_pct:.0f}%</b>) fall in the "
            f"'Needs Improvement' quadrant — below-median on both speed and satisfaction. "
            "Targeted coaching or network reassignment could unlock significant gains.",
            "warning" if ni_pct > 25 else "info",
        ),
        unsafe_allow_html=True,
    )

# Insight 3: SLA breach outliers
sla_outliers = seller_stats[seller_stats["sla_breach_pct"] > seller_stats["sla_breach_pct"].quantile(0.90)]
avg_sla_breach = seller_stats["sla_breach_pct"].mean()
with ic3:
    st.markdown(
        insight_box(
            "SLA Breach Outliers",
            f"<b>{len(sla_outliers)}</b> sellers exceed the 90th-percentile SLA breach rate "
            f"(>{sla_outliers['sla_breach_pct'].min():.1f}%). "
            f"Network average is <b>{avg_sla_breach:.1f}%</b>. "
            "These are the highest-leverage sellers for SLA improvement programs.",
            "critical" if len(sla_outliers) > 10 else "warning",
        ),
        unsafe_allow_html=True,
    )
