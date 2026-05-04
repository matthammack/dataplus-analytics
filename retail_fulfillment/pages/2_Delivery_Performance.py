"""
Delivery Performance — Last Mile Fulfillment Analytics
=======================================================
Histograms, scatter plots, heatmaps and state-level breakdowns.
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

from shared.theme import apply_theme, data_source_badge
from shared.config import COLORS, PLOTLY_BASE

st.set_page_config(
    page_title="Delivery Performance | Fulfillment Analytics",
    page_icon="🚚",
    layout="wide",
)
apply_theme()

from pipelines.data_loader import get_data

df_full, is_real_data = get_data()

# ── Sidebar filters ───────────────────────────────────────────────────────────
st.sidebar.markdown("## Filters")

df_full["_month_dt"] = pd.to_datetime(df_full["purchase_month"] + "-01", errors="coerce")
min_date = df_full["_month_dt"].min().to_pydatetime()
max_date = df_full["_month_dt"].max().to_pydatetime()

date_range = st.sidebar.date_input(
    "Purchase Date Range",
    value=(min_date, max_date),
    min_value=min_date,
    max_value=max_date,
)

all_states = sorted(df_full["customer_state"].unique())
selected_states = st.sidebar.multiselect(
    "Customer State", options=all_states, default=all_states
)

ontime_filter = st.sidebar.selectbox(
    "Order Status", options=["All", "On-Time Only", "Late Only"], index=0
)

st.sidebar.markdown("---")
st.sidebar.markdown(data_source_badge(is_real_data), unsafe_allow_html=True)

# ── Apply filters ─────────────────────────────────────────────────────────────
df = df_full.copy()

if isinstance(date_range, (list, tuple)) and len(date_range) == 2:
    start, end = pd.Timestamp(date_range[0]), pd.Timestamp(date_range[1])
    df = df[(df["_month_dt"] >= start) & (df["_month_dt"] <= end)]

if selected_states:
    df = df[df["customer_state"].isin(selected_states)]

if ontime_filter == "On-Time Only":
    df = df[~df["is_late"]]
elif ontime_filter == "Late Only":
    df = df[df["is_late"]]

if len(df) == 0:
    st.warning("No orders match the selected filters. Adjust the sidebar controls.")
    st.stop()

# ── Page header ───────────────────────────────────────────────────────────────
st.markdown("## Delivery Performance")
st.markdown(
    f"<p style='color:#8B93A8;font-size:0.95rem;margin-top:-10px;'>"
    f"Showing <b style='color:#F4F4F4;'>{len(df):,}</b> orders after filters</p>",
    unsafe_allow_html=True,
)
st.markdown("---")

# ── Row 1: Histogram + Scatter ────────────────────────────────────────────────
col_hist, col_scatter = st.columns(2)

# Histogram of delivery_days
with col_hist:
    median_days = df["delivery_days"].median()

    fig_hist = go.Figure()
    fig_hist.add_trace(
        go.Histogram(
            x=df["delivery_days"],
            nbinsx=40,
            marker_color=COLORS["accent_blue"],
            opacity=0.8,
            name="All Orders",
            hovertemplate="Days: %{x:.1f}<br>Count: %{y:,}<extra></extra>",
        )
    )
    fig_hist.add_vline(
        x=median_days,
        line_dash="dash",
        line_color=COLORS["accent_amber"],
        annotation_text=f" Median: {median_days:.1f}d",
        annotation_font_color=COLORS["accent_amber"],
    )
    fig_hist.update_layout(
        **PLOTLY_BASE,
        title="Distribution of Delivery Days",
        xaxis=dict(title="Days from Purchase to Delivery", showgrid=False),
        yaxis=dict(title="Order Count", gridcolor="#2A2F3E"),
        height=360,
        showlegend=False,
    )
    st.plotly_chart(fig_hist, use_container_width=True)

# Scatter: estimated vs actual delivery days
with col_scatter:
    sample_n = min(5000, len(df))
    df_sample = df.sample(n=sample_n, random_state=42)

    fig_scatter = px.scatter(
        df_sample,
        x="estimated_days",
        y="delivery_days",
        color="is_late",
        color_discrete_map={True: COLORS["late"], False: COLORS["on_time"]},
        labels={
            "estimated_days": "Estimated Days",
            "delivery_days": "Actual Days",
            "is_late": "Late",
        },
        opacity=0.5,
        hover_data={"order_id": True, "delay_days": ":.1f"},
    )

    # y = x reference line
    max_val = max(df_sample["estimated_days"].max(), df_sample["delivery_days"].max())
    fig_scatter.add_shape(
        type="line",
        x0=0, y0=0, x1=max_val, y1=max_val,
        line=dict(color="#8B93A8", dash="dot", width=1.5),
    )
    fig_scatter.update_layout(
        **PLOTLY_BASE,
        title="Estimated vs Actual Delivery Days",
        height=360,
        legend=dict(
            title="",
            **PLOTLY_BASE["legend"],
            orientation="h",
            y=-0.2,
        ),
    )
    st.plotly_chart(fig_scatter, use_container_width=True)

# ── Row 2: Heatmap + State bar chart ─────────────────────────────────────────
col_heat, col_state = st.columns(2)

# Heatmap: day-of-week × hour-of-day → avg delay
with col_heat:
    heat_data = (
        df.groupby(["purchase_dayofweek", "purchase_hour"])["delay_days"]
        .mean()
        .reset_index()
    )
    heat_pivot = heat_data.pivot(
        index="purchase_dayofweek", columns="purchase_hour", values="delay_days"
    ).reindex(index=range(7), columns=range(24))

    day_labels = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]

    fig_heat = go.Figure(
        go.Heatmap(
            z=heat_pivot.values,
            x=[f"{h:02d}:00" for h in range(24)],
            y=day_labels,
            colorscale=[
                [0.0, COLORS["on_time"]],
                [0.5, COLORS["accent_amber"]],
                [1.0, COLORS["accent_red"]],
            ],
            hovertemplate="Day: %{y}<br>Hour: %{x}<br>Avg Delay: <b>%{z:.2f} days</b><extra></extra>",
            colorbar=dict(title="Avg Delay<br>(days)", tickfont=dict(color="#F4F4F4")),
        )
    )
    fig_heat.update_layout(
        **PLOTLY_BASE,
        title="Avg Delay by Day-of-Week × Purchase Hour",
        xaxis=dict(title="Purchase Hour", showgrid=False),
        yaxis=dict(title="", showgrid=False),
        height=360,
    )
    st.plotly_chart(fig_heat, use_container_width=True)

# On-time % by customer state
with col_state:
    state_perf = (
        df.groupby("customer_state")
        .agg(
            on_time_pct=("is_late", lambda x: (~x).mean() * 100),
            order_count=("order_id", "count"),
        )
        .reset_index()
        .sort_values("on_time_pct", ascending=True)
    )

    bar_colors = [
        COLORS["on_time"] if v >= 75 else COLORS["accent_amber"] if v >= 60 else COLORS["late"]
        for v in state_perf["on_time_pct"]
    ]

    fig_state = go.Figure(
        go.Bar(
            x=state_perf["on_time_pct"],
            y=state_perf["customer_state"],
            orientation="h",
            marker_color=bar_colors,
            text=state_perf["on_time_pct"].round(1).astype(str) + "%",
            textposition="outside",
            hovertemplate="<b>%{y}</b><br>On-Time: %{x:.1f}%<extra></extra>",
        )
    )
    fig_state.update_layout(
        **PLOTLY_BASE,
        title="On-Time Delivery % by Customer State",
        xaxis=dict(title="On-Time %", range=[0, 110], showgrid=False),
        yaxis=dict(title="", showgrid=False),
        height=360,
        showlegend=False,
    )
    st.plotly_chart(fig_state, use_container_width=True)

# ── Worst 10 delays table ─────────────────────────────────────────────────────
st.markdown("#### Worst 10 Delivery Delays")

worst_10 = (
    df.nlargest(10, "delay_days")[
        ["order_id", "seller_state", "customer_state", "delay_days",
         "delivery_days", "estimated_days", "review_score", "is_late"]
    ]
    .rename(
        columns={
            "order_id": "Order ID",
            "seller_state": "Seller State",
            "customer_state": "Customer State",
            "delay_days": "Delay (days)",
            "delivery_days": "Actual Days",
            "estimated_days": "Est. Days",
            "review_score": "CSAT",
            "is_late": "Late?",
        }
    )
    .reset_index(drop=True)
)

worst_10["Delay (days)"] = worst_10["Delay (days)"].round(1)
worst_10["Actual Days"] = worst_10["Actual Days"].round(1)
worst_10["Est. Days"] = worst_10["Est. Days"].round(1)

def _color_delay(val: float) -> str:
    if val > 15:
        return f"color: {COLORS['accent_red']}; font-weight:600"
    if val > 7:
        return f"color: {COLORS['accent_amber']}"
    return ""

def _color_csat(val: float) -> str:
    if val <= 2:
        return f"color: {COLORS['accent_red']}; font-weight:600"
    if val <= 3:
        return f"color: {COLORS['accent_amber']}"
    return f"color: {COLORS['accent_green']}"

_styler = worst_10.style
try:
    _styler = _styler.map(_color_delay, subset=["Delay (days)"]).map(_color_csat, subset=["CSAT"])
except AttributeError:
    _styler = _styler.applymap(_color_delay, subset=["Delay (days)"]).applymap(_color_csat, subset=["CSAT"])

st.dataframe(
    _styler,
    use_container_width=True,
    height=380,
)
