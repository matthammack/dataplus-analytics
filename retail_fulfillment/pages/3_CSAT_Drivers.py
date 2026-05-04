"""
CSAT Drivers — Last Mile Fulfillment Analytics
===============================================
CSAT distribution, delivery-bucket breakdowns, feature importances, and
delay-vs-score regression analysis.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from scipy import stats

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from shared.theme import apply_theme, kpi_card, insight_box, data_source_badge
from shared.config import COLORS, PLOTLY_BASE

st.set_page_config(
    page_title="CSAT Drivers | Fulfillment Analytics",
    page_icon="⭐",
    layout="wide",
)
apply_theme()

from pipelines.data_loader import get_data
import models.csat_predictor as csat_pred

df, is_real_data = get_data()

# ── Page header ───────────────────────────────────────────────────────────────
col_title, col_badge = st.columns([5, 1])
with col_title:
    st.markdown("## CSAT Drivers")
    st.markdown(
        "<p style='color:#8B93A8;font-size:0.95rem;margin-top:-10px;'>"
        "Understanding what drives customer satisfaction in last-mile delivery"
        "</p>",
        unsafe_allow_html=True,
    )
with col_badge:
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown(data_source_badge(is_real_data), unsafe_allow_html=True)

st.markdown("---")

# ── Train / load CSAT model ───────────────────────────────────────────────────
with st.spinner("Loading CSAT model…"):
    model, metrics = csat_pred.get_or_train(df)

# ── Model performance banner ──────────────────────────────────────────────────
m1, m2, m3 = st.columns(3)
with m1:
    st.markdown(
        kpi_card("Model AUC", f"{metrics['auc']:.3f}", "ROC-AUC on hold-out set", "pos"),
        unsafe_allow_html=True,
    )
with m2:
    st.markdown(
        kpi_card("Precision", f"{metrics['precision']:.3f}", "CSAT ≥ 4 prediction precision", "neutral"),
        unsafe_allow_html=True,
    )
with m3:
    st.markdown(
        kpi_card("Recall", f"{metrics['recall']:.3f}", "CSAT ≥ 4 prediction recall", "neutral"),
        unsafe_allow_html=True,
    )

st.markdown("<br>", unsafe_allow_html=True)

# ── Row 1: Donut + Box plots ──────────────────────────────────────────────────
col_donut, col_box = st.columns(2)

# CSAT Donut
with col_donut:
    csat_counts = df["review_score"].value_counts().sort_index()
    star_colors = [
        COLORS["accent_red"],
        "#F07840",
        COLORS["accent_amber"],
        "#8BC34A",
        COLORS["accent_green"],
    ]
    labels = [f"{int(s)} Star{'s' if s > 1 else ''}" for s in csat_counts.index]

    fig_donut = go.Figure(
        go.Pie(
            labels=labels,
            values=csat_counts.values,
            hole=0.52,
            marker_colors=star_colors[: len(csat_counts)],
            textfont=dict(size=13, color="#F4F4F4"),
            hovertemplate="<b>%{label}</b><br>Count: %{value:,}<br>Share: %{percent}<extra></extra>",
        )
    )
    good_pct = (df["review_score"] >= 4).mean() * 100
    fig_donut.update_layout(
        **PLOTLY_BASE,
        title="CSAT Score Distribution",
        height=360,
        annotations=[
            dict(
                text=f"<b>{good_pct:.1f}%</b><br>≥ 4 Stars",
                x=0.5, y=0.5,
                font=dict(size=14, color="#F4F4F4"),
                showarrow=False,
            )
        ],
    )
    st.plotly_chart(fig_donut, use_container_width=True)

# Box plots by delivery bucket
with col_box:
    bins = [0, 3, 7, 14, float("inf")]
    labels_b = ["1–3 days", "4–7 days", "8–14 days", "15+ days"]
    df["delivery_bucket"] = pd.cut(
        df["delivery_days"], bins=bins, labels=labels_b, right=True
    )

    bucket_colors = [
        COLORS["accent_green"],
        COLORS["accent_blue"],
        COLORS["accent_amber"],
        COLORS["accent_red"],
    ]

    fig_box = go.Figure()
    for i, bucket in enumerate(labels_b):
        subset = df[df["delivery_bucket"] == bucket]["review_score"]
        if len(subset) == 0:
            continue
        fig_box.add_trace(
            go.Box(
                y=subset,
                name=bucket,
                marker_color=bucket_colors[i],
                line_color=bucket_colors[i],
                fillcolor=f"rgba{tuple(int(bucket_colors[i].lstrip('#')[j:j+2], 16) for j in (0, 2, 4)) + (0.2,)}",
                boxmean=True,
                hovertemplate="<b>%{x}</b><br>CSAT: %{y}<extra></extra>",
            )
        )

    fig_box.update_layout(
        **PLOTLY_BASE,
        title="CSAT Score by Delivery Speed Bucket",
        xaxis=dict(title="Delivery Speed", showgrid=False),
        yaxis=dict(title="Review Score (1–5)", gridcolor="#2A2F3E", range=[0.5, 5.5]),
        height=360,
        showlegend=False,
    )
    st.plotly_chart(fig_box, use_container_width=True)

# ── Row 2: Feature Importances + Regression scatter ──────────────────────────
col_fi, col_reg = st.columns(2)

# Feature importances
with col_fi:
    fi = metrics["feature_importances"]
    readable_names = {
        "delay_days": "Delay Days",
        "is_late_int": "Is Late",
        "freight_ratio": "Freight Ratio",
        "delivery_days": "Delivery Days",
        "sla_breach_int": "SLA Breach",
    }
    fi_df = (
        pd.DataFrame.from_dict(fi, orient="index", columns=["importance"])
        .rename(index=readable_names)
        .sort_values("importance")
    )

    bar_colors_fi = [
        COLORS["accent_blue"] if v < fi_df["importance"].max() * 0.9 else COLORS["accent_purple"]
        for v in fi_df["importance"]
    ]

    fig_fi = go.Figure(
        go.Bar(
            x=fi_df["importance"],
            y=fi_df.index,
            orientation="h",
            marker_color=bar_colors_fi,
            text=fi_df["importance"].round(3),
            textposition="outside",
            hovertemplate="<b>%{y}</b><br>Importance: %{x:.4f}<extra></extra>",
        )
    )
    fig_fi.update_layout(
        **PLOTLY_BASE,
        title="CSAT Model — Feature Importances",
        xaxis=dict(title="Importance Score", showgrid=False),
        yaxis=dict(title="", showgrid=False),
        height=360,
        showlegend=False,
    )
    st.plotly_chart(fig_fi, use_container_width=True)

# Regression scatter: delay_days vs review_score
with col_reg:
    sample_n = min(4000, len(df))
    df_samp = df.sample(n=sample_n, random_state=42)

    # Compute OLS trendline
    slope, intercept, r_value, p_value, _ = stats.linregress(
        df_samp["delay_days"], df_samp["review_score"]
    )
    x_line = np.linspace(df_samp["delay_days"].min(), df_samp["delay_days"].max(), 100)
    y_line = slope * x_line + intercept

    fig_reg = go.Figure()
    fig_reg.add_trace(
        go.Scatter(
            x=df_samp["delay_days"],
            y=df_samp["review_score"],
            mode="markers",
            name="Orders",
            marker=dict(
                color=df_samp["is_late"].astype(int),
                colorscale=[[0, COLORS["on_time"]], [1, COLORS["late"]]],
                opacity=0.4,
                size=4,
            ),
            hovertemplate="Delay: %{x:.1f}d<br>CSAT: %{y}<extra></extra>",
        )
    )
    fig_reg.add_trace(
        go.Scatter(
            x=x_line,
            y=y_line,
            mode="lines",
            name=f"Trend (slope={slope:.3f})",
            line=dict(color=COLORS["accent_amber"], width=2.5, dash="solid"),
        )
    )
    fig_reg.update_layout(
        **PLOTLY_BASE,
        title="Delay Days vs Review Score",
        xaxis=dict(title="Delay Days", showgrid=False),
        yaxis=dict(title="Review Score (1–5)", gridcolor="#2A2F3E", range=[0.5, 5.5]),
        height=360,
        legend=dict(**PLOTLY_BASE["legend"], orientation="h", y=-0.25),
    )
    st.plotly_chart(fig_reg, use_container_width=True)

# ── Insight callout ───────────────────────────────────────────────────────────
csat_per_day = abs(slope)
st.markdown(
    insight_box(
        "CSAT Impact of Delays",
        f"Linear regression across {sample_n:,} sampled orders shows that every "
        f"additional <b>day of delay</b> reduces CSAT by approximately "
        f"<b>{csat_per_day:.3f} points</b> (R²={r_value**2:.3f}, "
        f"p={'< 0.001' if p_value < 0.001 else f'{p_value:.3f}'}).<br>"
        f"An order delayed by <b>7 days</b> is predicted to score "
        f"<b>{max(1.0, intercept + slope*7):.2f}/5</b> on average vs "
        f"<b>{min(5.0, intercept):.2f}/5</b> for an on-time delivery.",
        "warning" if csat_per_day > 0.05 else "info",
    ),
    unsafe_allow_html=True,
)

st.markdown("<br>", unsafe_allow_html=True)

# ── CSAT by bucket summary table ─────────────────────────────────────────────
st.markdown("#### CSAT Summary by Delivery Bucket")
bucket_summary = (
    df.groupby("delivery_bucket", observed=True)
    .agg(
        orders=("order_id", "count"),
        avg_csat=("review_score", "mean"),
        pct_good=("review_score", lambda x: (x >= 4).mean() * 100),
        avg_delay=("delay_days", "mean"),
    )
    .reset_index()
    .rename(
        columns={
            "delivery_bucket": "Delivery Bucket",
            "orders": "Orders",
            "avg_csat": "Avg CSAT",
            "pct_good": "% CSAT ≥ 4",
            "avg_delay": "Avg Delay",
        }
    )
)
bucket_summary["Avg CSAT"] = bucket_summary["Avg CSAT"].round(2)
bucket_summary["% CSAT ≥ 4"] = bucket_summary["% CSAT ≥ 4"].round(1)
bucket_summary["Avg Delay"] = bucket_summary["Avg Delay"].round(2)

def _color_csat_val(val):
    if val < 3.0:
        return f"color: {COLORS['accent_red']}; font-weight:600"
    if val < 4.0:
        return f"color: {COLORS['accent_amber']}"
    return f"color: {COLORS['accent_green']}"

st.dataframe(
    bucket_summary.style.applymap(_color_csat_val, subset=["Avg CSAT"]),
    use_container_width=True,
)
