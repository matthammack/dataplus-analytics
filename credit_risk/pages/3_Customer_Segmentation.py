"""
Customer Segmentation — K-means clustering, cluster profiles, segment migration,
and borrower tier labeling.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).parent.parent))

from shared.theme import apply_theme, kpi_card, insight_box, data_source_badge, section_header
from shared.config import COLORS, TIER_COLORS, fmt_currency, fmt_pct, PLOTLY_LAYOUT


st.set_page_config(
    page_title="Customer Segmentation | Credit Risk Analytics",
    page_icon="👥",
    layout="wide",
    initial_sidebar_state="expanded",
)

apply_theme()

SEGMENT_LABELS = {
    0: "Prime Borrowers",
    1: "Near-Prime",
    2: "Subprime",
    3: "High Risk",
    4: "Unverified",
}

SEGMENT_COLORS = [
    COLORS["risk_low"],       # Prime
    COLORS["chart"][0],       # Near-Prime
    COLORS["risk_medium"],    # Subprime
    COLORS["risk_high"],      # High Risk
    COLORS["risk_critical"],  # Unverified
]

CLUSTER_FEATURES = [
    "pd_score",
    "debt_to_income",
    "annuity_to_income",
    "employed_years",
    "ext_source_mean",
    "age_years",
    "bureau_active_credits",
    "prev_approved_rate",
]


@st.cache_data(show_spinner="Loading data and running K-means clustering...")
def load_and_cluster():
    from pipelines.data_loader import load_data
    from models.default_probability import get_or_train

    df, is_real = load_data()
    _, _, _, encoders, pd_series = get_or_train(df)
    df["pd_score"] = pd_series

    # Prepare cluster features
    feats = [f for f in CLUSTER_FEATURES if f in df.columns]
    X_cluster = df[feats].fillna(df[feats].median())

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_cluster)

    kmeans = KMeans(n_clusters=5, random_state=42, n_init=10)
    labels = kmeans.fit_predict(X_scaled)

    # Order clusters by average PD (ascending) so label 0 = best
    cluster_pd = {c: df["pd_score"][labels == c].mean() for c in range(5)}
    rank_order = sorted(cluster_pd, key=cluster_pd.get)
    remap = {old: new for new, old in enumerate(rank_order)}
    df["cluster"] = pd.Series(labels).map(remap).values
    df["segment"] = df["cluster"].map(SEGMENT_LABELS)

    return df, is_real, feats


df, is_real, cluster_feats = load_and_cluster()

# ── Sidebar filters ────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### Filters")
    income_filter = st.multiselect(
        "Income Type",
        options=sorted(df["NAME_INCOME_TYPE"].unique()),
        default=sorted(df["NAME_INCOME_TYPE"].unique()),
    )
    education_filter = st.multiselect(
        "Education Type",
        options=sorted(df["NAME_EDUCATION_TYPE"].unique()),
        default=sorted(df["NAME_EDUCATION_TYPE"].unique()),
    )
    contract_filter = st.multiselect(
        "Contract Type",
        options=sorted(df["NAME_CONTRACT_TYPE"].unique()),
        default=sorted(df["NAME_CONTRACT_TYPE"].unique()),
    )
    sample_size = st.slider(
        "Chart Sample Size",
        500, min(10000, len(df)), 3000, 500,
        help="Number of points shown in scatter plot",
    )

filt = (
    df["NAME_INCOME_TYPE"].isin(income_filter)
    & df["NAME_EDUCATION_TYPE"].isin(education_filter)
    & df["NAME_CONTRACT_TYPE"].isin(contract_filter)
)
df_view = df[filt].copy()

# ── Header ─────────────────────────────────────────────────────────────────
col_title, col_badge = st.columns([6, 1])
with col_title:
    st.title("👥 Customer Segmentation")
    st.caption("K-means clustering (k=5) on credit risk features — segment profiles and recommendations")
with col_badge:
    st.write("")
    st.write("")
    data_source_badge(is_real)

# ── KPI Row ────────────────────────────────────────────────────────────────
k1, k2, k3, k4 = st.columns(4)

prime_rate = (df_view["cluster"] == 0).mean()
high_risk_rate = df_view["cluster"].isin([3, 4]).mean()
avg_pd_prime = df_view.loc[df_view["cluster"] == 0, "pd_score"].mean()
avg_pd_worst = df_view.loc[df_view["cluster"] == 4, "pd_score"].mean()

with k1:
    kpi_card("Prime Borrowers Share", fmt_pct(prime_rate),
             delta="Cluster 0", delta_positive=prime_rate >= 0.30)
with k2:
    kpi_card("High Risk + Unverified", fmt_pct(high_risk_rate),
             delta="Clusters 3–4", delta_positive=high_risk_rate <= 0.20)
with k3:
    kpi_card("Prime Avg PD", fmt_pct(avg_pd_prime),
             delta="Best segment", delta_positive=avg_pd_prime <= 0.05)
with k4:
    kpi_card("Unverified Avg PD", fmt_pct(avg_pd_worst),
             delta="Riskiest segment", delta_positive=avg_pd_worst <= 0.25)

st.markdown("<br>", unsafe_allow_html=True)

# ── Scatter Plot ──────────────────────────────────────────────────────────
section_header("PD vs Debt-to-Income Ratio by Segment")

rng = np.random.default_rng(99)
idx = rng.choice(len(df_view), size=min(sample_size, len(df_view)), replace=False)
scatter_df = df_view.iloc[idx].copy()

fig_scatter = go.Figure()

for cid in sorted(scatter_df["cluster"].unique()):
    seg_name = SEGMENT_LABELS.get(cid, f"Cluster {cid}")
    sub = scatter_df[scatter_df["cluster"] == cid]
    fig_scatter.add_trace(
        go.Scatter(
            x=sub["debt_to_income"],
            y=sub["pd_score"],
            mode="markers",
            name=seg_name,
            marker=dict(
                color=SEGMENT_COLORS[cid % len(SEGMENT_COLORS)],
                size=(sub["AMT_CREDIT"] / sub["AMT_CREDIT"].max() * 12 + 3).clip(3, 15),
                opacity=0.65,
                line=dict(width=0.3, color="rgba(0,0,0,0.3)"),
            ),
            hovertemplate=(
                f"<b>{seg_name}</b><br>"
                "Debt/Income: %{x:.2f}<br>"
                "PD: %{y:.2%}<br>"
                "Loan: $%{customdata:,.0f}<extra></extra>"
            ),
            customdata=sub["AMT_CREDIT"],
        )
    )

fig_scatter.update_layout(
    **PLOTLY_LAYOUT,
    height=420,
    xaxis_title="Debt-to-Income Ratio",
    yaxis_title="Probability of Default",
    legend=dict(font_size=11),
    xaxis=dict(range=[0, min(df_view["debt_to_income"].quantile(0.99), 15)]),
    yaxis=dict(range=[0, min(df_view["pd_score"].quantile(0.995), 1)]),
)
st.plotly_chart(fig_scatter, use_container_width=True)

# ── Cluster Profiles ──────────────────────────────────────────────────────
st.markdown("<br>", unsafe_allow_html=True)
section_header("Segment Profile Comparison")

profile_metrics = [
    ("pd_score",           "Avg PD"),
    ("debt_to_income",     "Debt/Income"),
    ("annuity_to_income",  "Annuity/Income"),
    ("employed_years",     "Employed Years"),
    ("ext_source_mean",    "Ext Score Mean"),
    ("age_years",          "Age (yrs)"),
    ("bureau_active_credits", "Bureau Credits"),
    ("prev_approved_rate", "Prior Approval Rate"),
]

profile_data = []
for cid in range(5):
    seg = df_view[df_view["cluster"] == cid]
    row = {"Segment": SEGMENT_LABELS[cid], "Count": len(seg)}
    for col, label in profile_metrics:
        if col in seg.columns:
            row[label] = seg[col].mean()
    profile_data.append(row)

profile_df = pd.DataFrame(profile_data)

# Bar charts for each metric
n_metrics = len(profile_metrics)
cols_per_row = 4
rows = (n_metrics + cols_per_row - 1) // cols_per_row

metric_names = [m[1] for m in profile_metrics]
for row_i in range(rows):
    cols = st.columns(cols_per_row)
    for col_i in range(cols_per_row):
        idx_m = row_i * cols_per_row + col_i
        if idx_m >= n_metrics:
            break
        metric = metric_names[idx_m]
        if metric not in profile_df.columns:
            continue
        with cols[col_i]:
            fig_bar = go.Figure(
                go.Bar(
                    x=profile_df["Segment"],
                    y=profile_df[metric],
                    marker_color=SEGMENT_COLORS[:5],
                    hovertemplate=f"<b>%{{x}}</b><br>{metric}: %{{y:.3f}}<extra></extra>",
                )
            )
            fig_bar.update_layout(
                **PLOTLY_LAYOUT,
                height=220,
                title=dict(text=metric, font_size=12),
                showlegend=False,
                margin=dict(l=10, r=10, t=35, b=30),
                xaxis=dict(tickfont_size=9),
                yaxis=dict(title="", tickfont_size=9),
            )
            st.plotly_chart(fig_bar, use_container_width=True)

# ── Segment Migration Table ───────────────────────────────────────────────
st.markdown("<br>", unsafe_allow_html=True)
section_header("Risk Tier Migration (Quarter-over-Quarter Simulation)")

rng2 = np.random.default_rng(123)
n_migrants = min(len(df_view), 5000)
mig_idx = rng2.choice(len(df_view), n_migrants, replace=False)
mig_df = df_view.iloc[mig_idx].copy().reset_index(drop=True)

tier_order = ["Low", "Medium", "High", "Critical"]

# Simulate prior quarter risk tier with some movement
def _perturb_tier(tier, rng_local):
    tier_idx = tier_order.index(tier)
    # 70% stay, 20% move one level, 10% move two levels
    roll = rng_local.random()
    if roll < 0.70:
        return tier
    elif roll < 0.85:
        new_idx = np.clip(tier_idx + rng_local.choice([-1, 1]), 0, 3)
        return tier_order[new_idx]
    else:
        new_idx = np.clip(tier_idx + rng_local.choice([-2, -1, 1, 2]), 0, 3)
        return tier_order[new_idx]

mig_df["prior_tier"] = [_perturb_tier(t, rng2) for t in mig_df["risk_tier"]]

# Build migration matrix
mig_matrix = pd.crosstab(
    mig_df["prior_tier"],
    mig_df["risk_tier"],
    margins=False,
).reindex(index=tier_order, columns=tier_order, fill_value=0)

mig_pct = mig_matrix.div(mig_matrix.sum(axis=1), axis=0) * 100

fig_heatmap = go.Figure(
    go.Heatmap(
        z=mig_pct.values,
        x=tier_order,
        y=tier_order,
        colorscale=[[0, "#0f172a"], [0.5, "#3b82f6"], [1, "#ef4444"]],
        text=[[f"{v:.1f}%" for v in row] for row in mig_pct.values],
        texttemplate="%{text}",
        textfont_size=12,
        hovertemplate="From: %{y}<br>To: %{x}<br>Rate: %{z:.1f}%<extra></extra>",
        showscale=True,
        colorbar=dict(
            title="Migration %",
            tickfont_color="#e2e8f0",
            title_font_color="#e2e8f0",
        ),
    )
)
fig_heatmap.update_layout(
    **PLOTLY_LAYOUT,
    height=340,
    xaxis_title="Current Quarter Tier",
    yaxis_title="Prior Quarter Tier",
    margin=dict(l=80, r=20, t=30, b=60),
)
st.plotly_chart(fig_heatmap, use_container_width=True)

# ── Segment Summary Table ─────────────────────────────────────────────────
st.markdown("<br>", unsafe_allow_html=True)
section_header("Segment Summary & Recommendations")

RECOMMENDATIONS = {
    "Prime Borrowers":  "Approve at standard rates. Offer premium products.",
    "Near-Prime":       "Approve with standard underwriting. Consider rate tiering.",
    "Subprime":         "Manual review recommended. Apply risk-based pricing (+150-200bps).",
    "High Risk":        "Enhanced underwriting required. Require collateral or co-signer.",
    "Unverified":       "Decline or require additional income/identity verification.",
}

seg_summary = (
    df_view.groupby("segment")
    .agg(
        Count=("SK_ID_CURR", "count"),
        Avg_PD=("pd_score", "mean"),
        Avg_Loan=("AMT_CREDIT", "mean"),
        Total_Exposure=("AMT_CREDIT", "sum"),
        Avg_DTI=("debt_to_income", "mean"),
        Avg_Age=("age_years", "mean"),
    )
    .reset_index()
)

seg_order_map = {v: k for k, v in SEGMENT_LABELS.items()}
seg_summary["_order"] = seg_summary["segment"].map(seg_order_map)
seg_summary = seg_summary.sort_values("_order").drop("_order", axis=1)

seg_summary["Recommendation"] = seg_summary["segment"].map(RECOMMENDATIONS)
seg_summary["Avg PD"] = seg_summary["Avg_PD"].apply(lambda x: f"{x:.2%}")
seg_summary["Avg Loan"] = seg_summary["Avg_Loan"].apply(fmt_currency)
seg_summary["Total Exposure"] = seg_summary["Total_Exposure"].apply(fmt_currency)
seg_summary["Avg DTI"] = seg_summary["Avg_DTI"].apply(lambda x: f"{x:.2f}x")
seg_summary["Avg Age"] = seg_summary["Avg_Age"].apply(lambda x: f"{x:.0f} yrs")

display = seg_summary[[
    "segment", "Count", "Avg PD", "Avg Loan", "Total Exposure",
    "Avg DTI", "Avg Age", "Recommendation"
]].rename(columns={"segment": "Segment"})

st.dataframe(display, use_container_width=True, hide_index=True)

# ── Insights ──────────────────────────────────────────────────────────────
st.markdown("<br>", unsafe_allow_html=True)
prime_count = (df_view["cluster"] == 0).sum()
hri_count = df_view["cluster"].isin([3, 4]).sum()
total = len(df_view)

insight_box(
    f"<b>Segment Distribution:</b> {prime_count:,} ({prime_count/total:.1%}) borrowers fall in the "
    f"<b>Prime</b> segment with low default risk. "
    f"{hri_count:,} ({hri_count/total:.1%}) are in <b>High Risk + Unverified</b> segments requiring "
    f"enhanced underwriting or decline.",
    level="info",
)

# Find most stable segment
stable_seg = (
    mig_pct.to_numpy().diagonal()
)
most_stable_idx = stable_seg.argmax()
insight_box(
    f"<b>Migration Risk:</b> The <b>{tier_order[most_stable_idx]}</b> tier shows the highest quarter-over-quarter "
    f"stability ({stable_seg[most_stable_idx]:.1f}% retention). "
    f"Monitor accounts migrating from Medium → High tier as an early warning signal.",
    level="warning" if mig_pct.loc["Low", "Critical"] > 2 else "info",
)
