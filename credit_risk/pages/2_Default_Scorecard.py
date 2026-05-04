"""
Default Scorecard — model performance metrics, feature importance, SHAP, ROC curve,
score distribution, and traditional scorecard points table.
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
    page_title="Default Scorecard | Credit Risk Analytics",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded",
)

apply_theme()


@st.cache_data(show_spinner="Loading data and training models...")
def load_and_train():
    from pipelines.data_loader import load_data
    from models.default_probability import get_or_train, compute_roc_curve, compute_ks_statistic
    from models.scorecard import build_scorecard, score_applicants

    df, is_real = load_data()

    # LightGBM model
    model, auc, importances, encoders, pd_series = get_or_train(df)
    df["pd_score"] = pd_series

    # ROC curve
    roc_df = compute_roc_curve(df, pd_series)

    # KS statistic
    ks = compute_ks_statistic(df, pd_series)

    # Scorecard
    sc_model, scorecard_df, woe_maps, iv_summary, sc_auc, useful_features, intercept_score, coefs = \
        build_scorecard(df)
    scores = score_applicants(df, sc_model, woe_maps, useful_features, intercept_score, coefs)
    df["scorecard_points"] = scores

    return (df, is_real, model, auc, importances, encoders, pd_series,
            roc_df, ks, scorecard_df, iv_summary, sc_auc)


@st.cache_data(show_spinner="Computing SHAP values (this may take ~30s)...")
def get_shap(_model, _df, _encoders):
    """Cache SHAP values separately to avoid recomputing."""
    try:
        from models.default_probability import get_shap_values
        shap_vals, X_sample, feature_names = get_shap_values(_model, _df, _encoders, n_sample=1500)
        mean_shap = pd.DataFrame({
            "feature": feature_names,
            "mean_abs_shap": np.abs(shap_vals).mean(axis=0),
        }).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
        return mean_shap, True
    except ImportError:
        return pd.DataFrame(), False


# ── Load Data ──────────────────────────────────────────────────────────────
(df, is_real, model, auc, importances, encoders, pd_series,
 roc_df, ks, scorecard_df, iv_summary, sc_auc) = load_and_train()

# ── Sidebar ────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### Model Controls")
    pd_threshold = st.slider(
        "PD Approval Threshold",
        min_value=0.05, max_value=0.40,
        value=0.15, step=0.01,
        help="Accounts with PD below this threshold are approved",
    )
    show_shap = st.checkbox("Compute SHAP values", value=True,
                            help="Enable SHAP explainability (adds ~30s first run)")
    n_score_bands = st.slider("Score Bands", 5, 15, 10)

# ── Page Header ────────────────────────────────────────────────────────────
col_title, col_badge = st.columns([6, 1])
with col_title:
    st.title("🎯 Default Scorecard & Model Performance")
    st.caption("LightGBM default probability model + traditional WoE scorecard analytics")
with col_badge:
    st.write("")
    st.write("")
    data_source_badge(is_real)

# ── KPI Row ────────────────────────────────────────────────────────────────
gini = 2 * auc - 1
approval_rate = (pd_series < pd_threshold).mean()
k1, k2, k3, k4 = st.columns(4)

with k1:
    kpi_card(
        "Model AUC",
        f"{auc:.4f}",
        delta="LightGBM",
        delta_positive=auc >= 0.70,
        help_text="Area Under ROC Curve — higher = better discrimination",
    )
with k2:
    kpi_card(
        "Gini Coefficient",
        f"{gini:.4f}",
        delta="2×AUC − 1",
        delta_positive=gini >= 0.40,
        help_text="Standard credit risk performance metric; 0.4+ is good",
    )
with k3:
    kpi_card(
        "KS Statistic",
        f"{ks:.4f}",
        delta="Max separation",
        delta_positive=ks >= 0.30,
        help_text="Kolmogorov–Smirnov: max distance between default/non-default CDFs",
    )
with k4:
    kpi_card(
        f"Approval Rate @{pd_threshold:.0%} PD",
        fmt_pct(approval_rate),
        delta=f"Threshold: {pd_threshold:.0%}",
        delta_positive=approval_rate >= 0.75,
        help_text="% of portfolio approved at selected PD threshold",
    )

st.markdown("<br>", unsafe_allow_html=True)

# ── Feature Importance + SHAP ──────────────────────────────────────────────
col_fi, col_shap = st.columns(2)

with col_fi:
    section_header("LightGBM Feature Importances (Top 15)")
    top15 = importances.head(15).sort_values("importance")
    fig_fi = go.Figure(
        go.Bar(
            x=top15["importance"],
            y=top15["feature"],
            orientation="h",
            marker=dict(
                color=top15["importance"],
                colorscale=[[0, "#1e3a5f"], [1, "#3b82f6"]],
                showscale=False,
            ),
            hovertemplate="<b>%{y}</b><br>Importance: %{x:,.0f}<extra></extra>",
        )
    )
    fig_fi.update_layout(
        **PLOTLY_LAYOUT,
        height=400,
        xaxis_title="Feature Importance (Split gain)",
        yaxis_title="",
        margin=dict(l=10, r=20, t=30, b=20),
    )
    st.plotly_chart(fig_fi, use_container_width=True)

with col_shap:
    section_header("SHAP Feature Impact (Mean |SHAP| Value)")

    if show_shap:
        mean_shap, shap_ok = get_shap(model, df, encoders)
        if shap_ok and not mean_shap.empty:
            top_shap = mean_shap.head(15).sort_values("mean_abs_shap")
            fig_shap = go.Figure(
                go.Bar(
                    x=top_shap["mean_abs_shap"],
                    y=top_shap["feature"],
                    orientation="h",
                    marker=dict(
                        color=top_shap["mean_abs_shap"],
                        colorscale=[[0, "#2d1b69"], [1, "#8b5cf6"]],
                        showscale=False,
                    ),
                    hovertemplate="<b>%{y}</b><br>Mean |SHAP|: %{x:.4f}<extra></extra>",
                )
            )
            fig_shap.update_layout(
                **PLOTLY_LAYOUT,
                height=400,
                xaxis_title="Mean |SHAP Value|",
                yaxis_title="",
                margin=dict(l=10, r=20, t=30, b=20),
            )
            st.plotly_chart(fig_shap, use_container_width=True)
        else:
            st.info("Install `shap` package for SHAP explainability: `pip install shap`")
    else:
        st.info("Enable SHAP values in the sidebar to view this chart.")

# ── Score Distribution + ROC Curve ───────────────────────────────────────
st.markdown("<br>", unsafe_allow_html=True)
col_dist, col_roc = st.columns(2)

with col_dist:
    section_header("PD Score Distribution")

    if "TARGET" in df.columns:
        hist_data = [
            go.Histogram(
                x=pd_series[df["TARGET"] == 0],
                name="Non-Default (0)",
                opacity=0.7,
                marker_color=COLORS["risk_low"],
                nbinsx=60,
                hovertemplate="PD: %{x:.3f}<br>Count: %{y:,}<extra></extra>",
            ),
            go.Histogram(
                x=pd_series[df["TARGET"] == 1],
                name="Default (1)",
                opacity=0.7,
                marker_color=COLORS["risk_critical"],
                nbinsx=60,
                hovertemplate="PD: %{x:.3f}<br>Count: %{y:,}<extra></extra>",
            ),
        ]
    else:
        hist_data = [
            go.Histogram(
                x=pd_series,
                name="All Accounts",
                opacity=0.8,
                marker_color=COLORS["primary"],
                nbinsx=60,
            )
        ]

    fig_hist = go.Figure(hist_data)
    fig_hist.add_vline(
        x=pd_threshold,
        line_dash="dash",
        line_color="#eab308",
        annotation_text=f"Threshold {pd_threshold:.0%}",
        annotation_font_color="#eab308",
        annotation_position="top right",
    )
    fig_hist.update_layout(
        **PLOTLY_LAYOUT,
        barmode="overlay",
        height=360,
        xaxis_title="Probability of Default",
        yaxis_title="Count",
        legend=dict(font_size=11),
    )
    st.plotly_chart(fig_hist, use_container_width=True)

with col_roc:
    section_header("ROC Curve")

    # Subsample for display
    step = max(1, len(roc_df) // 500)
    roc_display = roc_df.iloc[::step]

    fig_roc = go.Figure()
    fig_roc.add_trace(
        go.Scatter(
            x=roc_display["fpr"],
            y=roc_display["tpr"],
            mode="lines",
            name=f"LightGBM (AUC={auc:.4f})",
            line=dict(color=COLORS["primary"], width=2.5),
            hovertemplate="FPR: %{x:.3f}<br>TPR: %{y:.3f}<extra></extra>",
        )
    )
    fig_roc.add_trace(
        go.Scatter(
            x=[0, 1], y=[0, 1],
            mode="lines",
            name="Random (AUC=0.50)",
            line=dict(color="#475569", width=1.5, dash="dash"),
        )
    )
    fig_roc.update_layout(
        **PLOTLY_LAYOUT,
        height=360,
        xaxis_title="False Positive Rate",
        yaxis_title="True Positive Rate",
        legend=dict(font_size=11, x=0.55, y=0.1),
        xaxis=dict(range=[0, 1]),
        yaxis=dict(range=[0, 1.02]),
    )
    st.plotly_chart(fig_roc, use_container_width=True)

# ── Score Band Table ──────────────────────────────────────────────────────
st.markdown("<br>", unsafe_allow_html=True)
section_header("Score Band Analysis")

band_edges = np.linspace(0, 1, n_score_bands + 1)
df_banded = df.copy()
df_banded["pd_band"] = pd.cut(pd_series, bins=band_edges, include_lowest=True)

band_stats = (
    df_banded.groupby("pd_band", observed=True)
    .agg(
        Count=("SK_ID_CURR", "count"),
        Avg_PD=("pd_score", "mean"),
        Default_Rate=("TARGET", "mean") if "TARGET" in df_banded.columns else ("pd_score", "mean"),
        Avg_Exposure=("AMT_CREDIT", "mean"),
        Total_Exposure=("AMT_CREDIT", "sum"),
    )
    .reset_index()
)

band_stats["PD Range"] = band_stats["pd_band"].astype(str)
band_stats["Pct of Portfolio"] = (band_stats["Count"] / band_stats["Count"].sum()).apply(fmt_pct)
band_stats["Avg PD"] = band_stats["Avg_PD"].apply(lambda x: f"{x:.2%}")
band_stats["Default Rate"] = band_stats["Default_Rate"].apply(lambda x: f"{x:.2%}")
band_stats["Avg Exposure"] = band_stats["Avg_Exposure"].apply(fmt_currency)
band_stats["Total Exposure"] = band_stats["Total_Exposure"].apply(fmt_currency)
band_stats["Recommendation"] = band_stats["Avg_PD"].apply(
    lambda p: "✅ Approve" if p < 0.10 else
              "⚠️ Review" if p < 0.20 else
              "⚠️ Manual Review" if p < 0.35 else
              "❌ Decline"
)

display_cols = ["PD Range", "Count", "Pct of Portfolio", "Avg PD",
                "Default Rate", "Avg Exposure", "Total Exposure", "Recommendation"]
st.dataframe(band_stats[display_cols], use_container_width=True, hide_index=True)

# ── Scorecard Points Table ────────────────────────────────────────────────
st.markdown("<br>", unsafe_allow_html=True)
section_header("Traditional WoE Scorecard — Points Table")

st.caption(
    "Standard banking scorecard: Base Score 600 | PDO 20 | 50:1 odds at base. "
    f"Scorecard Logistic Regression AUC = **{sc_auc:.4f}**"
)

col_sc, col_iv = st.columns([7, 3])

with col_sc:
    if not scorecard_df.empty:
        st.dataframe(
            scorecard_df.head(60),
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.info("Scorecard not available — insufficient features met IV threshold.")

with col_iv:
    st.markdown("##### Information Values")
    if not iv_summary.empty:
        iv_display = iv_summary.copy()
        iv_display["IV"] = iv_display["iv"].apply(lambda x: f"{x:.4f}")
        iv_display["Predictive Power"] = iv_display["iv"].apply(
            lambda x: "Useless" if x < 0.02 else
                      "Weak" if x < 0.10 else
                      "Medium" if x < 0.30 else
                      "Strong" if x < 0.50 else "Suspicious"
        )
        st.dataframe(
            iv_display[["feature", "IV", "Predictive Power"]].rename(
                columns={"feature": "Feature"}
            ),
            use_container_width=True,
            hide_index=True,
        )
