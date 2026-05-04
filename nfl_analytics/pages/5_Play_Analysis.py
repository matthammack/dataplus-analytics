"""
Page 5 – Play Analysis
EPA by play type, down×distance heatmap, field position efficiency, quarter breakdown.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from shared.theme import apply_theme, render_kpi_row, insight_box, data_source_badge, apply_plotly_defaults, sidebar_branding
from shared.config import COLORS, CHART_PALETTE, SEASONS, DEFAULT_SEASON

st.set_page_config(
    page_title="Play Analysis | NFL Analytics",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded",
)
apply_theme()
sidebar_branding("Play Analysis")


@st.cache_data(ttl=3600)
def load_data(seasons=None):
    from pipelines.data_loader import load_nfl_data
    if seasons is None:
        seasons = [DEFAULT_SEASON]
    return load_nfl_data(seasons)


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    selected_season = st.selectbox("Season", SEASONS, index=len(SEASONS) - 1)
    from pipelines.data_loader import TEAM_ABBREVS
    team_options = ["All Teams"] + sorted(TEAM_ABBREVS)
    selected_team = st.selectbox("Team Filter", team_options, index=0)
    play_type_filter = st.multiselect("Play Types", ["pass", "run"], default=["pass", "run"])

pbp_df, _, team_df, is_real = load_data([selected_season])
data_source_badge(is_real)

# ── Filter ────────────────────────────────────────────────────────────────────
df = pbp_df.copy()
if selected_team != "All Teams" and "posteam" in df.columns:
    df = df[df["posteam"] == selected_team]
if play_type_filter and "play_type" in df.columns:
    df = df[df["play_type"].isin(play_type_filter)]
if df.empty:
    st.warning("No plays match the current filters.")
    st.stop()

# ── Header ────────────────────────────────────────────────────────────────────
team_label = selected_team if selected_team != "All Teams" else "League-Wide"
st.markdown(f"## 🎯 Play Analysis — {team_label} ({selected_season})")

# ── KPIs ──────────────────────────────────────────────────────────────────────
avg_epa = df["epa"].mean() if "epa" in df.columns else 0
pass_df = df[df["play_type"] == "pass"] if "play_type" in df.columns else pd.DataFrame()
run_df = df[df["play_type"] == "run"] if "play_type" in df.columns else pd.DataFrame()
pass_epa = pass_df["epa"].mean() if not pass_df.empty else 0
run_epa = run_df["epa"].mean() if not run_df.empty else 0
pass_pct = len(pass_df) / max(len(df), 1) * 100
success_rate = df["success"].mean() * 100 if "success" in df.columns else 0

render_kpi_row([
    {"label": "Avg EPA/Play", "value": f"{avg_epa:+.3f}", "delta": f"{len(df):,} total plays", "delta_type": "positive" if avg_epa > 0 else "negative"},
    {"label": "Pass EPA/Play", "value": f"{pass_epa:+.3f}", "delta": f"{pass_pct:.0f}% of plays", "delta_type": "positive" if pass_epa > 0 else "negative"},
    {"label": "Run EPA/Play", "value": f"{run_epa:+.3f}", "delta": f"{100 - pass_pct:.0f}% of plays", "delta_type": "positive" if run_epa > 0 else "negative"},
    {"label": "Success Rate", "value": f"{success_rate:.1f}%", "delta": "Plays with EPA > 0", "delta_type": "positive" if success_rate > 45 else "neutral"},
])

st.markdown("<br>", unsafe_allow_html=True)

# ── EPA Distribution: Pass vs Run ─────────────────────────────────────────────
st.markdown("### EPA Distribution by Play Type")
col1, col2 = st.columns(2)

with col1:
    if "play_type" in df.columns and "epa" in df.columns:
        sample_size = min(5000, len(df))
        df_sample = df.sample(n=sample_size, random_state=42) if len(df) > sample_size else df
        df_sample = df_sample[df_sample["play_type"].isin(["pass", "run"])]

        fig_violin = go.Figure()
        for pt, color in [("pass", COLORS["primary"]), ("run", COLORS["secondary"])]:
            sub = df_sample[df_sample["play_type"] == pt]["epa"].clip(-5, 5)
            fig_violin.add_trace(go.Violin(
                y=sub, name=pt.title(), box_visible=True,
                meanline_visible=True, fillcolor=color + "55",
                line_color=color,
            ))
        apply_plotly_defaults(fig_violin, height=380, title="EPA Distribution: Pass vs Run")
        fig_violin.update_yaxes(title="EPA", range=[-5, 5])
        st.plotly_chart(fig_violin, use_container_width=True)

with col2:
    if "play_type" in df.columns and "epa" in df.columns and "quarter" in df.columns:
        q_epa = df.groupby(["quarter", "play_type"])["epa"].mean().reset_index()
        q_epa_clean = q_epa[q_epa["play_type"].isin(["pass", "run"])].copy()
        if not q_epa_clean.empty:
            fig_qbar = px.bar(
                q_epa_clean, x="quarter", y="epa", color="play_type",
                barmode="group",
                color_discrete_map={"pass": COLORS["primary"], "run": COLORS["secondary"]},
                labels={"epa": "Avg EPA/Play", "quarter": "Quarter", "play_type": "Play Type"},
            )
            apply_plotly_defaults(fig_qbar, height=380, title="EPA/Play by Quarter")
            fig_qbar.update_yaxes(title="Avg EPA")
            st.plotly_chart(fig_qbar, use_container_width=True)
        else:
            st.info("Quarter data not available.")
    else:
        # Fallback: EPA by down
        if "down" in df.columns and "epa" in df.columns:
            down_epa = df.groupby("down")["epa"].mean().reset_index()
            fig_down = px.bar(down_epa, x="down", y="epa",
                              color_discrete_sequence=[COLORS["primary"]])
            apply_plotly_defaults(fig_down, height=380, title="EPA by Down")
            st.plotly_chart(fig_down, use_container_width=True)

st.divider()

# ── Down × Distance Heatmap ───────────────────────────────────────────────────
st.markdown("### Down × Distance Success Rate Heatmap")

if "down" in df.columns and "distance_bucket" in df.columns and "success" in df.columns:
    heat_df = df.groupby(["down", "distance_bucket"])["success"].mean().reset_index()
    heat_pivot = heat_df.pivot(index="down", columns="distance_bucket", values="success")
    heat_pivot = heat_pivot.reindex(columns=["1-2", "3-5", "6-9", "10-14", "15+"])
    heat_pivot.index = [f"{'1st' if d == 1 else ('2nd' if d == 2 else ('3rd' if d == 3 else '4th'))}" for d in heat_pivot.index]

    z_vals = heat_pivot.values.tolist()
    text_vals = [[f"{v:.0%}" if not np.isnan(v) else "N/A" for v in row] for row in heat_pivot.values]

    fig_heat = go.Figure(go.Heatmap(
        z=z_vals,
        x=list(heat_pivot.columns),
        y=list(heat_pivot.index),
        text=text_vals,
        texttemplate="%{text}",
        colorscale="RdYlGn",
        zmin=0.2, zmax=0.7,
        showscale=True,
        colorbar=dict(title="Success %", tickformat=".0%"),
    ))
    apply_plotly_defaults(fig_heat, height=280, title="Success Rate: Down × Distance to 1st Down")
    fig_heat.update_xaxes(title="Distance to 1st Down")
    fig_heat.update_yaxes(title="Down")
    st.plotly_chart(fig_heat, use_container_width=True)

    # Insight
    if not heat_pivot.empty:
        best_cell = heat_df.loc[heat_df["success"].idxmax()]
        insight_box(
            f"Highest success rate ({best_cell['success']:.0%}) occurs on "
            f"<b>{'1st' if best_cell['down'] == 1 else ('2nd' if best_cell['down'] == 2 else ('3rd' if best_cell['down'] == 3 else '4th'))} "
            f"& {best_cell['distance_bucket']} yards to go</b>. "
            "Green cells indicate high-efficiency situations; red cells signal execution challenges.",
            "info",
        )
else:
    st.info("Down/distance data not available for heatmap.")

st.divider()

# ── Field Position Efficiency ─────────────────────────────────────────────────
st.markdown("### Field Position Efficiency")

col3, col4 = st.columns(2)

with col3:
    if "field_zone" in df.columns and "epa" in df.columns:
        zone_stats = df.groupby("field_zone").agg(
            avg_epa=("epa", "mean"),
            success_rate=("success", "mean"),
            play_count=("epa", "count"),
        ).reset_index()
        zone_order = ["Own 0-20", "Own 21-40", "Midfield", "Opp 21-40", "Opp 0-20"]
        zone_stats["field_zone"] = pd.Categorical(zone_stats["field_zone"], categories=zone_order, ordered=True)
        zone_stats = zone_stats.sort_values("field_zone")

        fig_zone = px.bar(
            zone_stats, x="field_zone", y="avg_epa",
            color="avg_epa",
            color_continuous_scale=[[0, COLORS["danger"]], [0.5, COLORS["warning"]], [1, COLORS["success"]]],
            text=zone_stats["avg_epa"].apply(lambda v: f"{v:+.3f}"),
        )
        apply_plotly_defaults(fig_zone, height=340, title="Avg EPA by Field Zone")
        fig_zone.update_xaxes(title="Field Zone")
        fig_zone.update_yaxes(title="Avg EPA/Play")
        fig_zone.update_traces(textposition="outside")
        fig_zone.update_coloraxes(showscale=False)
        st.plotly_chart(fig_zone, use_container_width=True)
    else:
        # yardline fallback
        if "yardline_100" in df.columns and "epa" in df.columns:
            df["yardline_bin"] = (df["yardline_100"] // 10) * 10
            yl_epa = df.groupby("yardline_bin")["epa"].mean().reset_index()
            fig_yl = px.line(yl_epa, x="yardline_bin", y="epa",
                             color_discrete_sequence=[COLORS["primary"]])
            apply_plotly_defaults(fig_yl, height=340, title="EPA by Yardline (yards to TD)")
            st.plotly_chart(fig_yl, use_container_width=True)

with col4:
    # Pass vs Run EPA by field zone
    if "field_zone" in df.columns and "play_type" in df.columns and "epa" in df.columns:
        zone_pt = df[df["play_type"].isin(["pass", "run"])].groupby(
            ["field_zone", "play_type"]
        )["epa"].mean().reset_index()
        zone_pt["field_zone"] = pd.Categorical(zone_pt["field_zone"], categories=zone_order, ordered=True)
        zone_pt = zone_pt.sort_values("field_zone")
        fig_zone_pt = px.bar(
            zone_pt, x="field_zone", y="epa", color="play_type", barmode="group",
            color_discrete_map={"pass": COLORS["primary"], "run": COLORS["secondary"]},
            labels={"epa": "Avg EPA", "field_zone": "Field Zone", "play_type": "Play Type"},
        )
        apply_plotly_defaults(fig_zone_pt, height=340, title="Pass vs Run EPA by Field Zone")
        st.plotly_chart(fig_zone_pt, use_container_width=True)
    else:
        st.markdown(
            f"""
            <div style="background:{COLORS['bg_card']};border-radius:10px;padding:24px;height:340px;
                        display:flex;align-items:center;justify-content:center;">
                <p style="color:{COLORS['text_muted']};text-align:center;">
                    Field zone breakdown requires play-by-play data with yardline information.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

st.divider()

# ── Play-Type Deep Dive ───────────────────────────────────────────────────────
st.markdown("### Play-Type Breakdown")

if "play_type" in df.columns and "epa" in df.columns:
    pt_col1, pt_col2, pt_col3 = st.columns(3)

    with pt_col1:
        # Volume donut
        vol = df.groupby("play_type").size().reset_index(name="plays")
        vol = vol[vol["play_type"].isin(["pass", "run"])]
        fig_vol = px.pie(vol, values="plays", names="play_type", hole=0.55,
                         color_discrete_map={"pass": COLORS["primary"], "run": COLORS["secondary"]})
        apply_plotly_defaults(fig_vol, height=300, title="Play Volume Split")
        st.plotly_chart(fig_vol, use_container_width=True)

    with pt_col2:
        # Success rate comparison
        sr_df = df[df["play_type"].isin(["pass", "run"])].groupby("play_type")["success"].mean().reset_index()
        sr_df["success_pct"] = sr_df["success"] * 100
        fig_sr = px.bar(sr_df, x="play_type", y="success_pct",
                        color_discrete_sequence=[COLORS["accent"]],
                        text=sr_df["success_pct"].apply(lambda v: f"{v:.1f}%"))
        apply_plotly_defaults(fig_sr, height=300, title="Success Rate by Type")
        fig_sr.update_traces(textposition="outside")
        fig_sr.update_yaxes(title="Success Rate (%)")
        st.plotly_chart(fig_sr, use_container_width=True)

    with pt_col3:
        # EPA distribution box
        box_df = df[df["play_type"].isin(["pass", "run"])][["play_type", "epa"]].copy()
        box_df["epa"] = box_df["epa"].clip(-5, 5)
        fig_box = px.box(box_df, x="play_type", y="epa",
                         color="play_type",
                         color_discrete_map={"pass": COLORS["primary"], "run": COLORS["secondary"]})
        apply_plotly_defaults(fig_box, height=300, title="EPA Distribution")
        fig_box.update_yaxes(title="EPA")
        st.plotly_chart(fig_box, use_container_width=True)

# ── Summary Insights ──────────────────────────────────────────────────────────
st.divider()
st.markdown("### Key Takeaways")
insight_col1, insight_col2 = st.columns(2)
with insight_col1:
    if pass_epa > run_epa:
        insight_box(
            f"<b>Passing outperforms rushing</b> by <b>{pass_epa - run_epa:+.3f} EPA/play</b> "
            f"({team_label}). This aligns with the modern NFL's shift toward pass-heavy offenses, "
            "where air yards generate higher expected value per play.",
            "success",
        )
    else:
        insight_box(
            f"<b>Rushing outperforms passing</b> by <b>{run_epa - pass_epa:+.3f} EPA/play</b> "
            f"({team_label}). A positive run EPA advantage often signals elite offensive line play "
            "or a top-tier running back.",
            "info",
        )
with insight_col2:
    if success_rate < 45:
        insight_box(
            f"Success rate of <b>{success_rate:.1f}%</b> is below the 45% threshold, "
            "indicating below-average offensive efficiency. Teams below 45% success rate "
            "typically rank in the bottom third of scoring offense.",
            "warning",
        )
    else:
        insight_box(
            f"Success rate of <b>{success_rate:.1f}%</b> exceeds the 45% efficiency baseline. "
            "Teams sustaining >47% success rate typically finish in the top 10 in scoring offense "
            "and have significantly higher playoff probabilities.",
            "success",
        )
