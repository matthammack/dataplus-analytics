"""
Page 3 – Player Performance
Scatter, clustering (PCA), rankings table, and individual player trends.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.decomposition import PCA

from shared.theme import apply_theme, render_kpi_row, insight_box, data_source_badge, apply_plotly_defaults, sidebar_branding
from shared.config import COLORS, CHART_PALETTE, SEASONS, DEFAULT_SEASON, POSITIONS

st.set_page_config(
    page_title="Player Performance | NFL Analytics",
    page_icon="🏈",
    layout="wide",
    initial_sidebar_state="expanded",
)
apply_theme()


@st.cache_data(ttl=3600)
def load_data():
    from pipelines.data_loader import load_nfl_data
    pbp, weekly, team, is_real = load_nfl_data()
    return pbp, weekly, team, is_real


@st.cache_data
def get_clustered_players(weekly_df_hash, position, season):
    from pipelines.data_loader import load_nfl_data
    _, weekly, _, _ = load_nfl_data()
    from models.player_clustering import cluster_players
    clustered_df, cluster_names, cluster_descs = cluster_players(weekly, position, n_clusters=4, season=season)
    return clustered_df, cluster_names, cluster_descs


pbp_df, weekly_df, team_df, is_real = load_data()

# ── Sidebar ────────────────────────────────────────────────────────────────────
sidebar_branding("Player Performance")
position = st.sidebar.selectbox("Position", POSITIONS)
season = st.sidebar.selectbox("Season", SEASONS[::-1], index=0)
st.sidebar.markdown("---")
data_source_badge(is_real)

# ── Filter data ────────────────────────────────────────────────────────────────
pos_season_df = weekly_df[
    (weekly_df["position"] == position) & (weekly_df["season"] == season)
].copy() if all(c in weekly_df.columns for c in ["position", "season"]) else pd.DataFrame()

if pos_season_df.empty:
    st.warning(f"No {position} data found for {season}.")
    st.stop()

st.markdown(f"## {position} Performance — {season}")
st.caption(f"{len(pos_season_df)} qualified players")

# ── Stat axis options by position ──────────────────────────────────────────────
STAT_OPTIONS = {
    "QB": {
        "Passer Rating": "passer_rating",
        "Passing Yards": "passing_yards",
        "TDs": "passing_tds",
        "INTs": "interceptions",
        "Yards / Attempt": "yards_per_attempt",
        "Completion %": "completion_pct",
        "TD/INT Ratio": "td_int_ratio",
        "Rushing Yards": "rushing_yards",
    },
    "RB": {
        "Rushing Yards": "rushing_yards",
        "Yards / Carry": "yards_per_carry",
        "Rushing TDs": "rushing_tds",
        "Receiving Yards": "receiving_yards",
        "Receptions": "receptions",
        "Targets": "targets",
        "TD Rate (Rush)": "td_rate_rush",
    },
    "WR": {
        "Receiving Yards": "receiving_yards",
        "Receptions": "receptions",
        "Targets": "targets",
        "Yards / Reception": "yards_per_reception",
        "Catch Rate": "catch_rate",
        "Receiving TDs": "receiving_tds",
        "TD Rate": "td_rate_rec",
    },
    "TE": {
        "Receiving Yards": "receiving_yards",
        "Receptions": "receptions",
        "Targets": "targets",
        "Yards / Reception": "yards_per_reception",
        "Catch Rate": "catch_rate",
        "Receiving TDs": "receiving_tds",
    },
}

stat_opts = STAT_OPTIONS.get(position, STAT_OPTIONS["WR"])
avail_stats = {k: v for k, v in stat_opts.items() if v in pos_season_df.columns}

if len(avail_stats) < 2:
    insight_box("Insufficient stat columns available for scatter plot.", "warning")
    avail_stats = {"Stat A": pos_season_df.columns[0], "Stat B": pos_season_df.columns[1]}

stat_labels = list(avail_stats.keys())
stat_cols = list(avail_stats.values())

col_x, col_y = st.columns(2)
x_stat_label = col_x.selectbox("X Axis", stat_labels, index=0)
y_stat_label = col_y.selectbox("Y Axis", stat_labels, index=min(1, len(stat_labels) - 1))
x_col = avail_stats[x_stat_label]
y_col = avail_stats[y_stat_label]

# ── Scatter: top 20 annotated ──────────────────────────────────────────────────
st.markdown(f"### {x_stat_label} vs {y_stat_label}")

scatter_df = pos_season_df.dropna(subset=[x_col, y_col]).copy()
if "games" in scatter_df.columns:
    scatter_df = scatter_df[scatter_df["games"] >= 4]

if not scatter_df.empty:
    # Sort by average of both axes, take top 50 for plotting
    norm_x = (scatter_df[x_col] - scatter_df[x_col].min()) / (scatter_df[x_col].max() - scatter_df[x_col].min() + 1e-9)
    norm_y = (scatter_df[y_col] - scatter_df[y_col].min()) / (scatter_df[y_col].max() - scatter_df[y_col].min() + 1e-9)
    scatter_df["_rank_score"] = norm_x + norm_y
    top50 = scatter_df.nlargest(50, "_rank_score")
    top20_names = top50.nlargest(20, "_rank_score")["player_name"].tolist() if "player_name" in top50.columns else []

    fig_scatter = px.scatter(
        top50,
        x=x_col, y=y_col,
        text="player_name" if "player_name" in top50.columns else None,
        color="team" if "team" in top50.columns else None,
        size="games" if "games" in top50.columns else None,
        size_max=14,
        hover_data={c: True for c in ["player_name", "team", "games"] if c in top50.columns},
        labels={x_col: x_stat_label, y_col: y_stat_label},
        color_discrete_sequence=CHART_PALETTE,
        height=480,
    )
    # Only annotate top 20
    for trace in fig_scatter.data:
        if hasattr(trace, "text") and trace.text is not None:
            new_text = [
                name if name in top20_names else ""
                for name in (trace.text if isinstance(trace.text, (list, np.ndarray)) else [trace.text])
            ]
            trace.update(text=new_text)
    fig_scatter.update_traces(
        textposition="top center",
        textfont=dict(size=9, color="#F4F4F4"),
        marker_line_width=0.5,
        marker_line_color="rgba(255,255,255,0.3)",
    )
    fig_scatter = apply_plotly_defaults(fig_scatter, height=480)
    fig_scatter.update_layout(showlegend=False)
    st.plotly_chart(fig_scatter, use_container_width=True)
else:
    insight_box("Not enough data to render scatter plot.", "warning")

# ── Clustering Visualization ───────────────────────────────────────────────────
st.markdown("### Player Clusters (PCA 2D)")
insight_box(
    "Players are grouped by performance profile using K-Means clustering on position-specific features. "
    "Dimensions are reduced to 2D via PCA for visualization."
)

try:
    clustered_df, cluster_names, cluster_descs = get_clustered_players(
        id(weekly_df), position, season
    )
    if clustered_df.empty or "pca_x" not in clustered_df.columns:
        raise ValueError("Empty cluster result")
except Exception:
    clustered_df = pd.DataFrame()
    cluster_names = {}
    cluster_descs = {}

if not clustered_df.empty:
    fig_cluster = px.scatter(
        clustered_df,
        x="pca_x", y="pca_y",
        color="cluster_name" if "cluster_name" in clustered_df.columns else "cluster",
        text="player_name" if "player_name" in clustered_df.columns else None,
        hover_data={c: True for c in ["player_name", "team", "cluster_name"]
                    if c in clustered_df.columns},
        color_discrete_sequence=CHART_PALETTE,
        labels={"pca_x": "PCA Component 1", "pca_y": "PCA Component 2",
                "cluster_name": "Cluster"},
        height=480,
    )
    # Annotate only top players per cluster (highest abs pca_x)
    if "player_name" in clustered_df.columns:
        top_per_cluster = (
            clustered_df.groupby("cluster")
            .apply(lambda g: g.nlargest(3, "pca_x"))
            .reset_index(drop=True)
        )
        top_names_set = set(top_per_cluster["player_name"].tolist())
        for trace in fig_cluster.data:
            if hasattr(trace, "text") and trace.text is not None:
                new_text = [
                    name if name in top_names_set else ""
                    for name in (trace.text if isinstance(trace.text, (list, np.ndarray)) else [trace.text])
                ]
                trace.update(text=new_text)
    fig_cluster.update_traces(
        textposition="top center",
        textfont=dict(size=8, color="#F4F4F4"),
        marker=dict(size=8, line=dict(width=0.5, color="rgba(255,255,255,0.2)")),
    )
    fig_cluster = apply_plotly_defaults(fig_cluster, height=480)
    st.plotly_chart(fig_cluster, use_container_width=True)

    # Cluster legend / description cards
    if cluster_names and cluster_descs:
        st.markdown("#### Cluster Profiles")
        desc_cols = st.columns(len(cluster_names))
        for i, (cid, cname) in enumerate(cluster_names.items()):
            desc = cluster_descs.get(cid, "")
            desc_cols[i % len(desc_cols)].markdown(
                f"**{cname}**\n\n{desc}",
            )
else:
    insight_box("Clustering unavailable — not enough qualifying players.", "warning")

# ── Top 10 Rankings Table ──────────────────────────────────────────────────────
st.markdown(f"### Top 10 {position}s — {season}")

sort_stat_label = st.selectbox("Sort by", stat_labels, index=0, key="sort_stat")
sort_col = avail_stats[sort_stat_label]

if not pos_season_df.empty and sort_col in pos_season_df.columns:
    display_cols = (["player_name", "team"] if all(c in pos_season_df.columns for c in ["player_name", "team"])
                    else list(pos_season_df.columns[:2]))
    stat_display_cols = [c for c in stat_cols if c in pos_season_df.columns]
    display_cols = display_cols + [c for c in stat_display_cols if c not in display_cols]

    top10 = (
        pos_season_df.dropna(subset=[sort_col])
        .sort_values(sort_col, ascending=False)
        .head(10)
    )[display_cols]

    # Rename columns for display
    top10 = top10.copy()
    top10.columns = [c.replace("_", " ").title() for c in top10.columns]
    top10.insert(0, "Rank", range(1, len(top10) + 1))

    st.dataframe(top10, use_container_width=True, hide_index=True)

# ── Individual Player Trend ────────────────────────────────────────────────────
st.markdown("### Player Weekly Trend")

# Need weekly (non-aggregated) data — load raw
@st.cache_data(ttl=3600)
def load_raw_weekly():
    from pipelines.data_loader import load_nfl_data, _generate_synthetic_weekly, SEASONS
    import numpy as np
    try:
        import nfl_data_py as nfl
        w = nfl.import_weekly_data(SEASONS)
        if w is None or len(w) == 0:
            raise ValueError("empty")
        if "player_display_name" in w.columns and "player_name" not in w.columns:
            w = w.rename(columns={"player_display_name": "player_name"})
        return w
    except Exception:
        rng = np.random.default_rng(42)
        return _generate_synthetic_weekly(SEASONS, rng)


raw_weekly = load_raw_weekly()

if "position" in raw_weekly.columns and "season" in raw_weekly.columns:
    trend_players = sorted(
        raw_weekly[(raw_weekly["position"] == position) & (raw_weekly["season"] == season)]["player_name"].unique().tolist()
    ) if "player_name" in raw_weekly.columns else []
else:
    trend_players = sorted(pos_season_df["player_name"].unique().tolist()) if "player_name" in pos_season_df.columns else []

if trend_players:
    selected_player = st.selectbox("Select Player", trend_players, key="trend_player")

    player_weekly = raw_weekly[
        (raw_weekly["player_name"] == selected_player) &
        (raw_weekly["season"] == season)
    ].sort_values("week") if all(c in raw_weekly.columns for c in ["player_name", "season", "week"]) else pd.DataFrame()

    # Choose trend stat based on position
    trend_stat_map = {
        "QB": "passing_yards",
        "RB": "rushing_yards",
        "WR": "receiving_yards",
        "TE": "receiving_yards",
    }
    trend_stat = trend_stat_map.get(position, "receiving_yards")
    if trend_stat not in player_weekly.columns and not player_weekly.empty:
        trend_stat = player_weekly.select_dtypes("number").columns[0]

    if not player_weekly.empty and trend_stat in player_weekly.columns:
        rolling_avg = player_weekly[trend_stat].rolling(3, min_periods=1).mean()
        season_avg = player_weekly[trend_stat].mean()

        fig_trend = go.Figure()
        fig_trend.add_trace(go.Bar(
            x=player_weekly["week"],
            y=player_weekly[trend_stat],
            name=trend_stat.replace("_", " ").title(),
            marker_color=COLORS["primary"],
        ))
        fig_trend.add_trace(go.Scatter(
            x=player_weekly["week"],
            y=rolling_avg,
            name="3-Wk Rolling Avg",
            line=dict(color=COLORS["secondary"], width=2.5),
        ))
        fig_trend.add_hline(y=season_avg, line_dash="dash",
                             line_color=COLORS["warning"], line_width=1,
                             annotation_text=f"Season avg: {season_avg:.1f}",
                             annotation_position="bottom right")
        fig_trend = apply_plotly_defaults(fig_trend, height=340,
                                           title=f"{selected_player} – Weekly {trend_stat.replace('_',' ').title()}")
        fig_trend.update_layout(xaxis_title="Week",
                                 yaxis_title=trend_stat.replace("_", " ").title())
        st.plotly_chart(fig_trend, use_container_width=True)
    else:
        insight_box(f"Weekly data not available for {selected_player}.", "warning")
else:
    insight_box("No players found for the selected position and season.", "warning")

st.markdown("<br>", unsafe_allow_html=True)
data_source_badge(is_real)
