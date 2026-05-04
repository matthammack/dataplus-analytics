"""
Page 1 – League Dashboard
Season-level overview: standings, EPA scatter, KPIs.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

from shared.theme import apply_theme, render_kpi_row, insight_box, data_source_badge, apply_plotly_defaults, sidebar_branding
from shared.config import COLORS, CHART_PALETTE, SEASONS, DEFAULT_SEASON

st.set_page_config(
    page_title="League Dashboard | NFL Analytics",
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


pbp_df, weekly_df, team_df, is_real = load_data()

# ── Sidebar ────────────────────────────────────────────────────────────────────
sidebar_branding("League Dashboard")
season = st.sidebar.selectbox("Season", SEASONS[::-1], index=0)
st.sidebar.markdown("---")
data_source_badge(is_real)

# ── Filter to season ───────────────────────────────────────────────────────────
season_team = team_df[team_df["season"] == season].copy() if "season" in team_df.columns else team_df.copy()
season_pbp = pbp_df[pbp_df["season"] == season].copy() if "season" in pbp_df.columns else pbp_df.copy()
season_weekly = weekly_df[weekly_df["season"] == season].copy() if "season" in weekly_df.columns else weekly_df.copy()

# ── KPIs ───────────────────────────────────────────────────────────────────────
st.markdown("## League Overview")
st.caption(f"Season {season} • All 32 Teams")

# Compute KPIs
pts_game = season_team["pts_for_per_game"].mean() if "pts_for_per_game" in season_team.columns else 24.0
total_tds = season_pbp["touchdown"].sum() if "touchdown" in season_pbp.columns else 1200
avg_top = season_team["time_of_possession_avg"].mean() if "time_of_possession_avg" in season_team.columns else 30.0
qb_season = season_weekly[season_weekly["position"] == "QB"] if "position" in season_weekly.columns else pd.DataFrame()
avg_rating = qb_season["passer_rating"].mean() if not qb_season.empty and "passer_rating" in qb_season.columns else 93.0

# Prior season for delta
prior_season_team = team_df[team_df["season"] == (season - 1)] if "season" in team_df.columns else pd.DataFrame()
prior_pts = prior_season_team["pts_for_per_game"].mean() if not prior_season_team.empty else pts_game
delta_pts = pts_game - prior_pts
delta_sign = "+" if delta_pts >= 0 else ""

render_kpi_row([
    {
        "label": "League Avg Points / Game",
        "value": f"{pts_game:.1f}",
        "delta": f"{delta_sign}{delta_pts:.1f} vs {season-1}",
        "delta_type": "positive" if delta_pts >= 0 else "negative",
    },
    {
        "label": "Total Touchdowns",
        "value": f"{int(total_tds):,}",
        "delta": "",
        "delta_type": "neutral",
    },
    {
        "label": "Avg Time of Possession (min)",
        "value": f"{avg_top:.1f}",
        "delta": "",
        "delta_type": "neutral",
    },
    {
        "label": "Avg Passer Rating",
        "value": f"{avg_rating:.1f}",
        "delta": "",
        "delta_type": "neutral",
    },
])

st.markdown("<br>", unsafe_allow_html=True)

# ── Row 1: Team Wins Bar + EPA Scatter ─────────────────────────────────────────
col_left, col_right = st.columns([1, 1], gap="medium")

with col_left:
    st.markdown("### Team Wins Ranked")

    if not season_team.empty and "wins" in season_team.columns:
        plot_df = season_team.copy()
        if "team" not in plot_df.columns and "team_abbr" in plot_df.columns:
            plot_df = plot_df.rename(columns={"team_abbr": "team"})

        plot_df = plot_df.sort_values("wins", ascending=True)

        conf_col = "conference" if "conference" in plot_df.columns else None
        color_discrete = {}
        if conf_col:
            color_discrete = {
                "AFC": COLORS["afc"],
                "NFC": COLORS["nfc"],
            }

        fig_wins = px.bar(
            plot_df,
            x="wins",
            y="team",
            orientation="h",
            color=conf_col if conf_col else None,
            color_discrete_map=color_discrete if conf_col else None,
            labels={"wins": "Wins", "team": "Team", "conference": "Conference"},
            height=520,
        )
        fig_wins = apply_plotly_defaults(fig_wins, height=520)
        fig_wins.update_traces(marker_line_width=0)
        fig_wins.update_layout(
            yaxis_tickfont_size=10,
            bargap=0.25,
            showlegend=True,
        )
        st.plotly_chart(fig_wins, use_container_width=True)
    else:
        st.info("Team wins data not available for this season.")

with col_right:
    st.markdown("### Offensive vs Defensive EPA")

    epa_cols = ["off_epa_per_play", "def_epa_per_play"]
    has_epa = all(c in season_team.columns for c in epa_cols)

    if has_epa and not season_team.empty:
        epa_df = season_team.copy()
        team_col = "team" if "team" in epa_df.columns else None

        hover_data = {}
        if "wins" in epa_df.columns:
            hover_data["wins"] = True
        if "conference" in epa_df.columns:
            hover_data["conference"] = True

        fig_epa = px.scatter(
            epa_df,
            x="off_epa_per_play",
            y="def_epa_per_play",
            size="wins" if "wins" in epa_df.columns else None,
            size_max=22,
            color="conference" if "conference" in epa_df.columns else None,
            color_discrete_map={"AFC": COLORS["afc"], "NFC": COLORS["nfc"]},
            text=team_col,
            hover_data=hover_data,
            labels={
                "off_epa_per_play": "Offensive EPA / Play",
                "def_epa_per_play": "Defensive EPA / Play",
                "wins": "Wins",
            },
            height=520,
        )
        fig_epa.update_traces(
            textposition="top center",
            textfont=dict(size=9, color="#F4F4F4"),
            marker_line_width=0.5,
            marker_line_color="rgba(255,255,255,0.3)",
        )
        # Quadrant reference lines
        fig_epa.add_hline(y=0, line_dash="dot",
                          line_color="rgba(255,255,255,0.2)", line_width=1)
        fig_epa.add_vline(x=0, line_dash="dot",
                          line_color="rgba(255,255,255,0.2)", line_width=1)

        fig_epa = apply_plotly_defaults(fig_epa, height=520)
        fig_epa.update_layout(
            annotations=[
                dict(x=0.01, y=0.99, xref="paper", yref="paper",
                     text="Good Off / Good Def", showarrow=False,
                     font=dict(size=9, color=COLORS["text_muted"])),
                dict(x=0.99, y=0.01, xref="paper", yref="paper",
                     text="Bad Off / Bad Def", showarrow=False,
                     font=dict(size=9, color=COLORS["text_muted"]),
                     xanchor="right"),
            ]
        )
        st.plotly_chart(fig_epa, use_container_width=True)
    else:
        insight_box("EPA data not available — upgrade to full PBP dataset.", "warning")

# ── Standings Table ────────────────────────────────────────────────────────────
st.markdown("### Full Standings")

if not season_team.empty:
    table_cols = ["team", "team_name", "conference", "division",
                  "wins", "losses", "ties", "win_pct",
                  "points_for", "points_against", "point_differential"]
    avail_cols = [c for c in table_cols if c in season_team.columns]
    standings_df = season_team[avail_cols].copy()

    # Sort by wins then point_differential
    sort_cols = [c for c in ["wins", "point_differential"] if c in standings_df.columns]
    if sort_cols:
        standings_df = standings_df.sort_values(sort_cols, ascending=[False, False])

    # Rename for display
    rename_map = {
        "team": "Abbr", "team_name": "Team", "conference": "Conf",
        "division": "Division", "wins": "W", "losses": "L", "ties": "T",
        "win_pct": "Win%", "points_for": "PF", "points_against": "PA",
        "point_differential": "Diff",
    }
    standings_df = standings_df.rename(columns={k: v for k, v in rename_map.items() if k in standings_df.columns})

    # Style dataframe
    def color_diff(val):
        if isinstance(val, (int, float)):
            color = "#48BB78" if val > 0 else "#FC8181" if val < 0 else "#A0AEC0"
            return f"color: {color}"
        return ""

    styled = standings_df.style.applymap(color_diff, subset=["Diff"] if "Diff" in standings_df.columns else [])

    st.dataframe(
        styled,
        use_container_width=True,
        height=420,
    )

    st.markdown("<br>", unsafe_allow_html=True)
    data_source_badge(is_real)
else:
    st.warning("No team data available for the selected season.")
