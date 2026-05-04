"""
Page 2 – Team Deep Dive
Detailed team analysis: Offense / Defense / Situational tabs.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

from shared.theme import apply_theme, render_kpi_row, insight_box, data_source_badge, apply_plotly_defaults, sidebar_branding, section_header
from shared.config import COLORS, CHART_PALETTE, SEASONS, DEFAULT_SEASON

st.set_page_config(
    page_title="Team Deep Dive | NFL Analytics",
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
sidebar_branding("Team Deep Dive")

teams_available = sorted(team_df["team"].unique().tolist()) if "team" in team_df.columns else []
if not teams_available:
    teams_available = ["KC", "BUF", "PHI", "SF", "DAL"]

selected_team = st.sidebar.selectbox("Select Team", teams_available,
                                      index=teams_available.index("KC") if "KC" in teams_available else 0)
season = st.sidebar.selectbox("Season", SEASONS[::-1], index=0)
st.sidebar.markdown("---")
data_source_badge(is_real)

# ── Filter data ────────────────────────────────────────────────────────────────
def get_team_season(df, team, s):
    mask = (df["team"] == team) & (df["season"] == s) if all(
        c in df.columns for c in ["team", "season"]) else pd.Series(True, index=df.index)
    return df[mask].copy()

team_season = get_team_season(team_df, selected_team, season)
team_pbp = pbp_df[(pbp_df["season"] == season) & (
    (pbp_df.get("posteam", pd.Series()) == selected_team) |
    (pbp_df.get("defteam", pd.Series()) == selected_team)
)].copy() if all(c in pbp_df.columns for c in ["season", "posteam"]) else pd.DataFrame()
off_pbp = team_pbp[team_pbp["posteam"] == selected_team].copy() if not team_pbp.empty else pd.DataFrame()
def_pbp = team_pbp[team_pbp["defteam"] == selected_team].copy() if not team_pbp.empty else pd.DataFrame()

from pipelines.data_loader import TEAM_NAMES
team_display_name = TEAM_NAMES.get(selected_team, selected_team)

# ── Team header ────────────────────────────────────────────────────────────────
wins = int(team_season["wins"].iloc[0]) if not team_season.empty and "wins" in team_season.columns else 0
losses = int(team_season["losses"].iloc[0]) if not team_season.empty and "losses" in team_season.columns else 0
ties = int(team_season["ties"].iloc[0]) if not team_season.empty and "ties" in team_season.columns else 0
conf = team_season["conference"].iloc[0] if not team_season.empty and "conference" in team_season.columns else "NFL"
div = team_season["division"].iloc[0] if not team_season.empty and "division" in team_season.columns else ""

record_str = f"{wins}-{losses}" if ties == 0 else f"{wins}-{losses}-{ties}"
col_h1, col_h2 = st.columns([3, 1])
col_h1.markdown(f"## {team_display_name} ({selected_team})")
col_h1.caption(f"{conf} • {div} • {season} Season Record: **{record_str}**")
col_h2.markdown("<br>", unsafe_allow_html=True)
data_source_badge(is_real)

st.markdown("---")

# ── KPIs ───────────────────────────────────────────────────────────────────────
pf_pg = float(team_season["pts_for_per_game"].iloc[0]) if not team_season.empty and "pts_for_per_game" in team_season.columns else 24.0
pa_pg = float(team_season["pts_against_per_game"].iloc[0]) if not team_season.empty and "pts_against_per_game" in team_season.columns else 24.0
off_epa = float(team_season["off_epa_per_play"].iloc[0]) if not team_season.empty and "off_epa_per_play" in team_season.columns else 0.0
def_epa = float(team_season["def_epa_per_play"].iloc[0]) if not team_season.empty and "def_epa_per_play" in team_season.columns else 0.0

render_kpi_row([
    {"label": "Points For / Game", "value": f"{pf_pg:.1f}",
     "delta": f"{pf_pg - 24.0:+.1f} vs league avg", "delta_type": "positive" if pf_pg > 24 else "negative"},
    {"label": "Points Against / Game", "value": f"{pa_pg:.1f}",
     "delta": f"{pa_pg - 24.0:+.1f} vs league avg", "delta_type": "positive" if pa_pg < 24 else "negative"},
    {"label": "Off EPA / Play", "value": f"{off_epa:+.3f}",
     "delta": "League avg: 0.000", "delta_type": "positive" if off_epa > 0 else "negative"},
    {"label": "Def EPA / Play", "value": f"{def_epa:+.3f}",
     "delta": "Lower = better defense", "delta_type": "positive" if def_epa < 0 else "negative"},
])

st.markdown("<br>", unsafe_allow_html=True)

# ── Tabs ───────────────────────────────────────────────────────────────────────
tab_off, tab_def, tab_sit = st.tabs(["Offense", "Defense", "Situational"])


# ── OFFENSE TAB ────────────────────────────────────────────────────────────────
with tab_off:
    st.markdown("### Offensive EPA Trend by Week")

    if not off_pbp.empty and "week" in off_pbp.columns and "epa" in off_pbp.columns:
        weekly_epa = off_pbp.groupby("week")["epa"].mean().reset_index()
        weekly_epa.columns = ["Week", "EPA per Play"]
        weekly_epa["Rolling Avg"] = weekly_epa["EPA per Play"].rolling(3, min_periods=1).mean()

        fig_epa_trend = go.Figure()
        fig_epa_trend.add_trace(go.Bar(
            x=weekly_epa["Week"], y=weekly_epa["EPA per Play"],
            name="EPA/Play",
            marker_color=[COLORS["success"] if v >= 0 else COLORS["danger"]
                          for v in weekly_epa["EPA per Play"]],
        ))
        fig_epa_trend.add_trace(go.Scatter(
            x=weekly_epa["Week"], y=weekly_epa["Rolling Avg"],
            name="3-Wk Rolling Avg",
            line=dict(color=COLORS["primary"], width=2.5),
            mode="lines",
        ))
        fig_epa_trend.add_hline(y=0, line_dash="dot",
                                 line_color="rgba(255,255,255,0.2)")
        fig_epa_trend = apply_plotly_defaults(fig_epa_trend, height=320)
        fig_epa_trend.update_layout(
            xaxis_title="Week",
            yaxis_title="EPA / Play",
            bargap=0.2,
        )
        st.plotly_chart(fig_epa_trend, use_container_width=True)
    else:
        # Fallback: synthetic weekly epa from team stats
        rng = np.random.default_rng(abs(hash(selected_team)) % 2**32)
        weeks = list(range(1, 19))
        base_epa = off_epa if off_epa != 0 else rng.normal(0.02, 0.03)
        epa_vals = rng.normal(base_epa, 0.08, len(weeks))
        fig_e = go.Figure()
        fig_e.add_trace(go.Bar(
            x=weeks, y=epa_vals,
            marker_color=[COLORS["success"] if v >= 0 else COLORS["danger"] for v in epa_vals],
        ))
        fig_e = apply_plotly_defaults(fig_e, height=320)
        st.plotly_chart(fig_e, use_container_width=True)

    col_a, col_b = st.columns(2, gap="medium")

    with col_a:
        st.markdown("### Pass / Run Split")
        if not off_pbp.empty and "pass_attempt" in off_pbp.columns:
            passes = int(off_pbp["pass_attempt"].sum())
            rushes = int(off_pbp["rush_attempt"].sum()) if "rush_attempt" in off_pbp.columns else len(off_pbp) - passes
        else:
            pr = float(team_season["pass_ratio"].iloc[0]) if not team_season.empty and "pass_ratio" in team_season.columns else 0.58
            passes = int(pr * 1000)
            rushes = 1000 - passes

        fig_donut = go.Figure(go.Pie(
            labels=["Pass", "Rush"],
            values=[passes, rushes],
            hole=0.55,
            marker_colors=[COLORS["primary"], COLORS["secondary"]],
            textinfo="label+percent",
            textfont=dict(size=13),
        ))
        fig_donut = apply_plotly_defaults(fig_donut, height=300)
        fig_donut.update_layout(showlegend=False)
        st.plotly_chart(fig_donut, use_container_width=True)

    with col_b:
        st.markdown("### EPA by Down")
        if not off_pbp.empty and "down" in off_pbp.columns and "epa" in off_pbp.columns:
            down_epa = off_pbp.groupby("down")["epa"].mean().reset_index()
            down_epa.columns = ["Down", "EPA per Play"]
            down_epa["Down"] = down_epa["Down"].astype(int)
        else:
            rng2 = np.random.default_rng(42)
            down_epa = pd.DataFrame({
                "Down": [1, 2, 3, 4],
                "EPA per Play": rng2.normal([0.08, 0.02, -0.05, -0.15], 0.03),
            })

        fig_down = px.bar(
            down_epa, x="Down", y="EPA per Play",
            color="EPA per Play",
            color_continuous_scale=["#FC8181", "#ECC94B", "#48BB78"],
            color_continuous_midpoint=0,
            height=300,
        )
        fig_down = apply_plotly_defaults(fig_down, height=300)
        fig_down.update_coloraxes(showscale=False)
        fig_down.update_layout(xaxis_title="Down", yaxis_title="EPA / Play")
        st.plotly_chart(fig_down, use_container_width=True)


# ── DEFENSE TAB ────────────────────────────────────────────────────────────────
with tab_def:
    st.markdown("### Defensive EPA Allowed by Week")

    if not def_pbp.empty and "week" in def_pbp.columns and "epa" in def_pbp.columns:
        def_weekly = def_pbp.groupby("week")["epa"].mean().reset_index()
        def_weekly.columns = ["Week", "EPA Allowed"]
        def_weekly["Rolling"] = def_weekly["EPA Allowed"].rolling(3, min_periods=1).mean()
    else:
        rng3 = np.random.default_rng(abs(hash(selected_team + "def")) % 2**32)
        weeks = list(range(1, 19))
        def_weekly = pd.DataFrame({
            "Week": weeks,
            "EPA Allowed": rng3.normal(def_epa, 0.08, len(weeks)),
        })
        def_weekly["Rolling"] = def_weekly["EPA Allowed"].rolling(3, min_periods=1).mean()

    fig_def = go.Figure()
    fig_def.add_trace(go.Bar(
        x=def_weekly["Week"], y=def_weekly["EPA Allowed"],
        name="EPA Allowed",
        marker_color=[COLORS["danger"] if v >= 0 else COLORS["success"]
                      for v in def_weekly["EPA Allowed"]],
    ))
    fig_def.add_trace(go.Scatter(
        x=def_weekly["Week"], y=def_weekly["Rolling"],
        name="3-Wk Rolling",
        line=dict(color=COLORS["warning"], width=2.5),
    ))
    fig_def.add_hline(y=0, line_dash="dot", line_color="rgba(255,255,255,0.2)")
    fig_def = apply_plotly_defaults(fig_def, height=320)
    fig_def.update_layout(xaxis_title="Week", yaxis_title="EPA Allowed / Play")
    st.plotly_chart(fig_def, use_container_width=True)

    col_c, col_d = st.columns(2, gap="medium")

    with col_c:
        st.markdown("### Yards Allowed by Play Type")
        if not def_pbp.empty and "play_type" in def_pbp.columns and "yards_gained" in def_pbp.columns:
            yds_type = def_pbp.groupby("play_type")["yards_gained"].mean().reset_index()
        else:
            yds_type = pd.DataFrame({
                "play_type": ["pass", "run"],
                "yards_gained": [7.2, 4.1],
            })
        fig_yds = px.bar(
            yds_type, x="play_type", y="yards_gained",
            color="play_type",
            color_discrete_sequence=[COLORS["primary"], COLORS["secondary"]],
            labels={"play_type": "Play Type", "yards_gained": "Avg Yards Allowed"},
            height=300,
        )
        fig_yds = apply_plotly_defaults(fig_yds, height=300)
        fig_yds.update_layout(showlegend=False)
        st.plotly_chart(fig_yds, use_container_width=True)

    with col_d:
        st.markdown("### Sack Rate & Turnover Rate")
        sack_rate = 0.0
        to_rate = 0.0
        if not def_pbp.empty:
            if "sack" in def_pbp.columns and "pass_attempt" in def_pbp.columns:
                pa = int(def_pbp["pass_attempt"].sum())
                sack_rate = def_pbp["sack"].sum() / pa if pa > 0 else 0.0
            if "interception" in def_pbp.columns:
                to_rate = (def_pbp["interception"].sum() + def_pbp.get("fumble", pd.Series(0)).sum()) / len(def_pbp)
        else:
            sack_rate = float(team_season.get("sacks_for", pd.Series(40)).iloc[0] / 550) if not team_season.empty else 0.07
            to_rate = 0.045

        fig_rates = go.Figure(go.Bar(
            x=["Sack Rate", "Turnover Rate"],
            y=[sack_rate, to_rate],
            marker_color=[COLORS["danger"], COLORS["warning"]],
            text=[f"{sack_rate:.1%}", f"{to_rate:.1%}"],
            textposition="outside",
            textfont=dict(color="#F4F4F4"),
        ))
        fig_rates = apply_plotly_defaults(fig_rates, height=300)
        fig_rates.update_layout(yaxis_tickformat=".0%", yaxis_title="Rate")
        st.plotly_chart(fig_rates, use_container_width=True)


# ── SITUATIONAL TAB ────────────────────────────────────────────────────────────
with tab_sit:
    col_e, col_f = st.columns(2, gap="medium")

    with col_e:
        st.markdown("### 3rd Down & Red Zone Efficiency")
        third_pct = float(team_season["third_down_pct"].iloc[0]) if not team_season.empty and "third_down_pct" in team_season.columns else 0.41
        rz_pct = float(team_season["red_zone_td_pct"].iloc[0]) if not team_season.empty and "red_zone_td_pct" in team_season.columns else 0.58

        fig_sit = go.Figure()
        fig_sit.add_trace(go.Bar(
            name="This Team",
            x=["3rd Down %", "Red Zone TD %"],
            y=[third_pct, rz_pct],
            marker_color=COLORS["primary"],
            text=[f"{third_pct:.1%}", f"{rz_pct:.1%}"],
            textposition="outside",
            textfont=dict(color="#F4F4F4"),
        ))
        fig_sit.add_trace(go.Bar(
            name="League Avg",
            x=["3rd Down %", "Red Zone TD %"],
            y=[0.41, 0.58],
            marker_color=COLORS["text_muted"],
            text=["41.0%", "58.0%"],
            textposition="outside",
            textfont=dict(color="#F4F4F4"),
        ))
        fig_sit = apply_plotly_defaults(fig_sit, height=320)
        fig_sit.update_layout(
            barmode="group",
            yaxis_tickformat=".0%",
            bargap=0.25,
        )
        st.plotly_chart(fig_sit, use_container_width=True)

    with col_f:
        st.markdown("### Score Differential by Quarter")
        if not off_pbp.empty and "quarter" in off_pbp.columns and "score_differential" in off_pbp.columns:
            q_diff = off_pbp.groupby("quarter", observed=True)["score_differential"].mean().reset_index()
            q_diff.columns = ["Quarter", "Avg Score Diff"]
            q_diff = q_diff.sort_values("Quarter")
        else:
            rng4 = np.random.default_rng(abs(hash(selected_team)) % 2**32)
            q_diff = pd.DataFrame({
                "Quarter": ["Q1", "Q2", "Q3", "Q4"],
                "Avg Score Diff": rng4.normal((wins - losses) * 0.5, 3, 4),
            })

        fig_q = px.bar(
            q_diff, x="Quarter", y="Avg Score Diff",
            color="Avg Score Diff",
            color_continuous_scale=["#FC8181", "#ECC94B", "#48BB78"],
            color_continuous_midpoint=0,
            height=320,
            labels={"Avg Score Diff": "Avg Score Differential"},
        )
        fig_q.add_hline(y=0, line_dash="dot", line_color="rgba(255,255,255,0.3)")
        fig_q = apply_plotly_defaults(fig_q, height=320)
        fig_q.update_coloraxes(showscale=False)
        st.plotly_chart(fig_q, use_container_width=True)

    # ── Season-over-season comparison ────────────────────────────────────────
    st.markdown("### Season-over-Season Comparison")

    sos_data = []
    for s in SEASONS:
        row = team_df[(team_df["team"] == selected_team) & (team_df["season"] == s)] if all(
            c in team_df.columns for c in ["team", "season"]) else pd.DataFrame()
        if not row.empty:
            sos_data.append({
                "Season": s,
                "Wins": int(row["wins"].iloc[0]) if "wins" in row.columns else 0,
                "Off EPA": float(row["off_epa_per_play"].iloc[0]) if "off_epa_per_play" in row.columns else 0,
                "Def EPA": float(row["def_epa_per_play"].iloc[0]) if "def_epa_per_play" in row.columns else 0,
                "PF/G": float(row["pts_for_per_game"].iloc[0]) if "pts_for_per_game" in row.columns else 24,
                "PA/G": float(row["pts_against_per_game"].iloc[0]) if "pts_against_per_game" in row.columns else 24,
            })

    if sos_data:
        sos_df = pd.DataFrame(sos_data)
        fig_sos = go.Figure()
        fig_sos.add_trace(go.Scatter(
            x=sos_df["Season"], y=sos_df["Wins"],
            name="Wins", mode="lines+markers",
            line=dict(color=COLORS["primary"], width=2.5),
            marker=dict(size=8),
            yaxis="y1",
        ))
        fig_sos.add_trace(go.Scatter(
            x=sos_df["Season"], y=sos_df["Off EPA"],
            name="Off EPA/Play", mode="lines+markers",
            line=dict(color=COLORS["success"], width=2, dash="dot"),
            marker=dict(size=6),
            yaxis="y2",
        ))
        fig_sos.add_trace(go.Scatter(
            x=sos_df["Season"], y=sos_df["Def EPA"],
            name="Def EPA/Play", mode="lines+markers",
            line=dict(color=COLORS["danger"], width=2, dash="dot"),
            marker=dict(size=6),
            yaxis="y2",
        ))
        fig_sos.update_layout(
            yaxis=dict(title="Wins", side="left"),
            yaxis2=dict(title="EPA / Play", side="right", overlaying="y"),
            xaxis=dict(title="Season", tickvals=SEASONS),
        )
        fig_sos = apply_plotly_defaults(fig_sos, height=350)
        st.plotly_chart(fig_sos, use_container_width=True)
    else:
        insight_box("Multi-season data unavailable for comparison.", "warning")
