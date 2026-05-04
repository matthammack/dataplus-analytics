"""
NFL Analytics — Main Entry Point
Run with:  streamlit run app.py
"""

import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).parent))

from shared.theme import apply_theme, render_kpi_row, sidebar_branding, data_source_badge
from shared.config import COLORS, SEASONS, DEFAULT_SEASON

st.set_page_config(
    page_title="NFL Analytics",
    page_icon="🏈",
    layout="wide",
    initial_sidebar_state="expanded",
)

apply_theme()

# ── Sidebar ───────────────────────────────────────────────────────────────────
sidebar_branding("Advanced Performance Intelligence")

with st.sidebar:
    st.markdown("#### Navigation")
    st.markdown(
        f"""
        <div style="color:{COLORS['text_secondary']}; font-size:0.88rem; line-height:2.0;">
        <b style="color:{COLORS['primary']};">01</b> League Dashboard<br>
        <b style="color:{COLORS['primary']};">02</b> Team Deep Dive<br>
        <b style="color:{COLORS['primary']};">03</b> Player Performance<br>
        <b style="color:{COLORS['primary']};">04</b> Win Probability<br>
        <b style="color:{COLORS['primary']};">05</b> Play Analysis
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.divider()
    try:
        from pipelines.data_loader import load_nfl_data
        _, _, team_df, is_real = load_nfl_data([DEFAULT_SEASON])
        data_source_badge(is_real)
        if not team_df.empty:
            st.markdown(
                f"<p style='color:{COLORS['text_muted']};font-size:0.8rem;margin-top:6px;'>"
                f"{len(team_df)} team-seasons loaded</p>",
                unsafe_allow_html=True,
            )
    except Exception:
        pass
    st.divider()
    st.markdown(
        f"<p style='color:{COLORS['text_muted']};font-size:0.75rem;'>"
        "Built with Streamlit · XGBoost · nfl-data-py<br>"
        "Portfolio Project — Matt Hammack"
        "</p>",
        unsafe_allow_html=True,
    )

# ── Hero ──────────────────────────────────────────────────────────────────────
st.markdown(
    f"""
    <div style="
        background: linear-gradient(135deg, #0D1B2A 0%, #0E1117 60%, #112233 100%);
        border: 1px solid rgba(0,212,255,0.18);
        border-radius: 16px;
        padding: 40px 48px;
        margin-bottom: 32px;
        position: relative;
        overflow: hidden;
    ">
        <div style="
            position:absolute; top:0; left:0; right:0; height:3px;
            background: linear-gradient(90deg, {COLORS['primary']}, {COLORS['secondary']}, {COLORS['accent']});
        "></div>
        <div style="font-size:0.78rem; color:{COLORS['primary']}; font-weight:700;
                    letter-spacing:0.14em; text-transform:uppercase; margin-bottom:12px;">
            Senior Manager Analytics · Portfolio Project
        </div>
        <h1 style="font-size:2.6rem; font-weight:800; color:{COLORS['text_primary']};
                   margin:0 0 14px; line-height:1.15;">
            NFL Analytics<br>Intelligence Platform
        </h1>
        <p style="font-size:1.05rem; color:{COLORS['text_secondary']};
                  max-width:660px; line-height:1.65; margin:0;">
            Advanced statistical analysis of NFL performance — EPA modeling,
            win probability curves, player clustering, and drive-level intelligence
            powered by <b style="color:{COLORS['primary']};">nfl-data-py</b> (2021–2024 seasons).
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ── KPI Preview ───────────────────────────────────────────────────────────────
try:
    from pipelines.data_loader import load_nfl_data as _load
    _pbp, _weekly, _teams, _real = _load([DEFAULT_SEASON])
    if not _teams.empty:
        _season_teams = _teams[_teams["season"] == DEFAULT_SEASON]
        avg_pts = _season_teams["pts_for_per_game"].mean()
        avg_td = _season_teams.get("pts_for_per_game", _season_teams["pts_for_per_game"]).mean()
        top_off = _season_teams.loc[_season_teams["off_epa_per_play"].idxmax(), "team"] if "off_epa_per_play" in _season_teams.columns else "KC"
        total_games = len(_season_teams) * 17 // 2

        render_kpi_row([
            {"label": "League Avg Pts/Game", "value": f"{avg_pts:.1f}", "delta": f"{DEFAULT_SEASON} season", "delta_type": "neutral"},
            {"label": "Teams Analyzed", "value": "32", "delta": "All NFL franchises", "delta_type": "positive"},
            {"label": "Top Offense (EPA)", "value": top_off, "delta": "Highest off EPA/play", "delta_type": "positive"},
            {"label": "Seasons Loaded", "value": str(len(SEASONS)), "delta": "2021 – 2024", "delta_type": "neutral"},
        ])
except Exception:
    st.info("Loading NFL data… navigate to any page to initialize.")

st.markdown("<br>", unsafe_allow_html=True)

# ── Module Cards ──────────────────────────────────────────────────────────────
st.markdown(
    f"""
    <div style="background:{COLORS['bg_card']};border:1px solid rgba(0,212,255,0.12);
                border-radius:12px;padding:28px 32px;">
        <h3 style="margin-top:0;color:{COLORS['text_primary']};">Platform Modules</h3>
        <div style="display:grid;grid-template-columns:repeat(3,1fr);gap:20px;margin-top:16px;">
            <div style="border-left:3px solid {COLORS['primary']};padding-left:14px;">
                <div style="color:{COLORS['primary']};font-weight:700;font-size:0.85rem;
                            text-transform:uppercase;letter-spacing:0.05em;margin-bottom:6px;">
                    📊 League Dashboard
                </div>
                <div style="color:{COLORS['text_secondary']};font-size:0.85rem;line-height:1.55;">
                    32-team efficiency rankings, offensive vs defensive EPA scatter,
                    and full season standings with point differentials.
                </div>
            </div>
            <div style="border-left:3px solid {COLORS['secondary']};padding-left:14px;">
                <div style="color:{COLORS['secondary']};font-weight:700;font-size:0.85rem;
                            text-transform:uppercase;letter-spacing:0.05em;margin-bottom:6px;">
                    🏟️ Team Deep Dive
                </div>
                <div style="color:{COLORS['text_secondary']};font-size:0.85rem;line-height:1.55;">
                    Per-team EPA trends by week, pass/run splits, situational
                    performance (3rd down, red zone, 2-minute), and YoY comparisons.
                </div>
            </div>
            <div style="border-left:3px solid {COLORS['accent']};padding-left:14px;">
                <div style="color:{COLORS['accent']};font-weight:700;font-size:0.85rem;
                            text-transform:uppercase;letter-spacing:0.05em;margin-bottom:6px;">
                    🏃 Player Performance
                </div>
                <div style="color:{COLORS['text_secondary']};font-size:0.85rem;line-height:1.55;">
                    QB, RB, and WR rankings by efficiency metrics, K-means player
                    archetype clustering, and weekly trend analysis.
                </div>
            </div>
            <div style="border-left:3px solid {COLORS['warning']};padding-left:14px;">
                <div style="color:{COLORS['warning']};font-weight:700;font-size:0.85rem;
                            text-transform:uppercase;letter-spacing:0.05em;margin-bottom:6px;">
                    📈 Win Probability
                </div>
                <div style="color:{COLORS['text_secondary']};font-size:0.85rem;line-height:1.55;">
                    XGBoost in-game WP model — visualize game swings, simulate
                    scenarios with live sliders, and evaluate model calibration.
                </div>
            </div>
            <div style="border-left:3px solid {COLORS['success']};padding-left:14px;">
                <div style="color:{COLORS['success']};font-weight:700;font-size:0.85rem;
                            text-transform:uppercase;letter-spacing:0.05em;margin-bottom:6px;">
                    🎯 Play Analysis
                </div>
                <div style="color:{COLORS['text_secondary']};font-size:0.85rem;line-height:1.55;">
                    EPA by play type, down × distance success rate heatmaps,
                    field position efficiency, and play-type breakdown by quarter.
                </div>
            </div>
            <div style="border-left:3px solid rgba(255,255,255,0.2);padding-left:14px;">
                <div style="color:{COLORS['text_primary']};font-weight:700;font-size:0.85rem;
                            text-transform:uppercase;letter-spacing:0.05em;margin-bottom:6px;">
                    🔧 Data Sources
                </div>
                <div style="color:{COLORS['text_secondary']};font-size:0.85rem;line-height:1.55;">
                    Loads automatically from <code>nfl-data-py</code> (nflverse).
                    Falls back to deterministic synthetic data with no setup required.
                </div>
            </div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    f"<p style='color:{COLORS['text_muted']};font-size:0.78rem;text-align:center;margin-top:20px;'>"
    "Use the sidebar to navigate between pages · 2021–2024 NFL seasons"
    "</p>",
    unsafe_allow_html=True,
)
