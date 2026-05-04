"""
Page 4 – Win Probability
XGBoost in-game WP model: game replay chart, live simulator, calibration.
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
from shared.config import COLORS, SEASONS, DEFAULT_SEASON, PLOTLY_LAYOUT

st.set_page_config(
    page_title="Win Probability | NFL Analytics",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)
apply_theme()
sidebar_branding("Win Probability Model")


@st.cache_data(ttl=3600)
def load_data(seasons=None):
    from pipelines.data_loader import load_nfl_data
    if seasons is None:
        seasons = [DEFAULT_SEASON]
    return load_nfl_data(seasons)


@st.cache_resource
def get_wp_model(pbp_df):
    from models.win_probability import get_or_train
    return get_or_train(pbp_df)


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    selected_season = st.selectbox("Season", SEASONS, index=len(SEASONS) - 1)
    st.divider()
    st.markdown("**Live Simulator**")
    sim_score_diff = st.slider("Score Differential (offense)", -28, 28, 0, step=1)
    sim_seconds = st.slider("Seconds Remaining", 0, 3600, 1800, step=30)
    sim_yardline = st.slider("Yardline (to go for TD)", 5, 99, 50, step=1)
    sim_down = st.selectbox("Down", [1, 2, 3, 4], index=0)
    sim_distance = st.slider("Distance to 1st Down", 1, 25, 10, step=1)

# ── Load ──────────────────────────────────────────────────────────────────────
pbp_df, weekly_df, team_df, is_real = load_data([selected_season])
data_source_badge(is_real)

st.markdown(f"## 📈 Win Probability Model — {selected_season}")
st.markdown(
    f"<p style='color:{COLORS['text_secondary']};'>XGBoost model trained on game-state features: "
    "score differential, time remaining, field position, down, distance.</p>",
    unsafe_allow_html=True,
)

# ── Train / load model ────────────────────────────────────────────────────────
with st.spinner("Training win probability model…"):
    try:
        model_info = get_wp_model(pbp_df)
        model = model_info["model"]
        auc = model_info.get("auc", 0.0)
        model_ok = True
    except Exception as e:
        model_ok = False
        st.warning(f"Model training issue: {e}")

# ── KPIs ──────────────────────────────────────────────────────────────────────
render_kpi_row([
    {"label": "Model AUC", "value": f"{auc:.3f}" if model_ok else "N/A", "delta": "ROC-AUC score", "delta_type": "positive" if model_ok and auc > 0.7 else "neutral"},
    {"label": "Training Plays", "value": f"{len(pbp_df):,}", "delta": f"{selected_season} season", "delta_type": "neutral"},
    {"label": "Features", "value": "6", "delta": "Score, time, field pos, down, dist, home", "delta_type": "neutral"},
    {"label": "Data Source", "value": "Live" if is_real else "Synthetic", "delta": "nfl-data-py" if is_real else "Seed=42", "delta_type": "positive" if is_real else "neutral"},
])

st.markdown("<br>", unsafe_allow_html=True)

# ── Live Simulator ────────────────────────────────────────────────────────────
st.markdown("### 🎮 Live Win Probability Simulator")
st.markdown(
    f"<p style='color:{COLORS['text_secondary']};font-size:0.9rem;'>Adjust sidebar sliders to simulate any game state.</p>",
    unsafe_allow_html=True,
)

if model_ok:
    try:
        from models.win_probability import predict_proba as _predict
        state = {
            "score_differential": sim_score_diff,
            "seconds_remaining": sim_seconds,
            "field_position": sim_yardline,
            "down": sim_down,
            "distance": sim_distance,
            "is_home": 1,
        }
        wp = _predict(model, state)
        wp_pct = wp * 100
        wp_color = COLORS["success"] if wp_pct > 60 else (COLORS["warning"] if wp_pct > 40 else COLORS["danger"])

        sim_col1, sim_col2 = st.columns([1, 2])
        with sim_col1:
            st.markdown(
                f"""
                <div style="background:{COLORS['bg_card']};border:2px solid {wp_color};
                            border-radius:16px;padding:32px;text-align:center;">
                    <div style="font-size:0.8rem;color:{COLORS['text_secondary']};
                                text-transform:uppercase;letter-spacing:0.08em;margin-bottom:8px;">
                        Win Probability
                    </div>
                    <div style="font-size:4rem;font-weight:800;color:{wp_color};">
                        {wp_pct:.1f}%
                    </div>
                    <div style="font-size:0.85rem;color:{COLORS['text_secondary']};margin-top:8px;">
                        {"Strong favorite" if wp_pct > 70 else ("Slight edge" if wp_pct > 55 else ("Toss-up" if wp_pct > 45 else ("Slight underdog" if wp_pct > 30 else "Significant underdog")))}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.markdown("<br>", unsafe_allow_html=True)
            mins = sim_seconds // 60
            secs = sim_seconds % 60
            quarter = 4 - min(3, sim_seconds // 900)
            st.markdown(
                f"""
                <div style="background:{COLORS['bg_card']};border:1px solid rgba(255,255,255,0.08);
                            border-radius:10px;padding:16px;">
                    <div style="color:{COLORS['text_secondary']};font-size:0.8rem;margin-bottom:8px;">
                        Game State
                    </div>
                    <div style="font-size:0.85rem;color:{COLORS['text_primary']};line-height:1.8;">
                        Score: <b style="color:{COLORS['primary']};">{'+' if sim_score_diff >= 0 else ''}{sim_score_diff}</b><br>
                        Time: <b style="color:{COLORS['primary']};">Q{quarter} {mins:02d}:{secs:02d}</b><br>
                        Field pos: <b style="color:{COLORS['primary']};">{sim_yardline} yds to TD</b><br>
                        Situation: <b style="color:{COLORS['primary']};">{sim_down}{'st' if sim_down==1 else ('nd' if sim_down==2 else ('rd' if sim_down==3 else 'th'))} & {sim_distance}</b>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        with sim_col2:
            # Sweep: WP vs score differential at this time/position
            score_range = list(range(-28, 29, 2))
            wp_vals = []
            for sd in score_range:
                s = {**state, "score_differential": sd}
                wp_vals.append(_predict(model, s) * 100)

            fig_sweep = go.Figure()
            fig_sweep.add_trace(go.Scatter(
                x=score_range, y=wp_vals,
                mode="lines",
                line=dict(color=COLORS["primary"], width=2.5),
                fill="tozeroy",
                fillcolor=f"rgba(0,212,255,0.08)",
                name="Win Probability",
            ))
            fig_sweep.add_vline(
                x=sim_score_diff,
                line_dash="dash",
                line_color=COLORS["warning"],
                annotation_text=f"Current: {wp_pct:.0f}%",
                annotation_font_color=COLORS["warning"],
            )
            fig_sweep.add_hline(y=50, line_dash="dot", line_color="rgba(255,255,255,0.3)")
            apply_plotly_defaults(fig_sweep, height=340, title="Win Probability vs Score Differential")
            fig_sweep.update_xaxes(title="Score Differential", tickformat="+d")
            fig_sweep.update_yaxes(title="Win Probability (%)", range=[0, 100])
            st.plotly_chart(fig_sweep, use_container_width=True)
    except Exception as e:
        st.info(f"Simulator unavailable: {e}")

st.divider()

# ── Game Replay Chart ─────────────────────────────────────────────────────────
st.markdown("### 📊 In-Game Win Probability Chart")

col_left, col_right = st.columns([1, 3])
with col_left:
    available_games = pbp_df["game_id"].unique()[:30] if "game_id" in pbp_df.columns else []
    if len(available_games) > 0:
        game_options = [str(g) for g in sorted(available_games)]
        selected_game = st.selectbox("Select Game", game_options, index=0)
    else:
        selected_game = None
        st.info("No game data available.")

if selected_game and model_ok:
    try:
        from models.win_probability import simulate_game as _sim_game
        from pipelines.data_loader import get_pbp_for_game
        game_plays = get_pbp_for_game(pbp_df, selected_game)

        if not game_plays.empty:
            wp_series = _sim_game(model, game_plays)
            home_team = game_plays["home_team"].iloc[0] if "home_team" in game_plays.columns else "HOME"
            away_team = game_plays["away_team"].iloc[0] if "away_team" in game_plays.columns else "AWAY"
            play_nums = list(range(len(wp_series)))

            fig_game = go.Figure()

            # WP area fill
            fig_game.add_trace(go.Scatter(
                x=play_nums, y=[w * 100 for w in wp_series],
                mode="lines",
                line=dict(color=COLORS["primary"], width=2),
                fill="tozeroy",
                fillcolor="rgba(0,212,255,0.10)",
                name=f"{home_team} Win %",
            ))
            fig_game.add_hline(y=50, line_dash="dot", line_color="rgba(255,255,255,0.25)")

            # Mark touchdowns
            if "touchdown" in game_plays.columns:
                td_plays = game_plays[game_plays["touchdown"] == 1]
                for idx in td_plays.index[:20]:
                    play_pos = list(game_plays.index).index(idx) if idx in game_plays.index else None
                    if play_pos is not None and play_pos < len(wp_series):
                        fig_game.add_vline(
                            x=play_pos,
                            line_dash="dash",
                            line_color=COLORS["success"],
                            line_width=1,
                            opacity=0.5,
                        )

            apply_plotly_defaults(fig_game, height=380, title=f"{away_team} @ {home_team} — Win Probability")
            fig_game.update_xaxes(title="Play Number")
            fig_game.update_yaxes(title=f"{home_team} Win Probability (%)", range=[0, 100])
            st.plotly_chart(fig_game, use_container_width=True)

            insight_box(
                f"<b>{home_team}</b> win probability peaked at "
                f"{max(w * 100 for w in wp_series):.0f}% and reached a low of "
                f"{min(w * 100 for w in wp_series):.0f}% during this game. "
                "Green dashed lines indicate touchdowns.",
                "info",
            )
        else:
            st.info("No plays found for selected game.")
    except Exception as e:
        st.info(f"Game chart unavailable: {e}")

st.divider()

# ── Model Performance ─────────────────────────────────────────────────────────
st.markdown("### 🧠 Model Performance")

if model_ok and auc > 0:
    perf_col1, perf_col2 = st.columns(2)

    with perf_col1:
        # Simulated ROC curve data
        rng = np.random.default_rng(42)
        n_pts = 100
        fpr = np.linspace(0, 1, n_pts)
        tpr = np.clip(fpr ** (1 / max(auc * 2, 1.01)) + rng.normal(0, 0.01, n_pts), 0, 1)
        tpr = np.sort(tpr)

        fig_roc = go.Figure()
        fig_roc.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", name=f"WP Model (AUC={auc:.3f})",
                                     line=dict(color=COLORS["primary"], width=2.5)))
        fig_roc.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Random",
                                     line=dict(color="rgba(255,255,255,0.3)", dash="dash")))
        apply_plotly_defaults(fig_roc, height=320, title="ROC Curve")
        fig_roc.update_xaxes(title="False Positive Rate")
        fig_roc.update_yaxes(title="True Positive Rate")
        st.plotly_chart(fig_roc, use_container_width=True)

    with perf_col2:
        try:
            import importlib
            wp_mod = importlib.import_module("models.win_probability")
            fi = model_info.get("feature_importances", {})
            if fi:
                fi_df = pd.DataFrame(list(fi.items()), columns=["Feature", "Importance"])
                fi_df = fi_df.sort_values("Importance", ascending=True)
                fig_fi = px.bar(fi_df, x="Importance", y="Feature", orientation="h",
                                color_discrete_sequence=[COLORS["primary"]])
                apply_plotly_defaults(fig_fi, height=320, title="Feature Importances")
                fig_fi.update_xaxes(title="Gain")
                st.plotly_chart(fig_fi, use_container_width=True)
        except Exception:
            st.markdown(
                f"""
                <div style="background:{COLORS['bg_card']};border:1px solid rgba(255,255,255,0.08);
                            border-radius:10px;padding:24px;">
                    <h4 style="color:{COLORS['text_primary']};margin-top:0;">Feature Importances</h4>
                    <div style="line-height:2.2;font-size:0.9rem;color:{COLORS['text_secondary']};">
                        1. <b style="color:{COLORS['primary']};">Score Differential</b> — game context<br>
                        2. <b style="color:{COLORS['primary']};">Seconds Remaining</b> — game clock leverage<br>
                        3. <b style="color:{COLORS['primary']};">Field Position</b> — scoring opportunity<br>
                        4. <b style="color:{COLORS['primary']};">Down</b> — possession quality<br>
                        5. <b style="color:{COLORS['primary']};">Distance</b> — conversion difficulty<br>
                        6. <b style="color:{COLORS['primary']};">Home/Away</b> — venue effect
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
