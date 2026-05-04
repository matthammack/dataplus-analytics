"""
Page 5 – Stress Testing
Scenario analysis, Monte Carlo VaR, sensitivity table, capital reserve requirements.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from shared.theme import apply_theme, kpi_card, insight_box, data_source_badge, section_header
from shared.config import COLORS, TIER_COLORS, fmt_currency, fmt_pct, PLOTLY_LAYOUT

st.set_page_config(
    page_title="Stress Testing | Credit Risk",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)
apply_theme()


@st.cache_data(show_spinner="Loading data and computing PD scores...")
def load_scored_data():
    from pipelines.data_loader import get_data
    from models.default_probability import get_or_train
    df, is_real = get_data()
    model_info = get_or_train(df)
    feature_cols = model_info["feature_cols"]
    X = df[feature_cols].copy()
    model = model_info["model"]
    df["pd_score"] = model.predict(X)
    return df, is_real


@st.cache_data
def run_all_scenarios(_df):
    from models.stress_test import run_scenario, SCENARIOS
    results = {}
    for name, params in SCENARIOS.items():
        results[name] = run_scenario(
            _df,
            scenario_name=name,
            pd_multiplier=params["pd_multiplier"],
            lgd_override=params.get("lgd_override"),
        )
    return results, SCENARIOS


# ── Load ──────────────────────────────────────────────────────────────────────
try:
    df, is_real = load_scored_data()
    has_model = "pd_score" in df.columns
except Exception as e:
    st.warning(f"Could not compute PD scores — using raw default rates. ({e})")
    from pipelines.data_loader import get_data
    df, is_real = get_data()
    df["pd_score"] = df["TARGET"].astype(float)
    has_model = False

data_source_badge(is_real)

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### Scenario Selection")
    scenario_options = ["Base Case", "Mild Recession", "Severe Recession", "Rate Shock"]
    selected_scenario = st.radio("Active Scenario", scenario_options, index=0)
    st.divider()
    st.markdown("### Assumptions")
    custom_pd_mult = st.slider("PD Multiplier Override", 1.0, 4.0, 1.0, step=0.1)
    custom_lgd = st.slider("LGD Override (%)", 20, 80, 45, step=5)
    st.divider()
    st.markdown("### Capital Parameters")
    capital_buffer = st.slider("Capital Buffer (× EL)", 1.0, 3.0, 1.5, step=0.1)

# ── Header ────────────────────────────────────────────────────────────────────
st.markdown("## ⚡ Stress Testing & Scenario Analysis")
st.markdown(
    f"<p style='color:{COLORS['text_secondary']};'>"
    "Portfolio stress testing across macroeconomic scenarios, Monte Carlo VaR, "
    "and regulatory capital reserve estimation.</p>",
    unsafe_allow_html=True,
)

# ── Run scenarios ─────────────────────────────────────────────────────────────
with st.spinner("Running stress scenarios..."):
    try:
        scenario_results, SCENARIOS_META = run_all_scenarios(df)
    except Exception:
        from models.stress_test import SCENARIOS as SCENARIOS_META
        from models.stress_test import run_scenario
        scenario_results = {}
        for name, params in SCENARIOS_META.items():
            try:
                scenario_results[name] = run_scenario(
                    df, name, params["pd_multiplier"], params.get("lgd_override")
                )
            except Exception:
                pass

base_result = scenario_results.get("Base Case", {})
active_result = scenario_results.get(selected_scenario, base_result)

base_el = base_result.get("expected_loss", df["pd_score"].mean() * 0.45 * df["AMT_CREDIT"].sum())
active_el = active_result.get("expected_loss", base_el)
el_change_pct = (active_el - base_el) / max(base_el, 1) * 100
accounts_at_risk = active_result.get("defaulted_accounts", int(df["TARGET"].sum()))
capital_reserve = active_el * capital_buffer
stressed_pd = active_result.get("stressed_pd", df["pd_score"].mean())

# ── KPIs ──────────────────────────────────────────────────────────────────────
kpi_cols = st.columns(4)
kpi_data = [
    ("Stressed Expected Loss", fmt_currency(active_el),
     f"{'+' if el_change_pct >= 0 else ''}{el_change_pct:.0f}% vs Base Case"),
    ("Accounts at Risk", f"{accounts_at_risk:,}",
     f"{accounts_at_risk / len(df) * 100:.1f}% of portfolio"),
    ("Capital Reserve Needed", fmt_currency(capital_reserve),
     f"{capital_buffer:.1f}× stressed EL"),
    ("Stressed Portfolio PD", fmt_pct(min(stressed_pd, 0.99)),
     f"vs {fmt_pct(df['pd_score'].mean())} base"),
]
for col, (label, value, delta) in zip(kpi_cols, kpi_data):
    with col:
        st.markdown(kpi_card(label, value, delta), unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ── Scenario Comparison Chart ─────────────────────────────────────────────────
section_header("Expected Loss: Scenario Comparison")

if scenario_results:
    sc_df = pd.DataFrame([
        {
            "scenario": name,
            "expected_loss": res.get("expected_loss", 0),
            "description": SCENARIOS_META.get(name, {}).get("description", ""),
            "pd_multiplier": SCENARIOS_META.get(name, {}).get("pd_multiplier", 1.0),
        }
        for name, res in scenario_results.items()
        if res
    ])

    scenario_colors = {
        "Base Case": COLORS["positive"],
        "Mild Recession": COLORS["risk_medium"],
        "Severe Recession": COLORS["risk_high"],
        "Rate Shock": COLORS["risk_critical"],
    }

    fig_sc = go.Figure()
    for _, row in sc_df.iterrows():
        is_active = row["scenario"] == selected_scenario
        fig_sc.add_trace(go.Bar(
            x=[row["scenario"]],
            y=[row["expected_loss"]],
            name=row["scenario"],
            marker_color=scenario_colors.get(row["scenario"], COLORS["primary"]),
            opacity=1.0 if is_active else 0.55,
            text=[fmt_currency(row["expected_loss"])],
            textposition="outside",
        ))

    base_el_line = base_result.get("expected_loss", base_el)
    fig_sc.add_hline(
        y=base_el_line,
        line_dash="dot",
        line_color="rgba(255,255,255,0.4)",
        annotation_text="Base Case",
        annotation_font_color=COLORS["text_secondary"],
    )
    fig_sc.update_layout(
        **PLOTLY_LAYOUT,
        height=380,
        title={"text": "Portfolio Expected Loss by Stress Scenario", "x": 0.01},
        yaxis_title="Expected Loss ($)",
        xaxis_title="Scenario",
        showlegend=False,
        bargap=0.35,
    )
    st.plotly_chart(fig_sc, use_container_width=True)

insight_box(
    f"Under the <b>{selected_scenario}</b> scenario, portfolio Expected Loss "
    f"reaches <b>{fmt_currency(active_el)}</b> — a "
    f"<b>{'+' if el_change_pct >= 0 else ''}{el_change_pct:.0f}%</b> change vs the base case. "
    f"Capital reserve of <b>{fmt_currency(capital_reserve)}</b> ({capital_buffer:.1f}× EL) "
    "provides a regulatory-style buffer against unexpected losses.",
    "danger" if el_change_pct > 50 else ("warning" if el_change_pct > 20 else "info"),
)

st.divider()

# ── Monte Carlo VaR ───────────────────────────────────────────────────────────
section_header("Monte Carlo Value at Risk (99% Confidence)")

try:
    from models.stress_test import compute_var
    var_result = compute_var(df, confidence=0.99)
    var_99 = var_result.get("var_99", active_el * 2.3)
    var_95 = var_result.get("var_95", active_el * 1.8)
    simulated_losses = var_result.get("simulated_losses", None)
except Exception:
    rng = np.random.default_rng(42)
    n_sims = 1000
    base_pd = df["pd_score"].mean()
    n_accounts = len(df)
    avg_ead = df["AMT_CREDIT"].mean()
    sim_defaults = rng.binomial(n_accounts, min(base_pd * 1.2, 0.99), n_sims)
    simulated_losses = sim_defaults * avg_ead * 0.45
    var_99 = np.percentile(simulated_losses, 99)
    var_95 = np.percentile(simulated_losses, 95)

if simulated_losses is not None:
    mc_col1, mc_col2 = st.columns([2, 1])
    with mc_col1:
        fig_mc = go.Figure()
        fig_mc.add_trace(go.Histogram(
            x=simulated_losses,
            nbinsx=60,
            marker_color=COLORS["primary"],
            opacity=0.75,
            name="Simulated Portfolio Loss",
        ))
        fig_mc.add_vline(
            x=var_99, line_dash="dash", line_color=COLORS["risk_critical"],
            annotation_text=f"99% VaR: {fmt_currency(var_99)}",
            annotation_font_color=COLORS["risk_critical"],
        )
        fig_mc.add_vline(
            x=var_95, line_dash="dot", line_color=COLORS["risk_medium"],
            annotation_text=f"95% VaR: {fmt_currency(var_95)}",
            annotation_font_color=COLORS["risk_medium"],
        )
        fig_mc.update_layout(
            **PLOTLY_LAYOUT,
            height=340,
            title={"text": "Monte Carlo Simulation — Portfolio Loss Distribution (1,000 Scenarios)", "x": 0.01},
            xaxis_title="Simulated Portfolio Loss ($)",
            yaxis_title="Frequency",
        )
        st.plotly_chart(fig_mc, use_container_width=True)

    with mc_col2:
        st.markdown(
            f"""
            <div style="background:{COLORS['bg_card']};border:1px solid rgba(239,68,68,0.3);
                        border-radius:12px;padding:24px;">
                <div style="color:{COLORS['text_secondary']};font-size:0.75rem;
                            text-transform:uppercase;letter-spacing:0.08em;margin-bottom:12px;">
                    VaR Summary
                </div>
                <div style="margin-bottom:16px;">
                    <div style="color:{COLORS['text_secondary']};font-size:0.8rem;">99% VaR</div>
                    <div style="color:{COLORS['risk_critical']};font-size:1.6rem;font-weight:700;">
                        {fmt_currency(var_99)}
                    </div>
                    <div style="color:{COLORS['text_muted']};font-size:0.75rem;">1-in-100 loss</div>
                </div>
                <div style="margin-bottom:16px;">
                    <div style="color:{COLORS['text_secondary']};font-size:0.8rem;">95% VaR</div>
                    <div style="color:{COLORS['risk_medium']};font-size:1.4rem;font-weight:700;">
                        {fmt_currency(var_95)}
                    </div>
                    <div style="color:{COLORS['text_muted']};font-size:0.75rem;">1-in-20 loss</div>
                </div>
                <div>
                    <div style="color:{COLORS['text_secondary']};font-size:0.8rem;">Simulations</div>
                    <div style="color:{COLORS['text_primary']};font-size:1.2rem;font-weight:600;">
                        1,000
                    </div>
                    <div style="color:{COLORS['text_muted']};font-size:0.75rem;">Monte Carlo draws</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

st.divider()

# ── Sensitivity Table ─────────────────────────────────────────────────────────
section_header("Sensitivity Analysis — EL vs PD Multiplier")

pd_mults = [1.0, 1.5, 2.0, 2.5, 3.0]
base_pd_mean = df["pd_score"].mean()
avg_ead = df["AMT_CREDIT"].mean()

sens_rows = []
for mult in pd_mults:
    stressed_pd_val = min(base_pd_mean * mult, 0.99)
    el_val = stressed_pd_val * 0.45 * df["AMT_CREDIT"].sum()
    delta_pct = (el_val - base_el) / max(base_el, 1) * 100
    capital_req = el_val * capital_buffer
    sens_rows.append({
        "PD Multiplier": f"{mult:.1f}×",
        "Stressed PD": fmt_pct(stressed_pd_val),
        "Expected Loss": fmt_currency(el_val),
        "Δ vs Base": f"{'+' if delta_pct >= 0 else ''}{delta_pct:.0f}%",
        "Capital Reserve": fmt_currency(capital_req),
        "Scenario Label": {1.0: "Base Case", 1.5: "Mild Recession",
                          2.0: "Moderate Stress", 2.5: "Severe Recession",
                          3.0: "Extreme Stress"}.get(mult, f"{mult}×"),
    })

sens_df = pd.DataFrame(sens_rows)

st.dataframe(
    sens_df,
    use_container_width=True,
    hide_index=True,
)

st.divider()

# ── Custom Scenario ───────────────────────────────────────────────────────────
section_header("Custom Scenario (Sidebar Inputs)")

custom_pd_mean = min(base_pd_mean * custom_pd_mult, 0.99)
custom_lgd_dec = custom_lgd / 100
custom_el = custom_pd_mean * custom_lgd_dec * df["AMT_CREDIT"].sum()
custom_capital = custom_el * capital_buffer
custom_delta = (custom_el - base_el) / max(base_el, 1) * 100

cust_cols = st.columns(3)
cust_data = [
    ("Custom Scenario EL", fmt_currency(custom_el), f"{'+' if custom_delta >= 0 else ''}{custom_delta:.0f}% vs base"),
    ("Stressed PD", fmt_pct(custom_pd_mean), f"{custom_pd_mult:.1f}× base PD"),
    ("Capital Reserve", fmt_currency(custom_capital), f"LGD={custom_lgd}%, {capital_buffer:.1f}× buffer"),
]
for col, (label, value, delta) in zip(cust_cols, cust_data):
    with col:
        st.markdown(kpi_card(label, value, delta), unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

insight_box(
    f"Your custom scenario (PD × {custom_pd_mult:.1f}, LGD {custom_lgd}%) produces an "
    f"Expected Loss of <b>{fmt_currency(custom_el)}</b>. "
    f"At a {capital_buffer:.1f}× capital buffer, <b>{fmt_currency(custom_capital)}</b> in reserves "
    "would be required. Compare this against the Severe Recession scenario to assess "
    "whether your buffer assumptions are conservative enough.",
    "warning" if custom_delta > 30 else "info",
)
