"""
Portfolio stress testing and scenario analysis.
Implements Expected Loss framework, Monte Carlo VaR, and vintage analysis.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))

# Industry standard LGD assumptions by risk tier
DEFAULT_LGD = 0.45
TIER_LGD = {
    "Low": 0.25,
    "Medium": 0.40,
    "High": 0.55,
    "Critical": 0.70,
}

SCENARIOS = {
    "Base Case":       {"pd_multiplier": 1.0,  "lgd_override": None, "description": "Current economic conditions"},
    "Mild Recession":  {"pd_multiplier": 1.5,  "lgd_override": None, "description": "Moderate economic slowdown"},
    "Severe Recession":{"pd_multiplier": 2.5,  "lgd_override": 0.55, "description": "Deep recession, elevated collateral losses"},
    "Rate Shock":      {"pd_multiplier": 1.8,  "lgd_override": 0.50, "description": "Rapid interest rate increase scenario"},
}


def compute_expected_loss(
    df: pd.DataFrame,
    lgd: float = DEFAULT_LGD,
    ead_col: str = "AMT_CREDIT",
    pd_col: str = "pd_score",
) -> pd.Series:
    """
    Compute Expected Loss per account: EL = PD × LGD × EAD

    Parameters
    ----------
    df : DataFrame with pd_col and ead_col
    lgd : Loss Given Default (constant or use tier-based if risk_tier present)
    ead_col : column for Exposure at Default
    pd_col : column for probability of default

    Returns
    -------
    pd.Series of expected loss per account
    """
    pd_vals = df[pd_col].clip(0, 1)
    ead = df[ead_col].fillna(0)

    if "risk_tier" in df.columns:
        lgd_series = df["risk_tier"].map(TIER_LGD).fillna(lgd)
    else:
        lgd_series = pd.Series(lgd, index=df.index)

    return pd_vals * lgd_series * ead


def run_scenario(
    df: pd.DataFrame,
    scenario_name: str,
    pd_multiplier: float | None = None,
    lgd_override: float | None = None,
    pd_col: str = "pd_score",
    ead_col: str = "AMT_CREDIT",
) -> dict:
    """
    Run a stress scenario on the portfolio.

    Parameters
    ----------
    df : DataFrame with pd_score, AMT_CREDIT, risk_tier
    scenario_name : one of SCENARIOS keys or custom name
    pd_multiplier : override multiplier (uses SCENARIOS default if None)
    lgd_override : override LGD (uses SCENARIOS default if None)
    pd_col, ead_col : column names

    Returns
    -------
    dict with scenario results
    """
    if scenario_name in SCENARIOS and pd_multiplier is None:
        params = SCENARIOS[scenario_name]
        pd_mult = params["pd_multiplier"]
        lgd_ov = params.get("lgd_override")
        description = params["description"]
    else:
        pd_mult = pd_multiplier if pd_multiplier is not None else 1.0
        lgd_ov = lgd_override
        description = f"Custom scenario (PD ×{pd_mult:.1f})"

    if lgd_override is not None:
        lgd_ov = lgd_override

    # Stressed PD
    stressed_pd = (df[pd_col] * pd_mult).clip(0, 1)
    stressed_df = df.copy()
    stressed_df["stressed_pd"] = stressed_pd

    # Compute EL with stressed PD
    ead = stressed_df[ead_col].fillna(0)
    if lgd_ov is not None:
        lgd_series = pd.Series(lgd_ov, index=stressed_df.index)
    elif "risk_tier" in stressed_df.columns:
        lgd_series = stressed_df["risk_tier"].map(TIER_LGD).fillna(DEFAULT_LGD)
    else:
        lgd_series = pd.Series(DEFAULT_LGD, index=stressed_df.index)

    stressed_el = stressed_pd * lgd_series * ead
    stressed_df["stressed_el"] = stressed_el

    # Accounts at risk = those with stressed PD > 15%
    accounts_at_risk = (stressed_pd > 0.15).sum()
    exposure_at_risk = ead[stressed_pd > 0.15].sum()

    # Default count estimate
    expected_defaults = stressed_pd.sum()

    total_el = stressed_el.sum()
    total_exposure = ead.sum()

    return {
        "scenario_name": scenario_name,
        "description": description,
        "pd_multiplier": pd_mult,
        "lgd_override": lgd_ov,
        "total_el": float(total_el),
        "total_exposure": float(total_exposure),
        "el_rate": float(total_el / max(total_exposure, 1)),
        "expected_defaults": float(expected_defaults),
        "accounts_at_risk": int(accounts_at_risk),
        "exposure_at_risk": float(exposure_at_risk),
        "stressed_df": stressed_df,
    }


def run_all_scenarios(df: pd.DataFrame, pd_col: str = "pd_score",
                      ead_col: str = "AMT_CREDIT") -> pd.DataFrame:
    """Run all predefined scenarios and return summary DataFrame."""
    results = []
    for name in SCENARIOS:
        res = run_scenario(df, name, pd_col=pd_col, ead_col=ead_col)
        results.append({
            "Scenario": name,
            "Description": res["description"],
            "PD Multiplier": res["pd_multiplier"],
            "Total EL ($M)": res["total_el"] / 1e6,
            "EL Rate (%)": res["el_rate"] * 100,
            "Expected Defaults": res["expected_defaults"],
            "Accounts at Risk": res["accounts_at_risk"],
            "Exposure at Risk ($M)": res["exposure_at_risk"] / 1e6,
        })
    return pd.DataFrame(results)


def compute_var(
    df: pd.DataFrame,
    confidence: float = 0.99,
    n_simulations: int = 1000,
    pd_col: str = "pd_score",
    ead_col: str = "AMT_CREDIT",
    seed: int = 42,
) -> dict:
    """
    Portfolio Value at Risk using Monte Carlo simulation.

    For each simulation, draw Bernoulli defaults for each account
    using their individual PD, then compute total portfolio loss.

    Returns
    -------
    dict with var, cvar, mean_loss, simulated_losses array
    """
    rng = np.random.default_rng(seed)

    pd_vals = df[pd_col].clip(0, 1).values
    ead = df[ead_col].fillna(0).values

    if "risk_tier" in df.columns:
        lgd = df["risk_tier"].map(TIER_LGD).fillna(DEFAULT_LGD).values
    else:
        lgd = np.full(len(df), DEFAULT_LGD)

    loss_given_default = ead * lgd
    simulated_losses = np.zeros(n_simulations)

    # Use systematic factor + idiosyncratic noise (simplified Vasicek)
    rho = 0.15  # asset correlation
    systematic_factor = rng.normal(0, 1, n_simulations)

    for i in range(n_simulations):
        # Conditional PD given systematic factor
        z = systematic_factor[i]
        idio = rng.normal(0, 1, len(df))
        asset_return = np.sqrt(rho) * z + np.sqrt(1 - rho) * idio
        # Default threshold from PD
        from scipy.stats import norm
        threshold = norm.ppf(pd_vals)
        defaults = (asset_return < threshold).astype(float)
        simulated_losses[i] = (defaults * loss_given_default).sum()

    var_idx = int(confidence * n_simulations)
    sorted_losses = np.sort(simulated_losses)
    var = sorted_losses[var_idx]
    cvar = sorted_losses[var_idx:].mean()  # Expected Shortfall

    return {
        "var": float(var),
        "cvar": float(cvar),
        "confidence": confidence,
        "mean_loss": float(simulated_losses.mean()),
        "std_loss": float(simulated_losses.std()),
        "simulated_losses": simulated_losses,
    }


def vintage_analysis(
    df: pd.DataFrame,
    pd_col: str = "pd_score",
    n_months: int = 24,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Simulate vintage analysis — cumulative default rate by origination cohort.

    Uses pd_score to generate realistic cohort-level default curves.
    Returns wide DataFrame: rows = months on books, columns = cohort names.
    """
    rng = np.random.default_rng(seed)

    # Create cohorts based on deciles of PD
    n_cohorts = 8
    cohort_edges = np.percentile(df[pd_col], np.linspace(0, 100, n_cohorts + 1))
    cohorts = {}

    base_months = pd.date_range("2023-01-01", periods=n_cohorts, freq="QS")

    for i in range(n_cohorts):
        cohort_name = base_months[i].strftime("%Y-Q%q") if hasattr(base_months[i], "quarter") \
            else f"Cohort {i+1}"
        mask = (df[pd_col] >= cohort_edges[i]) & (df[pd_col] <= cohort_edges[i + 1])
        cohort_pd = df.loc[mask, pd_col].mean() if mask.sum() > 0 else 0.05
        cohorts[cohort_name] = cohort_pd

    months = np.arange(1, n_months + 1)
    result = {"Month": months}

    for cohort_name, annual_pd in cohorts.items():
        # Gompertz-style cumulative default curve: faster early, slower later
        cum_default_rate = annual_pd * (1 - np.exp(-0.15 * months)) / \
                           (1 - np.exp(-0.15 * n_months))
        noise = rng.normal(0, 0.001, n_months).cumsum()
        cum_default_rate = np.clip(cum_default_rate + noise, 0, 0.9)
        result[cohort_name] = np.round(cum_default_rate * 100, 3)  # as %

    return pd.DataFrame(result)


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).parent.parent))
    from pipelines.data_loader import load_data
    from models.default_probability import get_or_train

    df, _ = load_data()
    _, _, _, _, pd_series = get_or_train(df)
    df["pd_score"] = pd_series

    print("Running all scenarios...")
    summary = run_all_scenarios(df)
    print(summary.to_string(index=False))

    print("\nRunning Monte Carlo VaR (1000 sims)...")
    var_result = compute_var(df, n_simulations=200)
    print(f"99% VaR: ${var_result['var']/1e6:.2f}M")
    print(f"99% CVaR (ES): ${var_result['cvar']/1e6:.2f}M")
    print(f"Mean Loss: ${var_result['mean_loss']/1e6:.2f}M")
