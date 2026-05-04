"""
Rule-based + feature-driven risk scoring for outstanding / in-transit orders.

Public API
----------
score_orders(df)            -> pd.DataFrame with risk_score, risk_tier added
get_top_risk_orders(df, n)  -> pd.DataFrame top-N highest risk rows
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))
from shared.config import (
    CRITICAL_RISK_SCORE,
    HIGH_RISK_SCORE,
    MEDIUM_RISK_SCORE,
)

# Day-of-week risk multiplier (Mon=0 … Sun=6)
# Weekends have higher late risk (fewer carrier pickups)
_DOW_RISK = {0: 1.0, 1: 1.0, 2: 1.0, 3: 1.05, 4: 1.15, 5: 1.35, 6: 1.40}


def _seller_late_rates(df: pd.DataFrame) -> pd.Series:
    """Compute historical late rate per seller_id."""
    rates = (
        df.groupby("seller_id")["is_late"]
        .mean()
        .rename("seller_late_rate")
    )
    return rates


def score_orders(df: pd.DataFrame) -> pd.DataFrame:
    """
    Attach a risk_score (0–100) and risk_tier (Low/Medium/High/Critical)
    to every row in df.

    Risk components
    ---------------
    1. estimated_days component (0–40 pts): longer promise → more risk
    2. freight_ratio component (0–20 pts): low freight → seller cut corners on carrier
    3. seller historical late rate (0–25 pts)
    4. day-of-week multiplier (applied on top)
    5. existing delay component (0–15 pts): already showing delay_days > 0
    """
    df = df.copy()

    # ── Component 1: estimated days risk (longer promise = riskier) ────────
    # Normalise estimated_days to 0–1 (cap at 30 days)
    est_norm = np.clip(df["estimated_days"] / 30.0, 0, 1)
    comp_est = est_norm * 40.0

    # ── Component 2: low freight ratio risk ────────────────────────────────
    # Very low freight_ratio means cheapest carrier → higher delay risk
    # Invert: low ratio → high risk contribution
    freight_inv = 1.0 - np.clip(df["freight_ratio"] / (df["freight_ratio"].quantile(0.95) + 1e-6), 0, 1)
    comp_freight = freight_inv * 20.0

    # ── Component 3: seller historical late rate ──────────────────────────
    seller_rates = _seller_late_rates(df)
    seller_late = df["seller_id"].map(seller_rates).fillna(0.25)  # default 25%
    comp_seller = seller_late * 25.0

    # ── Component 4: day-of-week multiplier ───────────────────────────────
    dow_mult = df["purchase_dayofweek"].map(_DOW_RISK).fillna(1.0)

    # ── Component 5: current delay signal ─────────────────────────────────
    # Already delayed orders get extra risk
    current_delay = np.clip(df["delay_days"].clip(lower=0) / 10.0, 0, 1)
    comp_delay = current_delay * 15.0

    # ── Combine ────────────────────────────────────────────────────────────
    raw_score = (comp_est + comp_freight + comp_seller + comp_delay) * dow_mult
    # Normalise to 0–100
    score_min = raw_score.min()
    score_max = raw_score.max()
    if score_max > score_min:
        risk_score = 100.0 * (raw_score - score_min) / (score_max - score_min)
    else:
        risk_score = np.full(len(df), 50.0)

    risk_score = risk_score.round(1)
    df["risk_score"] = risk_score

    # ── Risk tiers ─────────────────────────────────────────────────────────
    def _tier(score: float) -> str:
        if score >= CRITICAL_RISK_SCORE:
            return "Critical"
        if score >= HIGH_RISK_SCORE:
            return "High"
        if score >= MEDIUM_RISK_SCORE:
            return "Medium"
        return "Low"

    df["risk_tier"] = risk_score.apply(_tier)

    return df


def get_top_risk_orders(df: pd.DataFrame, n: int = 20) -> pd.DataFrame:
    """Return the top-N highest risk orders, sorted descending by risk_score."""
    if "risk_score" not in df.columns:
        df = score_orders(df)
    return df.nlargest(n, "risk_score").reset_index(drop=True)
