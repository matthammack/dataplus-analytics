"""
Shared configuration constants for the Last Mile Fulfillment Analytics app.
"""

# ── Brand Palette ──────────────────────────────────────────────────────────────
COLORS = {
    # Backgrounds
    "bg_primary": "#0F1117",
    "bg_secondary": "#161B27",
    "bg_card": "#1A1F2E",
    "bg_card_alt": "#222840",

    # Accents
    "accent_blue": "#4E9AF1",
    "accent_purple": "#7B61FF",
    "accent_green": "#4CAF7D",
    "accent_amber": "#F0A020",
    "accent_red": "#F05A5A",
    "accent_teal": "#26C6DA",

    # Text
    "text_primary": "#F4F4F4",
    "text_secondary": "#C8CDD8",
    "text_muted": "#8B93A8",

    # Borders
    "border": "#2A2F3E",
    "border_accent": "#2A3050",

    # Risk tiers
    "risk_low": "#4CAF7D",
    "risk_medium": "#F0A020",
    "risk_high": "#F05A5A",
    "risk_critical": "#C0392B",

    # On-time / late
    "on_time": "#4CAF7D",
    "late": "#F05A5A",
}

# ── Plotly base template settings ─────────────────────────────────────────────
PLOTLY_BASE = {
    "template": "plotly_dark",
    "paper_bgcolor": "rgba(0,0,0,0)",
    "plot_bgcolor": "rgba(30,30,30,0.5)",
    "font": {"color": "#F4F4F4", "family": "Inter, Segoe UI, sans-serif"},
    "margin": {"l": 40, "r": 20, "t": 50, "b": 40},
    "legend": {
        "bgcolor": "rgba(26,31,46,0.8)",
        "bordercolor": "#2A3050",
        "borderwidth": 1,
    },
}

# ── Business thresholds ────────────────────────────────────────────────────────
SLA_BREACH_THRESHOLD_DAYS = 3      # delay > this = SLA breach
TARGET_ON_TIME_RATE = 0.90         # 90% on-time target
TARGET_CSAT = 4.0                  # CSAT target score
CRITICAL_RISK_SCORE = 75           # risk_score >= this = Critical tier
HIGH_RISK_SCORE = 50               # risk_score >= this = High tier
MEDIUM_RISK_SCORE = 25             # risk_score >= this = Medium tier

# ── States ────────────────────────────────────────────────────────────────────
BRAZIL_STATES = ["SP", "RJ", "MG", "RS", "PR"]

# ── Model artefacts ───────────────────────────────────────────────────────────
from pathlib import Path

ARTIFACTS_DIR = Path(__file__).parent.parent / "models" / "artifacts"
DELAY_MODEL_PATH = ARTIFACTS_DIR / "delay_model.pkl"
CSAT_MODEL_PATH = ARTIFACTS_DIR / "csat_model.pkl"
