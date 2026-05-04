"""
Shared color palette and configuration constants.
"""

# Risk tier colors
TIER_COLORS = {
    "Low":      "#22c55e",   # green
    "Medium":   "#eab308",   # yellow
    "High":     "#f97316",   # orange
    "Critical": "#ef4444",   # red
}

# Brand palette
COLORS = {
    # Primary
    "primary":      "#3b82f6",   # blue
    "secondary":    "#8b5cf6",   # purple
    "accent":       "#06b6d4",   # cyan

    # Risk tiers (duplicated for easy import)
    "risk_low":      "#22c55e",
    "risk_medium":   "#eab308",
    "risk_high":     "#f97316",
    "risk_critical": "#ef4444",

    # Backgrounds
    "bg_dark":      "#0f172a",
    "bg_card":      "#1e293b",
    "bg_surface":   "#1e1e2e",

    # Text
    "text_primary":   "#f8fafc",
    "text_secondary": "#94a3b8",
    "text_muted":     "#475569",

    # Chart colors (sequential)
    "chart": [
        "#3b82f6",  # blue
        "#8b5cf6",  # purple
        "#06b6d4",  # cyan
        "#10b981",  # emerald
        "#f59e0b",  # amber
        "#ef4444",  # red
        "#ec4899",  # pink
        "#84cc16",  # lime
    ],

    # Positive / Negative
    "positive": "#22c55e",
    "negative": "#ef4444",
    "neutral":  "#94a3b8",
}

# Plotly chart theme defaults
PLOTLY_TEMPLATE = "plotly_dark"
PLOTLY_PAPER_BG = "rgba(0,0,0,0)"
PLOTLY_PLOT_BG = "rgba(30,30,30,0.5)"
PLOTLY_FONT_COLOR = "#F4F4F4"

PLOTLY_LAYOUT = dict(
    template=PLOTLY_TEMPLATE,
    paper_bgcolor=PLOTLY_PAPER_BG,
    plot_bgcolor=PLOTLY_PLOT_BG,
    font_color=PLOTLY_FONT_COLOR,
    margin=dict(l=20, r=20, t=40, b=20),
)

# App-level config
APP_TITLE = "Credit Risk Analytics"
APP_ICON = "💳"
COMPANY_NAME = "Portfolio Analytics"

# Financial formatting
def fmt_currency(value: float, precision: int = 1) -> str:
    """Format a number as $X.XB / $X.XM / $X.Xk."""
    if abs(value) >= 1e9:
        return f"${value / 1e9:.{precision}f}B"
    elif abs(value) >= 1e6:
        return f"${value / 1e6:.{precision}f}M"
    elif abs(value) >= 1e3:
        return f"${value / 1e3:.{precision}f}k"
    else:
        return f"${value:.{precision}f}"


def fmt_pct(value: float, precision: int = 2) -> str:
    """Format a decimal as percentage string."""
    return f"{value * 100:.{precision}f}%"
