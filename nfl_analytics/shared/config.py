"""
Shared configuration and color palette for NFL Analytics app.
"""

# ── Brand colors ──────────────────────────────────────────────────────────────
COLORS = {
    # Primary
    "primary": "#00D4FF",          # Bright cyan
    "primary_dark": "#0099BB",
    "secondary": "#FF6B35",        # NFL orange
    "accent": "#FFD700",           # Gold / highlight

    # Backgrounds
    "bg_dark": "#0E1117",
    "bg_card": "#1E2028",
    "bg_panel": "#262730",
    "bg_input": "#2A2D3A",

    # Text
    "text_primary": "#F4F4F4",
    "text_secondary": "#A0AEC0",
    "text_muted": "#718096",

    # Status
    "success": "#48BB78",          # Green
    "warning": "#ECC94B",          # Yellow
    "danger": "#FC8181",           # Red
    "info": "#63B3ED",             # Light blue

    # Chart palette (12 distinct colors)
    "chart_1":  "#00D4FF",
    "chart_2":  "#FF6B35",
    "chart_3":  "#FFD700",
    "chart_4":  "#48BB78",
    "chart_5":  "#9B59B6",
    "chart_6":  "#E74C3C",
    "chart_7":  "#1ABC9C",
    "chart_8":  "#F39C12",
    "chart_9":  "#3498DB",
    "chart_10": "#E91E63",
    "chart_11": "#8BC34A",
    "chart_12": "#FF9800",

    # Conference / Division
    "afc": "#CC0000",
    "nfc": "#003366",
}

CHART_PALETTE = [COLORS[f"chart_{i}"] for i in range(1, 13)]

# ── Plotly dark theme defaults ─────────────────────────────────────────────────
PLOTLY_LAYOUT = {
    "template": "plotly_dark",
    "paper_bgcolor": "rgba(0,0,0,0)",
    "plot_bgcolor": "rgba(30,30,30,0.5)",
    "font": {"color": "#F4F4F4", "family": "Inter, sans-serif"},
    "margin": {"t": 50, "b": 40, "l": 40, "r": 20},
    "legend": {
        "bgcolor": "rgba(30,30,30,0.8)",
        "bordercolor": "rgba(255,255,255,0.1)",
        "borderwidth": 1,
    },
    "xaxis": {
        "gridcolor": "rgba(255,255,255,0.07)",
        "zerolinecolor": "rgba(255,255,255,0.15)",
    },
    "yaxis": {
        "gridcolor": "rgba(255,255,255,0.07)",
        "zerolinecolor": "rgba(255,255,255,0.15)",
    },
}

# ── App settings ───────────────────────────────────────────────────────────────
SEASONS = [2021, 2022, 2023, 2024]
DEFAULT_SEASON = 2024
POSITIONS = ["QB", "RB", "WR", "TE"]
NFL_WEEKS = list(range(1, 19))

# ── CSS theme injection ────────────────────────────────────────────────────────
CUSTOM_CSS = """
<style>
/* Import Inter font */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

/* Hide default Streamlit hamburger menu footer */
#MainMenu {visibility: hidden;}
footer {visibility: hidden;}

/* Main container */
.main .block-container {
    padding-top: 1.5rem;
    padding-bottom: 2rem;
}

/* KPI card */
.kpi-card {
    background: linear-gradient(135deg, #1E2028 0%, #262730 100%);
    border: 1px solid rgba(0, 212, 255, 0.15);
    border-radius: 12px;
    padding: 20px 24px;
    text-align: center;
    box-shadow: 0 4px 15px rgba(0,0,0,0.3);
    transition: border-color 0.2s ease;
}
.kpi-card:hover {
    border-color: rgba(0, 212, 255, 0.40);
}
.kpi-label {
    font-size: 0.75rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: #A0AEC0;
    margin-bottom: 6px;
}
.kpi-value {
    font-size: 2rem;
    font-weight: 700;
    color: #F4F4F4;
    line-height: 1.1;
}
.kpi-delta {
    font-size: 0.8rem;
    margin-top: 4px;
}
.kpi-delta.positive { color: #48BB78; }
.kpi-delta.negative { color: #FC8181; }
.kpi-delta.neutral  { color: #A0AEC0; }

/* Insight / callout box */
.insight-box {
    background: rgba(0, 212, 255, 0.07);
    border-left: 3px solid #00D4FF;
    border-radius: 4px 8px 8px 4px;
    padding: 12px 16px;
    margin: 8px 0;
    color: #F4F4F4;
    font-size: 0.88rem;
    line-height: 1.55;
}
.insight-box.warning {
    background: rgba(236, 201, 75, 0.08);
    border-left-color: #ECC94B;
}
.insight-box.success {
    background: rgba(72, 187, 120, 0.08);
    border-left-color: #48BB78;
}
.insight-box.danger {
    background: rgba(252, 129, 129, 0.08);
    border-left-color: #FC8181;
}

/* Data source badge */
.data-badge {
    display: inline-block;
    padding: 3px 10px;
    border-radius: 20px;
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: 0.04em;
}
.data-badge.real {
    background: rgba(72,187,120,0.15);
    color: #48BB78;
    border: 1px solid rgba(72,187,120,0.3);
}
.data-badge.synthetic {
    background: rgba(236,201,75,0.15);
    color: #ECC94B;
    border: 1px solid rgba(236,201,75,0.3);
}

/* Section header */
.section-header {
    font-size: 1.1rem;
    font-weight: 600;
    color: #F4F4F4;
    padding-bottom: 6px;
    border-bottom: 1px solid rgba(255,255,255,0.08);
    margin-bottom: 12px;
}

/* Sidebar branding */
.sidebar-brand {
    text-align: center;
    padding: 10px 0 20px 0;
}
.sidebar-brand h1 {
    font-size: 1.4rem;
    font-weight: 700;
    color: #00D4FF;
    margin: 0;
}
.sidebar-brand p {
    font-size: 0.75rem;
    color: #718096;
    margin: 2px 0 0 0;
}

/* Plotly chart border */
.stPlotlyChart {
    border-radius: 10px;
    overflow: hidden;
}
</style>
"""
