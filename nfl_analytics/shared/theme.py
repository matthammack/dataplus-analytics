"""
Shared UI helpers: apply_theme, kpi_card, insight_box, data_source_badge.
All pages import from here for consistent styling.
"""

import streamlit as st
from shared.config import CUSTOM_CSS, COLORS, PLOTLY_LAYOUT
import plotly.graph_objects as go
import plotly.io as pio


def apply_theme() -> None:
    """Inject custom CSS into the Streamlit app. Call once per page."""
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


def kpi_card(label: str, value: str, delta: str = "", delta_type: str = "neutral") -> str:
    """
    Return HTML for a KPI metric card.

    Parameters
    ----------
    label : short descriptive label
    value : formatted value string (e.g. "24.6", "$1.2M")
    delta : optional change string (e.g. "+2.1 vs 2023")
    delta_type : 'positive' | 'negative' | 'neutral'
    """
    delta_html = ""
    if delta:
        delta_html = f'<div class="kpi-delta {delta_type}">{delta}</div>'

    return f"""
    <div class="kpi-card">
        <div class="kpi-label">{label}</div>
        <div class="kpi-value">{value}</div>
        {delta_html}
    </div>
    """


def render_kpi_row(cards: list) -> None:
    """
    Render a row of KPI cards.

    Parameters
    ----------
    cards : list of dicts with keys: label, value, delta (opt), delta_type (opt)
    """
    cols = st.columns(len(cards))
    for col, card in zip(cols, cards):
        html = kpi_card(
            label=card["label"],
            value=card["value"],
            delta=card.get("delta", ""),
            delta_type=card.get("delta_type", "neutral"),
        )
        col.markdown(html, unsafe_allow_html=True)


def insight_box(text: str, style: str = "info") -> None:
    """
    Render an insight/callout box.

    Parameters
    ----------
    text : markdown-formatted text
    style : 'info' | 'warning' | 'success' | 'danger'
    """
    css_class = "insight-box"
    if style in ("warning", "success", "danger"):
        css_class += f" {style}"
    st.markdown(f'<div class="{css_class}">{text}</div>', unsafe_allow_html=True)


def data_source_badge(is_real: bool) -> None:
    """Render a small badge indicating real vs synthetic data."""
    if is_real:
        html = '<span class="data-badge real">Live Data via nfl-data-py</span>'
    else:
        html = '<span class="data-badge synthetic">Synthetic Data (seed=42)</span>'
    st.markdown(html, unsafe_allow_html=True)


def section_header(title: str) -> None:
    """Render a styled section header."""
    st.markdown(f'<div class="section-header">{title}</div>', unsafe_allow_html=True)


def apply_plotly_defaults(fig: go.Figure, height: int = 400,
                           title: str = "") -> go.Figure:
    """Apply standard dark theme settings to a Plotly figure."""
    update_kwargs = {
        "template": PLOTLY_LAYOUT["template"],
        "paper_bgcolor": PLOTLY_LAYOUT["paper_bgcolor"],
        "plot_bgcolor": PLOTLY_LAYOUT["plot_bgcolor"],
        "font": PLOTLY_LAYOUT["font"],
        "margin": PLOTLY_LAYOUT["margin"],
        "legend": PLOTLY_LAYOUT["legend"],
        "height": height,
    }
    if title:
        update_kwargs["title"] = {
            "text": title,
            "font": {"size": 15, "color": COLORS["text_primary"]},
            "x": 0.01,
        }
    fig.update_layout(**update_kwargs)
    fig.update_xaxes(**PLOTLY_LAYOUT["xaxis"])
    fig.update_yaxes(**PLOTLY_LAYOUT["yaxis"])
    return fig


def sidebar_branding(subtitle: str = "NFL Analytics Platform") -> None:
    """Render the app branding in the sidebar."""
    st.sidebar.markdown(
        f"""
        <div class="sidebar-brand">
            <h1>🏈 NFL Analytics</h1>
            <p>{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.sidebar.divider()
