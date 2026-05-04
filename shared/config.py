from pathlib import Path

ROOT = Path(__file__).parent.parent

COLORS = {
    "primary": "#0F62FE",
    "success": "#24A148",
    "warning": "#F1C21B",
    "danger": "#DA1E28",
    "neutral": "#6F6F6F",
    "bg_dark": "#161616",
    "bg_card": "#1E1E1E",
    "bg_surface": "#262626",
    "text_primary": "#F4F4F4",
    "text_secondary": "#C6C6C6",
    "border": "#393939",
    # Domain colors
    "retail": "#6929C4",
    "nfl": "#005D5D",
    "credit": "#0043CE",
}

APP_CONFIG = {
    "retail": {
        "name": "Last Mile Fulfillment Analytics",
        "icon": "🚚",
        "color": COLORS["retail"],
    },
    "nfl": {
        "name": "NFL Analytics",
        "icon": "🏈",
        "color": COLORS["nfl"],
    },
    "credit": {
        "name": "Credit Risk & Performance",
        "icon": "💳",
        "color": COLORS["credit"],
    },
}
