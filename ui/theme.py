"""Design tokens for the custom HTML parts of the app.

Streamlit colours its own widgets from `.streamlit/config.toml`. The custom
parts (hero, result label, score bar, explanation charts) use the colours
below. They are written to CSS variables (`--color-...`) so `style.css` never
contains a hard-coded colour, and each theme gets its own values.
"""

from pathlib import Path

import streamlit as st

STYLE_FILE = Path(__file__).resolve().parents[1] / "style.css"

# One entry per token: (light mode value, dark mode value).
# Text colours meet a 4.5:1 contrast ratio on their background (WCAG AA).
TOKENS = {
    "bg": ("#FFFFFF", "#0B1120"),
    "surface": ("#F8FAFC", "#111A2E"),
    "text": ("#0F172A", "#E2E8F0"),
    "text-muted": ("#475569", "#94A3B8"),
    "border": ("#E2E8F0", "#26324D"),
    "border-strong": ("#94A3B8", "#475569"),
    "accent": ("#2563EB", "#60A5FA"),
    # Class colours: amber = dry, blue = wet.
    "dry": ("#B45309", "#FBBF24"),
    "dry-soft": ("#FEF3C7", "#3A2A0A"),
    "wet": ("#1D4ED8", "#60A5FA"),
    "wet-soft": ("#DBEAFE", "#102449"),
}


def is_dark_mode():
    """True when the user is viewing the app in Streamlit's dark theme."""
    return st.context.theme.type == "dark"


def color(name):
    """Return one token for the active theme, e.g. color("wet") → "#1D4ED8"."""
    light, dark = TOKENS[name]
    return dark if is_dark_mode() else light


def apply_theme():
    """Inject the CSS variables for the active theme, then the shared stylesheet."""
    variables = "\n".join(f"  --color-{name}: {color(name)};" for name in TOKENS)
    stylesheet = STYLE_FILE.read_text(encoding="utf-8")
    st.markdown(f"<style>\n:root {{\n{variables}\n}}\n{stylesheet}\n</style>", unsafe_allow_html=True)
