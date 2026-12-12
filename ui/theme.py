"""Design tokens for the custom HTML parts of the app.

Streamlit colours its own widgets from `.streamlit/config.toml`. The custom
parts (hero, result label, score bar, explanation charts) use the colours
below. They are written to CSS variables (`--color-...`) so `style.css` never
contains a hard-coded colour, and each theme gets its own values.
"""

import json
from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components

STYLE_FILE = Path(__file__).resolve().parents[1] / "style.css"

# One entry per token: (light mode value, dark mode value).
# Text colours meet a 4.5:1 contrast ratio on their background (WCAG AA).
TOKENS = {
    # Light mode: a soft grey page so the white cards stand out.
    "bg": ("#F1F5F9", "#0B1120"),
    "card": ("#FFFFFF", "#111A2E"),
    "surface": ("#F8FAFC", "#111A2E"),
    "text": ("#0F172A", "#E2E8F0"),
    "text-muted": ("#334155", "#94A3B8"),
    "border": ("#CBD5E1", "#26324D"),
    "border-strong": ("#64748B", "#475569"),
    "accent": ("#2563EB", "#60A5FA"),
    # Class colours: amber = dry, blue = wet.
    "dry": ("#B45309", "#FBBF24"),
    "dry-soft": ("#FEF3C7", "#3A2A0A"),
    "wet": ("#1D4ED8", "#60A5FA"),
    "wet-soft": ("#DBEAFE", "#102449"),
}


# Theme choices shown to the user → the theme name Streamlit stores in the browser.
THEME_CHOICES = {"Sistem": "System", "Terang": "Light", "Gelap": "Dark"}
# Browser storage key where Streamlit remembers the chosen theme.
THEME_STORAGE_KEY = "stActiveTheme-/-v2"


def theme_picker():
    """Sistem / Terang / Gelap switch.

    Streamlit only reads the theme when the page loads, so the switch saves the
    choice in the browser (the same place Streamlit's own Settings menu uses)
    and reloads the page. The choice is also kept in the URL (?tema=Gelap) so
    the switch shows the right option after the reload.
    """
    current = st.query_params.get("tema", "Sistem")
    if current not in THEME_CHOICES:
        current = "Sistem"
    choice = st.segmented_control(
        "Tema tampilan", list(THEME_CHOICES), default=current, key="theme_choice",
        help="Sistem mengikuti pengaturan terang/gelap komputer Anda."
    )
    if choice and choice != current:
        st.query_params["tema"] = choice
        # Streamlit stores the theme as a JSON string ("Dark" with quotes); dumping twice
        # gives a JavaScript string literal containing that JSON string.
        stored_value = json.dumps(json.dumps(THEME_CHOICES[choice]))
        # A tiny invisible script: save the theme in the page's storage, then reload the page.
        components.html(
            f"<script>window.parent.localStorage.setItem('{THEME_STORAGE_KEY}', {stored_value});"
            "window.parent.location.reload();</script>",
            height=0,
        )


def is_dark_mode():
    """True when the user is viewing the app in Streamlit's dark theme."""
    return st.context.theme.type == "dark"


def color(name):
    """Return one token for the active theme, e.g. color("wet") → "#1D4ED8"."""
    light, dark = TOKENS[name]
    return dark if is_dark_mode() else light


def apply_theme():
    """Inject the CSS variables for the active theme, then the shared stylesheet."""
    # e.g. "--color-wet: #1D4ED8;" — style.css then uses var(--color-wet).
    variables = "\n".join(f"  --color-{name}: {color(name)};" for name in TOKENS)
    stylesheet = STYLE_FILE.read_text(encoding="utf-8")
    st.markdown(f"<style>\n:root {{\n{variables}\n}}\n{stylesheet}\n</style>", unsafe_allow_html=True)
