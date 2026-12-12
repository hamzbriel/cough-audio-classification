"""CoughLab: Streamlit app that classifies a cough recording as dry or wet.

Streamlit reruns this file top to bottom on every click. The page is built
from four sections, each in its own file inside `sections/`:
    1. Sidebar      — theme, analysis settings, model information
    2. Input card   — upload or record audio, pick a segment, preview it
    3. Result card  — prediction, score bar and JSON export
    4. Explanation  — why the model gave this score (XAI from the notebook)

The model code lives in `coughlab/`; reusable page pieces live in `ui/`.
"""

import streamlit as st

from coughlab import read_config
from sections.audio_input import render_input
from sections.explanation import render_explanation
from sections.result import render_reading_guide, render_result
from sections.sidebar import render_sidebar
from sections.state import current_prediction
from ui import components
from ui.theme import apply_theme

# Must be the first Streamlit call: browser tab title, icon and full-width layout.
st.set_page_config(page_title="CoughLab · Klasifikasi suara batuk", page_icon="∿", layout="wide")
apply_theme()  # colours for light/dark mode + style.css

# 1. Sidebar: returns the settings the user picked.
threshold, crop_enabled, show_waveform = render_sidebar(read_config())
components.hero()

# 2 and 3. Two columns side by side: input on the left (wider), result on the right.
input_col, result_col = st.columns([1.3, 1], gap="large")
with input_col:
    selection = render_input(threshold, crop_enabled, show_waveform)
# The last result, but only if it still belongs to the audio shown now.
prediction = current_prediction(selection)
with result_col:
    render_result(selection, prediction, threshold, crop_enabled)
    render_reading_guide()

# 4. The explanation only makes sense once there is a result.
if prediction is not None:
    render_explanation(selection, prediction, threshold)

components.footnote()
