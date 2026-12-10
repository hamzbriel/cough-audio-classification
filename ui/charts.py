"""Charts shown in the app, using Streamlit's built-in chart functions."""

import numpy as np
import pandas as pd
import streamlit as st

from coughlab import SAMPLE_RATE

from .theme import color

# Enough points to look smooth without making the browser slow.
MAX_WAVEFORM_POINTS = 1800


def waveform(segment):
    """Amplitude of the selected audio over time."""
    step = max(1, len(segment) // MAX_WAVEFORM_POINTS)  # keep every n-th sample
    table = pd.DataFrame({
        "Waktu (detik)": np.arange(0, len(segment), step) / SAMPLE_RATE,
        "Amplitude": segment[::step],
    })
    st.line_chart(table, x="Waktu (detik)", y="Amplitude", height=145, color=color("accent"))
