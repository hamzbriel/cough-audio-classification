"""Charts shown in the app: the audio waveform and the two explanation charts."""

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from coughlab import SAMPLE_RATE

from .theme import color

# Enough points to look smooth without making the browser slow.
MAX_WAVEFORM_POINTS = 1800

# Names used in the timeline legend.
WET_SERIES = "Skor basah per frame"
COUGH_SERIES = "Skor “Cough” YAMNet"


def waveform(segment):
    """Amplitude of the selected audio over time."""
    step = max(1, len(segment) // MAX_WAVEFORM_POINTS)  # keep every n-th sample
    table = pd.DataFrame({
        "Waktu (detik)": np.arange(0, len(segment), step) / SAMPLE_RATE,
        "Amplitude": segment[::step],
    })
    st.line_chart(table, x="Waktu (detik)", y="Amplitude", height=145, color=color("accent"))


def timeline_table(analysis, offset):
    """Per-frame scores as a table; `offset` shifts times so they match the original recording."""
    window = analysis["frame_window_seconds"]
    return pd.DataFrame({
        "Mulai (detik)": [offset + frame["start"] for frame in analysis["timeline"]],
        "Selesai (detik)": [offset + frame["start"] + window for frame in analysis["timeline"]],
        "Skor basah": [frame["wet_score"] for frame in analysis["timeline"]],
        "Skor Cough YAMNet": [frame["cough_score"] for frame in analysis["timeline"]],
    })


def timeline(analysis, offset, threshold):
    """Line chart: where in the recording the frames sound wet, and where YAMNet hears a cough.

    Both scores share one 0–1 axis. Each point sits at the centre of its 0.96 s window.
    """
    table = timeline_table(analysis, offset)
    # Middle of each window, e.g. a 0.00–0.96 s frame is drawn at 0.48 s.
    table["Waktu (detik)"] = (table["Mulai (detik)"] + table["Selesai (detik)"]) / 2
    # "Long" format (one row per point and series) is what Altair needs for a legend.
    long = table.melt(
        id_vars=["Waktu (detik)", "Mulai (detik)", "Selesai (detik)"],
        value_vars=["Skor basah", "Skor Cough YAMNet"],
        var_name="Seri", value_name="Skor",
    ).replace({"Seri": {"Skor basah": WET_SERIES, "Skor Cough YAMNet": COUGH_SERIES}})

    # Fixed order so the wet score is always blue and the YAMNet score always grey.
    series = [WET_SERIES, COUGH_SERIES]
    lines = alt.Chart(long).mark_line(strokeWidth=2, point=alt.OverlayMarkDef(size=40, filled=True)).encode(
        x=alt.X("Waktu (detik):Q", title="Waktu (detik)"),
        y=alt.Y("Skor:Q", title="Skor (0–1)", scale=alt.Scale(domain=[0, 1])),
        color=alt.Color(
            "Seri:N", legend=alt.Legend(orient="top", title=None),
            scale=alt.Scale(domain=series, range=[color("wet"), color("text-muted")]),
        ),
        # A dashed line for the YAMNet score, so the two series differ by shape, not only colour.
        strokeDash=alt.StrokeDash("Seri:N", legend=None, scale=alt.Scale(domain=series, range=[[1, 0], [6, 4]])),
        tooltip=[
            alt.Tooltip("Seri:N"),
            alt.Tooltip("Mulai (detik):Q", format=".2f"),
            alt.Tooltip("Selesai (detik):Q", format=".2f"),
            alt.Tooltip("Skor:Q", format=".3f"),
        ],
    )
    # Horizontal dashed line at the threshold: points above it sound "wet".
    threshold_line = alt.Chart(pd.DataFrame({"Threshold": [threshold]})).mark_rule(
        strokeDash=[4, 4], color=color("text"), opacity=0.6
    ).encode(y="Threshold:Q")

    # Transparent background so the chart sits on the card colour instead of its own box.
    st.altair_chart((threshold_line + lines).properties(height=260, background="transparent"), use_container_width=True)


def top_classes(analysis):
    """Horizontal bars: the AudioSet classes YAMNet hears most in the clip."""
    table = pd.DataFrame(analysis["top_classes"]).rename(columns={"name": "Kelas AudioSet", "score": "Skor"})
    table["Sorot"] = table["Kelas AudioSet"].eq("Cough")  # highlight the class that matters here
    chart = alt.Chart(table).mark_bar(cornerRadiusEnd=4, height=18).encode(
        x=alt.X("Skor:Q", title="Skor rata-rata", scale=alt.Scale(domain=[0, max(0.05, table["Skor"].max())])),
        y=alt.Y("Kelas AudioSet:N", sort="-x", title=None),
        color=alt.Color(
            "Sorot:N", legend=None,
            scale=alt.Scale(domain=[True, False], range=[color("accent"), color("border-strong")]),
        ),
        tooltip=[alt.Tooltip("Kelas AudioSet:N"), alt.Tooltip("Skor:Q", format=".3f")],
    )
    st.altair_chart(chart.properties(height=40 * len(table), background="transparent"), use_container_width=True)
