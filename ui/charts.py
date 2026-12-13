"""Grafik di aplikasi: gelombang audio dan dua grafik penjelasan."""

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from coughlab import SAMPLE_RATE

from .theme import color

# Cukup banyak titik supaya terlihat halus tanpa membuat browser lambat.
MAX_WAVEFORM_POINTS = 1800

# Nama yang dipakai di legenda timeline.
WET_SERIES = "Skor basah per frame"
COUGH_SERIES = "Skor “Cough” YAMNet"


def waveform(segment):
    """Amplitudo audio terpilih sepanjang waktu."""
    step = max(1, len(segment) // MAX_WAVEFORM_POINTS)  # ambil setiap sampel ke-n
    table = pd.DataFrame({
        "Waktu (detik)": np.arange(0, len(segment), step) / SAMPLE_RATE,
        "Amplitude": segment[::step],
    })
    st.line_chart(table, x="Waktu (detik)", y="Amplitude", height=145, color=color("accent"))


def timeline_table(analysis, offset):
    """Skor per frame sebagai tabel; `offset` menggeser waktu supaya sesuai rekaman asli."""
    window = analysis["frame_window_seconds"]
    return pd.DataFrame({
        "Mulai (detik)": [offset + frame["start"] for frame in analysis["timeline"]],
        "Selesai (detik)": [offset + frame["start"] + window for frame in analysis["timeline"]],
        "Skor basah": [frame["wet_score"] for frame in analysis["timeline"]],
        "Skor Cough YAMNet": [frame["cough_score"] for frame in analysis["timeline"]],
    })


def timeline(analysis, offset, threshold):
    """Grafik garis: bagian rekaman mana yang terdengar basah, dan di mana YAMNet mendengar batuk.

    Kedua skor memakai satu sumbu 0–1. Setiap titik diletakkan di tengah jendela 0,96 detiknya.
    """
    table = timeline_table(analysis, offset)
    # Tengah setiap jendela, misalnya frame 0,00–0,96 detik digambar di 0,48 detik.
    table["Waktu (detik)"] = (table["Mulai (detik)"] + table["Selesai (detik)"]) / 2
    # Format "panjang" (satu baris per titik dan seri) dibutuhkan Altair untuk membuat legenda.
    long = table.melt(
        id_vars=["Waktu (detik)", "Mulai (detik)", "Selesai (detik)"],
        value_vars=["Skor basah", "Skor Cough YAMNet"],
        var_name="Seri", value_name="Skor",
    ).replace({"Seri": {"Skor basah": WET_SERIES, "Skor Cough YAMNet": COUGH_SERIES}})

    # Urutan tetap supaya skor basah selalu biru dan skor YAMNet selalu abu-abu.
    series = [WET_SERIES, COUGH_SERIES]
    lines = alt.Chart(long).mark_line(strokeWidth=2, point=alt.OverlayMarkDef(size=40, filled=True)).encode(
        x=alt.X("Waktu (detik):Q", title="Waktu (detik)"),
        y=alt.Y("Skor:Q", title="Skor (0–1)", scale=alt.Scale(domain=[0, 1])),
        color=alt.Color(
            "Seri:N", legend=alt.Legend(orient="top", title=None),
            scale=alt.Scale(domain=series, range=[color("wet"), color("text-muted")]),
        ),
        # Garis putus-putus untuk skor YAMNet, jadi kedua seri dibedakan bentuk, bukan hanya warna.
        strokeDash=alt.StrokeDash("Seri:N", legend=None, scale=alt.Scale(domain=series, range=[[1, 0], [6, 4]])),
        tooltip=[
            alt.Tooltip("Seri:N"),
            alt.Tooltip("Mulai (detik):Q", format=".2f"),
            alt.Tooltip("Selesai (detik):Q", format=".2f"),
            alt.Tooltip("Skor:Q", format=".3f"),
        ],
    )
    # Garis putus-putus mendatar di threshold: titik di atasnya terdengar "basah".
    threshold_line = alt.Chart(pd.DataFrame({"Threshold": [threshold]})).mark_rule(
        strokeDash=[4, 4], color=color("text"), opacity=0.6
    ).encode(y="Threshold:Q")

    # Latar transparan supaya grafik menyatu dengan warna kartu, bukan kotak tersendiri.
    st.altair_chart((threshold_line + lines).properties(height=260, background="transparent"), use_container_width=True)


def top_classes(analysis):
    """Bar mendatar: kelas AudioSet yang paling banyak didengar YAMNet di klip ini."""
    table = pd.DataFrame(analysis["top_classes"]).rename(columns={"name": "Kelas AudioSet", "score": "Skor"})
    table["Sorot"] = table["Kelas AudioSet"].eq("Cough")  # sorot kelas yang paling penting di sini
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
