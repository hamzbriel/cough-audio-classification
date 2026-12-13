"""Bagian 1 — sidebar: tema, pengaturan analisis, dan informasi model."""

import streamlit as st

from sections.state import DEFAULT_THRESHOLD, reset_settings
from ui import components
from ui.theme import theme_picker


def render_sidebar(config):
    """Menampilkan sidebar dan mengembalikan pengaturan yang dipilih."""
    with st.sidebar:
        components.brand()
        st.caption("Eksplorasi pola suara batuk")
        components.divider()
        theme_picker()
        components.divider()

        st.markdown("### Pengaturan analisis")
        threshold = st.slider(
            "Threshold prediksi wet", min_value=0.05, max_value=0.95,
            value=DEFAULT_THRESHOLD, step=0.01, key="threshold",
            help="Score wet ≥ threshold menghasilkan prediksi batuk basah."
        )
        st.caption("Threshold lebih rendah membuat model lebih mudah memilih wet. Nilai default: 0,50.")
        crop_enabled = st.toggle("Pilih bagian audio", value=False, key="crop_audio")
        st.caption("Aktifkan untuk menganalisis rentang waktu tertentu.")
        show_waveform = st.toggle("Tampilkan waveform", value=True)
        st.button("Reset parameter ke default", on_click=reset_settings, use_container_width=True)
        components.divider()

        st.markdown("**Model penelitian**")
        st.caption("YAMNet pretrained + Dense\n\nAudio mono · 16 kHz · mean pooling")
        with st.expander("Hasil pengujian notebook"):
            metrics = config["test_metrics"]
            st.write(f"Macro-F1: **{metrics['macro_f1']:.4f}**")
            st.write(f"Accuracy: **{metrics['accuracy']:.2%}**")
            st.caption(
                "338 rekaman test, dibagi per rekaman. Recall wet 49,37%. "
                "Hasil ini menggunakan audio utuh dan threshold 0,50."
            )
    return threshold, crop_enabled, show_waveform
