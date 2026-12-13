"""Bagian 3 — kartu hasil: label, bar skor, ekspor, dan cara membacanya."""

import json
from datetime import datetime, timezone

import streamlit as st

from coughlab import SAMPLE_RATE, label_from_score
from sections.state import DEFAULT_THRESHOLD
from ui import components

# Skor yang lebih dekat dari nilai ini ke threshold ditandai sebagai belum pasti.
UNCERTAIN_MARGIN = 0.1


def build_export(selection, prediction, label, threshold, crop_enabled):
    """Semua yang dibutuhkan untuk mereproduksi hasil ini, sebagai dict siap JSON."""
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "filename": selection["name"],
        "prediction": label,
        "wet_score": prediction["wet_score"],
        "threshold": threshold,
        "audio_segment": {"start_seconds": selection["start"], "end_seconds": selection["end"]},
        "sample_rate": SAMPLE_RATE,
        "model": "YAMNet + Dense",
        "frames": prediction["frames"],
        "explanation": {
            "cough_score": prediction["cough_score"],
            "silence_score": prediction["silence_score"],
            "top_classes": prediction["top_classes"],
            "timeline": prediction["timeline"],
        },
        "experimental_settings": crop_enabled or threshold != DEFAULT_THRESHOLD,
        "note": "Prediksi eksperimen, bukan diagnosis medis."
    }


def render_result(selection, prediction, threshold, crop_enabled):
    """Menampilkan kartu hasil."""
    with st.container(border=True, key="card_result"):
        components.section_header(
            "02 / Hasil analisis", "Prediksi jenis batuk",
            "Hasil mengikuti audio dan parameter yang sedang dipilih."
        )
        if prediction is None:
            components.empty_result()
            return

        score = prediction["wet_score"]
        # Label dihitung ulang dari skor tersimpan, jadi menggeser threshold tidak perlu analisis ulang.
        label = label_from_score(score, threshold)
        components.result_label(label)
        st.divider()

        left, right = st.columns(2)
        left.metric("Wet score", f"{score:.3f}")
        right.metric("Threshold wet", f"{threshold:.2f}")
        components.score_bar(score, threshold, label)
        st.caption(
            "Garis vertikal menunjukkan threshold. Score ≥ threshold diprediksi wet. "
            "Score ini belum dikalibrasi sebagai probabilitas klinis."
        )
        if abs(score - threshold) < UNCERTAIN_MARGIN:
            st.info("Score dekat dengan threshold. Perubahan kecil pada parameter dapat mengubah label.")

        start, end = selection["start"], selection["end"]
        st.markdown(f"**Audio dianalisis:** {end - start:.2f} detik")
        if crop_enabled:
            st.caption(f"Rentang {start:.2f}–{end:.2f} detik dari rekaman asli.")
        if threshold != DEFAULT_THRESHOLD:
            st.caption("Label dihitung ulang menggunakan threshold pilihan Anda; score model tetap sama.")

        # json.dumps mengubah dict menjadi teks; ensure_ascii=False menjaga karakter seperti "–" tetap terbaca.
        st.download_button(
            "Unduh hasil analisis · JSON",
            data=json.dumps(build_export(selection, prediction, label, threshold, crop_enabled), indent=2, ensure_ascii=False),
            file_name="coughlab_result.json",
            mime="application/json",
            use_container_width=True
        )


def render_reading_guide():
    """Penjelasan singkat cara membaca hasil."""
    with st.expander("Cara membaca hasil"):
        st.write("**Dry** berarti pola batuk kering; **wet** berarti pola batuk basah menurut classifier yang dilatih pada anotasi dokter COUGHVID.")
        st.write("Aplikasi mengasumsikan input berisi batuk. Suara bicara, musik, dan noise belum otomatis ditolak sebagai non-batuk.")
        st.write("Perubahan rentang audio memerlukan analisis ulang. Perubahan threshold langsung menghitung ulang label dari score yang sama.")
