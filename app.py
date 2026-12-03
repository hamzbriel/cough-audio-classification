import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from inference import (
    CoughPredictor, SAMPLE_RATE, decode_audio, label_from_score,
    prepare_waveform, read_config, select_segment, wav_bytes
)

st.set_page_config(
    page_title="CoughLab · Klasifikasi suara batuk",
    page_icon="🎙️",
    layout="wide"
)

# Tampilan dipisahkan dari alur aplikasi agar kode mudah dibaca.
style = (Path(__file__).resolve().parent / "style.css").read_text(encoding="utf-8")
st.markdown(f"<style>{style}</style>", unsafe_allow_html=True)


@st.cache_resource(show_spinner=False)
def load_predictor():
    return CoughPredictor()


def reset_settings():
    st.session_state["threshold"] = 0.5
    st.session_state["crop_audio"] = False


def reset_recording():
    st.session_state["microphone_generation"] = st.session_state.get("microphone_generation", 0) + 1
    for key in list(st.session_state):
        if key in {"last_prediction", "decode_key", "decoded_audio"} or key.startswith("range_"):
            del st.session_state[key]


# 1. Pengaturan analisis dan informasi model.
config = read_config()

with st.sidebar:
    st.markdown('<div class="brand">◉ CoughLab <small>/ AUDIO</small></div>', unsafe_allow_html=True)
    st.caption("Eksplorasi pola suara batuk")
    st.markdown('<div class="side-rule"></div>', unsafe_allow_html=True)
    st.markdown("### Pengaturan analisis")
    threshold = st.slider(
        "Threshold prediksi wet", min_value=0.05, max_value=0.95,
        value=0.5, step=0.01, key="threshold",
        help="Score wet ≥ threshold menghasilkan prediksi batuk basah."
    )
    st.caption("Threshold lebih rendah membuat model lebih mudah memilih wet. Nilai default: 0,50.")
    crop_enabled = st.toggle("Pilih bagian audio", value=False, key="crop_audio")
    st.caption("Aktifkan untuk menganalisis rentang waktu tertentu.")
    show_waveform = st.toggle("Tampilkan waveform", value=True)
    st.button("Reset parameter ke default", on_click=reset_settings, use_container_width=True)
    st.markdown('<div class="side-rule"></div>', unsafe_allow_html=True)
    st.markdown("**Model penelitian**")
    st.caption("YAMNet pretrained + Dense\n\nAudio mono · 16 kHz · mean pooling")
    with st.expander("Hasil pengujian notebook"):
        metrics = config["test_metrics"]
        st.write(f"Macro-F1: **{metrics['macro_f1']:.4f}**")
        st.write(f"Accuracy: **{metrics['accuracy']:.2%}**")
        st.caption("338 rekaman test, dibagi per rekaman. Recall wet 49,37%. Hasil ini menggunakan audio utuh dan threshold 0,50.")

st.markdown('<span class="pill">SUARA BATUK · DRY / WET</span>', unsafe_allow_html=True)
st.markdown("""
<div class="hero">
  <div class="eyebrow">DARI SUARA MENJADI POLA</div>
  <h1>Dengarkan batuk.<br>Kenali polanya.</h1>
  <p>Unggah atau rekam suara batuk, dengarkan ulang, lalu lihat prediksi batuk kering atau basah.</p>
  <svg class="hero-wave" viewBox="0 0 260 140" aria-hidden="true">
    <circle cx="130" cy="70" r="66" fill="#D1E6DB"/>
    <g stroke="#197969" stroke-width="5" stroke-linecap="round">
      <path d="M25 64v12m14-25v38m14-47v56m14-39v22m14-43v64m14-90v116m14-83v50m14-69v88m14-104v120m14-81v42m14-65v88m14-56v24m14-45v66m14-44v22m14-16v10"/>
    </g>
  </svg>
</div>
""", unsafe_allow_html=True)

input_col, result_col = st.columns([1.3, 1], gap="large")
audio = None
segment = None
source = None
signature = None
source_name = ""
start = 0.0
end = 0.0

# 2. Input audio, preprocessing, preview, lalu prediksi.
with input_col:
    with st.container(border=True):
        st.markdown('<div class="step">01 / SIAPKAN AUDIO</div><div class="section-title">Sumber suara</div><div class="section-subtitle">Gunakan rekaman batuk yang jelas dengan gangguan suara minimal.</div>', unsafe_allow_html=True)
        mode = st.radio("Sumber audio", ["Upload audio", "Rekam mikrofon"], horizontal=True, label_visibility="collapsed")
        if mode == "Upload audio":
            source = st.file_uploader(
                "Pilih file audio batuk",
                type=["wav", "webm", "ogg", "mp3", "m4a", "flac"],
                help="Maksimal 20 MB dan durasi 60 detik."
            )
        else:
            st.caption("Izinkan akses mikrofon di browser. Rekam sekitar 5–10 detik, lalu hentikan rekaman.")
            source = st.audio_input(
                "Rekam suara batuk", sample_rate=SAMPLE_RATE,
                key=f"microphone_{st.session_state.get('microphone_generation', 0)}"
            )
            st.button(
                "Reset rekaman", on_click=reset_recording,
                disabled=source is None, use_container_width=True,
                help="Hapus rekaman dan hasil analisis untuk merekam ulang."
            )

        if source is None:
            st.markdown('<div class="mini-note">Rekam di ruangan tenang. Beri jeda singkat di antara suara batuk, dan hindari berbicara selama rekaman.</div>', unsafe_allow_html=True)
        else:
            source_name = source.name
            raw_bytes = source.getvalue()
            source_hash = hashlib.sha256(raw_bytes).hexdigest()
            decode_key = (source_hash, source_name)
            try:
                if st.session_state.get("decode_key") != decode_key:
                    audio = decode_audio(raw_bytes, source_name)
                    st.session_state["decoded_audio"] = audio
                    st.session_state["decode_key"] = decode_key
                else:
                    audio = st.session_state["decoded_audio"]

                duration = len(audio) / SAMPLE_RATE
                end = duration
                st.caption(f"{source_name} · {duration:.2f} detik · mono 16 kHz")
                if crop_enabled:
                    start, end = st.slider(
                        "Rentang analisis (detik)", min_value=0.0, max_value=float(duration),
                        value=(0.0, float(duration)), step=0.01,
                        key=f"range_{source_hash[:16]}"
                    )
                segment = select_segment(audio, start, end)
                segment = prepare_waveform(segment)
                signature = (source_hash, round(start, 6), round(end, 6))

                st.markdown("**Preview audio sebelum analisis**")
                st.audio(wav_bytes(segment), format="audio/wav")
                if show_waveform:
                    step = max(1, len(segment) // 1800)
                    waveform_table = pd.DataFrame({
                        "Waktu (detik)": np.arange(0, len(segment), step) / SAMPLE_RATE,
                        "Amplitude": segment[::step]
                    })
                    st.line_chart(
                        waveform_table, x="Waktu (detik)", y="Amplitude",
                        height=145, color="#087F74"
                    )
                if len(segment) / SAMPLE_RATE > 10.1:
                    st.info("Audio lebih panjang dari rekaman pada data pelatihan. Anda dapat memilih bagian batuk sekitar 5–10 detik.")
                if crop_enabled or threshold != 0.5:
                    st.caption("Parameter telah diubah. Metrik notebook berlaku untuk audio utuh dan threshold 0,50.")
            except (ValueError, OSError, RuntimeError) as error:
                st.error(str(error))
                segment = None
                signature = None

        run_analysis = st.button(
            "Analisis suara batuk", type="primary",
            disabled=segment is None, use_container_width=True
        )
        if run_analysis:
            try:
                with st.spinner("Memuat model dan membaca pola suara…"):
                    prediction = load_predictor().predict(segment)
                st.session_state["last_prediction"] = {
                    "signature": signature,
                    **prediction
                }
            except Exception as error:
                st.session_state.pop("last_prediction", None)
                st.error("Analisis belum berhasil. Pastikan paket model dan dependensi sudah terpasang lengkap.")
                with st.expander("Detail kesalahan"):
                    st.code(str(error))

# 3. Tampilkan label berdasarkan score dan threshold, lalu ekspor hasil.
with result_col:
    with st.container(border=True):
        st.markdown('<div class="step">02 / HASIL ANALISIS</div><div class="section-title">Prediksi jenis batuk</div><div class="section-subtitle">Hasil mengikuti audio dan parameter yang sedang dipilih.</div>', unsafe_allow_html=True)
        last_prediction = st.session_state.get("last_prediction")
        current_result = (
            last_prediction is not None
            and signature is not None
            and last_prediction["signature"] == signature
        )
        if not current_result:
            st.markdown('<div class="empty"><div class="circle">∿</div><h3>Siap mendengarkan</h3><p>Siapkan audio di sebelah kiri, dengarkan ulang, lalu pilih <b>Analisis suara batuk</b>.</p></div>', unsafe_allow_html=True)
        else:
            score = last_prediction["wet_score"]
            label = label_from_score(score, threshold)
            title = "Batuk basah" if label == "wet" else "Batuk kering"
            st.markdown(f'<span class="pill">PREDIKSI MODEL</span><div class="result-label {label}">{title}</div>', unsafe_allow_html=True)
            st.markdown('<div class="result-sub">Klasifikasi pola suara dari rekaman yang Anda pilih.</div>', unsafe_allow_html=True)
            st.divider()
            left, right = st.columns(2)
            left.metric("Wet score", f"{score:.3f}")
            right.metric("Threshold wet", f"{threshold:.2f}")
            st.markdown(f'<div class="score-track"><div class="score-fill" style="width:{score * 100:.3f}%"></div><div class="score-threshold" style="left:{threshold * 100:.3f}%"></div></div><div class="score-labels"><span>0 · arah dry</span><span>arah wet · 1</span></div>', unsafe_allow_html=True)
            st.caption("Garis jingga menunjukkan threshold. Score ≥ threshold diprediksi wet. Score ini belum dikalibrasi sebagai probabilitas klinis.")
            if abs(score - threshold) < 0.1:
                st.info("Score dekat dengan threshold. Perubahan kecil pada parameter dapat mengubah label.")
            st.markdown(f"**Audio dianalisis:** {end - start:.2f} detik")
            if crop_enabled:
                st.caption(f"Rentang {start:.2f}–{end:.2f} detik dari rekaman asli.")
            if threshold != 0.5:
                st.caption("Label dihitung ulang menggunakan threshold pilihan Anda; score model tetap sama.")
            export = {
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "filename": source_name,
                "prediction": label,
                "wet_score": score,
                "threshold": threshold,
                "audio_segment": {"start_seconds": start, "end_seconds": end},
                "sample_rate": SAMPLE_RATE,
                "model": "YAMNet + Dense",
                "frames": last_prediction["frames"],
                "experimental_settings": crop_enabled or threshold != 0.5,
                "note": "Prediksi eksperimen, bukan diagnosis medis."
            }
            st.download_button(
                "Unduh hasil analisis · JSON",
                data=json.dumps(export, indent=2, ensure_ascii=False),
                file_name="coughlab_result.json",
                mime="application/json",
                use_container_width=True
            )
    with st.expander("Cara membaca hasil"):
        st.write("**Dry** berarti pola batuk kering; **wet** berarti pola batuk basah menurut classifier yang dilatih pada anotasi dokter COUGHVID.")
        st.write("Aplikasi mengasumsikan input berisi batuk. Suara bicara, musik, dan noise belum otomatis ditolak sebagai non-batuk.")
        st.write("Perubahan rentang audio memerlukan analisis ulang. Perubahan threshold langsung menghitung ulang label dari score yang sama.")

st.markdown('<div class="footnote"><b>Prototipe penelitian.</b> Prediksi ini bukan diagnosis medis. Pada test notebook, model mengenali 39 dari 79 rekaman wet. Gunakan hasil untuk eksplorasi model, bukan untuk menentukan kondisi kesehatan.</div>', unsafe_allow_html=True)
