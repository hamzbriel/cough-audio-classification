import hashlib
import json
from datetime import datetime, timezone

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

st.markdown("""
<style>
html,body,[class*="css"],.stApp {font-family:'DM Sans',sans-serif;}
h1,h2,h3 {font-family:'Manrope',sans-serif!important;letter-spacing:-.04em;}
.block-container {max-width:1330px;padding:2.5rem 2.6rem 2rem;}
[data-testid="stHeader"] {background:transparent;}
[data-testid="stSidebar"] {background:#122F37;}
[data-testid="stSidebar"] * {color:#E6F0EF;}
[data-testid="stSidebar"] [data-baseweb="slider"] * {color:#D8F4EF;}
[data-testid="stSidebar"] .stButton button {background:#25474D;border-color:#537376;}
[data-testid="stSidebar"] .stButton button:hover {border-color:#A4DBCE;}
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] {opacity:.8;}
[data-testid="stVerticalBlockBorderWrapper"]>div {border-radius:18px;}
.stButton button {border-radius:10px;min-height:45px;font-weight:600;}
[data-testid="stBaseButton-primary"] {box-shadow:0 5px 14px #087F7420;}
[data-testid="stFileUploader"] section {background:#F6FAF9;border-radius:14px;border:1px dashed #9CBDB7;}
.brand {font-size:26px;font-weight:800;letter-spacing:-1px;margin-bottom:4px;}
.brand small {color:#90D7C7;font-size:13px;letter-spacing:1px;}
.side-rule {height:1px;background:#355159;margin:25px 0;}
.eyebrow {font-size:11px;font-weight:700;letter-spacing:1.7px;color:#087F74;margin-bottom:12px;}
.pill {display:inline-block;background:#DFEEE9;color:#166D61;padding:6px 12px;border-radius:30px;font-size:11px;font-weight:700;letter-spacing:.5px;}
.hero {background:linear-gradient(110deg,#E5F1EB,#EDF4F0 65%,#E0EDE8);padding:28px 30px;border:1px solid #D3E5DC;border-radius:22px;margin:19px 0 23px;position:relative;overflow:hidden;}
.hero h1 {font-size:38px;line-height:1.19;margin:0 0 12px;color:#153D36;max-width:530px;}
.hero p {color:#4C6861;margin:0;max-width:550px;font-size:14px;line-height:1.7;}
.hero-wave {position:absolute;right:20px;top:28px;width:28%;opacity:.75;}
.section-title {font-family:'Manrope',sans-serif;font-weight:800;font-size:19px;margin-bottom:4px;letter-spacing:-.5px;}
.section-subtitle {font-size:13px;color:#6A7D84;margin-bottom:18px;line-height:1.6;}
.step {font-size:10px;color:#088274;letter-spacing:1.7px;font-weight:700;margin-bottom:8px;}
.empty {text-align:center;padding:42px 14px 30px;color:#6C8084;}
.empty .circle {margin:0 auto 20px;width:88px;height:88px;border-radius:50%;border:1px solid #CAE0D9;display:flex;align-items:center;justify-content:center;background:#ECF5F0;font-size:31px;color:#087F74;}
.empty h3 {font-size:20px;color:#304D50;}
.empty p {font-size:13px;line-height:1.8;max-width:270px;margin:auto;}
.result-label {font-family:'Manrope',sans-serif;font-size:32px;font-weight:800;letter-spacing:-1px;color:#126C60;margin:8px 0;}
.result-label.wet {color:#325A86;}
.result-sub {font-size:13px;color:#667B80;line-height:1.7;}
.score-track {height:12px;background:#E6EFED;border-radius:10px;position:relative;margin:12px 0 8px;}
.score-fill {height:100%;background:#087F74;border-radius:10px;}
.score-threshold {position:absolute;top:-5px;width:2px;height:22px;background:#BA6F42;}
.score-labels {display:flex;justify-content:space-between;font-size:11px;color:#6F8085;}
.footnote {font-size:12px;color:#71858A;line-height:1.8;border-top:1px solid #DEE7E5;padding-top:17px;margin-top:25px;}
.mini-note {font-size:12px;color:#687E80;line-height:1.8;background:#F0F5F3;border-radius:10px;padding:12px 14px;}
@media(max-width:800px){.block-container{padding:1.5rem 1rem;}.hero{padding:24px;}.hero h1{font-size:30px;}.hero-wave{display:none;}}
</style>
""", unsafe_allow_html=True)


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
