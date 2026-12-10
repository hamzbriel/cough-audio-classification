"""CoughLab: Streamlit app that classifies a cough recording as dry or wet.

How the page works (Streamlit reruns this file top to bottom on every click):
    1. Sidebar   — analysis settings and model information
    2. Left card — upload or record audio, pick a segment, preview it
    3. Right card — prediction, score bar and JSON export
    4. Explanation — why the model gave this score (XAI from the notebook)

The model code lives in the `coughlab` package; page pieces live in `ui/`.
"""

import hashlib
import json
from datetime import datetime, timezone

import streamlit as st

from coughlab import (
    CoughPredictor, SAMPLE_RATE, decode_audio, label_from_score,
    prepare_waveform, read_config, select_segment, wav_bytes
)
from ui import charts, components
from ui.theme import apply_theme, theme_picker

DEFAULT_THRESHOLD = 0.5
# Scores closer than this to the threshold are flagged as uncertain.
UNCERTAIN_MARGIN = 0.1
# Below this average "Cough" score the clip probably holds little audible coughing.
LOW_COUGH_SCORE = 0.1
# Above this average "Silence" score much of the clip is quiet.
HIGH_SILENCE_SCORE = 0.3
# COUGHVID training clips are at most ~10 s; longer input is unlike the training data.
TRAINING_CLIP_SECONDS = 10.1
AUDIO_FORMATS = ["wav", "webm", "ogg", "mp3", "m4a", "flac"]

st.set_page_config(page_title="CoughLab · Klasifikasi suara batuk", page_icon="∿", layout="wide")
apply_theme()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

@st.cache_resource(show_spinner=False)
def load_predictor():
    """Load YAMNet and the Dense head once; Streamlit keeps it between reruns."""
    return CoughPredictor()


def reset_settings():
    """Button callback: put the sidebar settings back to their defaults."""
    st.session_state["threshold"] = DEFAULT_THRESHOLD
    st.session_state["crop_audio"] = False


def reset_recording():
    """Button callback: forget the recording and its result, keep the settings.

    Changing the microphone widget's key makes Streamlit create a fresh, empty recorder.
    """
    st.session_state["microphone_generation"] = st.session_state.get("microphone_generation", 0) + 1
    for key in list(st.session_state):
        if key in {"last_prediction", "decode_key", "decoded_audio"} or key.startswith("range_"):
            del st.session_state[key]


def decode_cached(raw_bytes, name):
    """Decode the upload once and reuse it on later reruns (decoding runs FFmpeg)."""
    decode_key = (hashlib.sha256(raw_bytes).hexdigest(), name)
    if st.session_state.get("decode_key") != decode_key:
        st.session_state["decoded_audio"] = decode_audio(raw_bytes, name)
        st.session_state["decode_key"] = decode_key
    return st.session_state["decoded_audio"], decode_key[0]


# ---------------------------------------------------------------------------
# 1. Sidebar: settings and model information
# ---------------------------------------------------------------------------

def render_sidebar(config):
    """Draw the sidebar and return the chosen settings."""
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


# ---------------------------------------------------------------------------
# 2. Left card: audio input, segment, preview and the analysis button
# ---------------------------------------------------------------------------

def render_input(threshold, crop_enabled, show_waveform):
    """Draw the input card and return the prepared audio (or None) with its details."""
    selection = {"segment": None, "signature": None, "name": "", "start": 0.0, "end": 0.0}

    with st.container(border=True):
        components.section_header(
            "01 / Siapkan audio", "Sumber suara",
            "Gunakan rekaman batuk yang jelas dengan gangguan suara minimal."
        )
        mode = st.radio("Sumber audio", ["Upload audio", "Rekam mikrofon"], horizontal=True, label_visibility="collapsed")
        if mode == "Upload audio":
            source = st.file_uploader(
                "Pilih file audio batuk", type=AUDIO_FORMATS,
                help="Maksimal 20 MB dan durasi 60 detik."
            )
        else:
            st.caption("Izinkan akses mikrofon di browser. Rekam sekitar 5–10 detik, lalu hentikan rekaman.")
            # A new key after "Reset rekaman" gives an empty recorder.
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
            components.note(
                "Rekam di ruangan tenang. Beri jeda singkat di antara suara batuk, "
                "dan hindari berbicara selama rekaman."
            )
        else:
            try:
                audio, source_hash = decode_cached(source.getvalue(), source.name)
                duration = len(audio) / SAMPLE_RATE
                start, end = 0.0, duration
                components.file_caption(source.name, duration)
                if crop_enabled:
                    start, end = st.slider(
                        "Rentang analisis (detik)", min_value=0.0, max_value=float(duration),
                        value=(0.0, float(duration)), step=0.01, key=f"range_{source_hash[:16]}"
                    )
                # Same preprocessing as the notebook: cut the segment, then scale only if the peak > 1.
                segment = prepare_waveform(select_segment(audio, start, end))

                st.markdown("**Preview audio sebelum analisis**")
                st.audio(wav_bytes(segment), format="audio/wav")
                if show_waveform:
                    charts.waveform(segment)
                if len(segment) / SAMPLE_RATE > TRAINING_CLIP_SECONDS:
                    st.info("Audio lebih panjang dari rekaman pada data pelatihan. Anda dapat memilih bagian batuk sekitar 5–10 detik.")
                if crop_enabled or threshold != DEFAULT_THRESHOLD:
                    st.caption("Parameter telah diubah. Metrik notebook berlaku untuk audio utuh dan threshold 0,50.")

                selection.update(
                    segment=segment, name=source.name, start=start, end=end,
                    # Identifies "this file + this segment"; a stored result is shown only if it matches.
                    signature=(source_hash, round(start, 6), round(end, 6)),
                )
            except (ValueError, OSError, RuntimeError) as error:
                st.error(str(error))

        run_analysis = st.button(
            "Analisis suara batuk", type="primary",
            disabled=selection["segment"] is None, use_container_width=True
        )
        if run_analysis:
            analyze(selection)
    return selection


def analyze(selection):
    """Run the model on the selected segment and store the result in the session."""
    try:
        with st.spinner("Memuat model dan membaca pola suara…"):
            # analyze() returns the score plus the per-frame and AudioSet explanations.
            prediction = load_predictor().analyze(selection["segment"])
        st.session_state["last_prediction"] = {"signature": selection["signature"], **prediction}
    except Exception as error:  # show any failure on the page instead of crashing the app
        st.session_state.pop("last_prediction", None)
        st.error("Analisis belum berhasil. Pastikan paket model dan dependensi sudah terpasang lengkap.")
        with st.expander("Detail kesalahan"):
            st.code(str(error))


# ---------------------------------------------------------------------------
# 3. Right card: prediction, score bar and export
# ---------------------------------------------------------------------------

def current_prediction(selection):
    """The stored result, but only if it belongs to the audio and segment shown now."""
    prediction = st.session_state.get("last_prediction")
    if prediction is None or selection["signature"] is None:
        return None
    return prediction if prediction["signature"] == selection["signature"] else None


def build_export(selection, prediction, label, threshold, crop_enabled):
    """Everything needed to reproduce this result, as a JSON-ready dict."""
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
    """Draw the result card."""
    with st.container(border=True):
        components.section_header(
            "02 / Hasil analisis", "Prediksi jenis batuk",
            "Hasil mengikuti audio dan parameter yang sedang dipilih."
        )
        if prediction is None:
            components.empty_result()
            return

        score = prediction["wet_score"]
        # The label is recomputed from the stored score, so moving the threshold needs no new analysis.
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

        st.download_button(
            "Unduh hasil analisis · JSON",
            data=json.dumps(build_export(selection, prediction, label, threshold, crop_enabled), indent=2, ensure_ascii=False),
            file_name="coughlab_result.json",
            mime="application/json",
            use_container_width=True
        )


def render_reading_guide():
    """Short explanation of how to interpret the result."""
    with st.expander("Cara membaca hasil"):
        st.write("**Dry** berarti pola batuk kering; **wet** berarti pola batuk basah menurut classifier yang dilatih pada anotasi dokter COUGHVID.")
        st.write("Aplikasi mengasumsikan input berisi batuk. Suara bicara, musik, dan noise belum otomatis ditolak sebagai non-batuk.")
        st.write("Perubahan rentang audio memerlukan analisis ulang. Perubahan threshold langsung menghitung ulang label dari score yang sama.")


# ---------------------------------------------------------------------------
# 4. Explanation: why the model gave this score
# ---------------------------------------------------------------------------

def render_explanation(selection, prediction, threshold):
    """The two XAI views from the training notebook, below the main cards."""
    st.markdown("### Mengapa model memberi skor ini?")
    st.caption("Dua penjelasan dari notebook pelatihan: skor per potongan waktu dan suara yang dikenali YAMNet.")
    timeline_col, classes_col = st.columns([3, 2], gap="large")

    with timeline_col, st.container(border=True):
        components.section_header(
            "03 / Penjelasan temporal", "Skor per potongan waktu",
            f"YAMNet memotong audio menjadi jendela {prediction['frame_window_seconds']:.2f} detik setiap "
            f"{prediction['frame_hop_seconds']:.2f} detik. Garis biru menunjukkan potongan yang terdengar paling "
            "basah; garis putus-putus menunjukkan di mana YAMNet mendengar batuk."
        )
        charts.timeline(prediction, selection["start"], threshold)
        st.caption(
            "Model dilatih pada rata-rata embedding seluruh frame, jadi skor per frame hanya ilustrasi dan "
            "rata-ratanya tidak harus sama dengan skor akhir."
        )
        with st.expander("Lihat data sebagai tabel"):
            st.dataframe(charts.timeline_table(prediction, selection["start"]), hide_index=True, use_container_width=True)

    with classes_col, st.container(border=True):
        components.section_header(
            "04 / Penjelasan semantik", "Apa yang didengar YAMNet",
            "Lima kelas AudioSet dengan skor rata-rata tertinggi, untuk memeriksa apakah audio memang berisi batuk."
        )
        charts.top_classes(prediction)
        left, right = st.columns(2)
        left.metric("Skor “Cough”", f"{prediction['cough_score']:.1%}")
        right.metric("Skor “Silence”", f"{prediction['silence_score']:.1%}")
        if prediction["cough_score"] < LOW_COUGH_SCORE:
            st.warning("YAMNet hampir tidak mendengar batuk pada bagian ini. Pastikan audio berisi suara batuk yang jelas.")
        elif prediction["silence_score"] > HIGH_SILENCE_SCORE:
            st.warning("Sebagian besar bagian ini hening. Pangkas bagian sunyi agar model fokus pada batuk.")


# ---------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------

threshold, crop_enabled, show_waveform = render_sidebar(read_config())
components.hero()

input_col, result_col = st.columns([1.3, 1], gap="large")
with input_col:
    selection = render_input(threshold, crop_enabled, show_waveform)
prediction = current_prediction(selection)
with result_col:
    render_result(selection, prediction, threshold, crop_enabled)
    render_reading_guide()

if prediction is not None:
    render_explanation(selection, prediction, threshold)

components.footnote()
