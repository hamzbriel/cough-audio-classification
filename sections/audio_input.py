"""Section 2 — the input card: upload or record audio, pick a segment, run the model."""

import streamlit as st

from coughlab import SAMPLE_RATE, prepare_waveform, select_segment, wav_bytes
from sections.state import DEFAULT_THRESHOLD, decode_cached, load_predictor, reset_recording
from ui import charts, components

# COUGHVID training clips are at most ~10 s; longer input is unlike the training data.
TRAINING_CLIP_SECONDS = 10.1
# Extensions offered in the upload dialog (the decoder checks them again).
AUDIO_FORMATS = ["wav", "webm", "ogg", "mp3", "m4a", "flac"]


def render_input(threshold, crop_enabled, show_waveform):
    """Draw the input card and return the prepared audio (or None) with its details."""
    # What the rest of the page needs to know about the chosen audio.
    # It stays empty (segment=None) until a valid file or recording is ready.
    selection = {
        "segment": None,     # the prepared waveform that goes into the model
        "signature": None,   # identifies "this file + this segment"
        "name": "",          # file name, shown and exported
        "start": 0.0,        # selected start, in seconds of the original recording
        "end": 0.0,          # selected end, in seconds
    }

    with st.container(border=True, key="card_input"):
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
                start, end = 0.0, duration  # whole recording unless the user picks a range
                components.file_caption(source.name, duration)
                if crop_enabled:
                    start, end = st.slider(
                        "Rentang analisis (detik)", min_value=0.0, max_value=float(duration),
                        # One slider per file: the key contains the start of the file's fingerprint.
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
                # The audio helpers raise ValueError with a message written for the user.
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
        # Save the result together with the signature of the audio it belongs to.
        # {**prediction} copies every field of the result into the new dict.
        st.session_state["last_prediction"] = {"signature": selection["signature"], **prediction}
    except Exception as error:  # show any failure on the page instead of crashing the app
        st.session_state.pop("last_prediction", None)
        st.error("Analisis belum berhasil. Pastikan paket model dan dependensi sudah terpasang lengkap.")
        with st.expander("Detail kesalahan"):
            st.code(str(error))
