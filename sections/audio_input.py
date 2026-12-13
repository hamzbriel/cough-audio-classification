"""Bagian 2 — kartu input: unggah atau rekam audio, pilih potongan, jalankan model."""

import streamlit as st

from coughlab import SAMPLE_RATE, prepare_waveform, select_segment, wav_bytes
from sections.state import DEFAULT_THRESHOLD, decode_cached, load_predictor, reset_recording
from ui import charts, components

# Klip latih COUGHVID paling panjang sekitar 10 detik; input yang lebih panjang berbeda dari data latih.
TRAINING_CLIP_SECONDS = 10.1
# Ekstensi yang ditawarkan di dialog unggah (decoder memeriksanya lagi).
AUDIO_FORMATS = ["wav", "webm", "ogg", "mp3", "m4a", "flac"]


def render_input(threshold, crop_enabled, show_waveform):
    """Menampilkan kartu input dan mengembalikan audio yang sudah disiapkan (atau None) beserta detailnya."""
    # Hal-hal tentang audio terpilih yang dibutuhkan bagian halaman lain.
    # Tetap kosong (segment=None) sampai file atau rekaman yang valid tersedia.
    selection = {
        "segment": None,     # gelombang yang sudah disiapkan dan akan masuk ke model
        "signature": None,   # penanda unik untuk "file ini + potongan ini"
        "name": "",          # nama file, ditampilkan dan diekspor
        "start": 0.0,        # awal potongan, dalam detik rekaman asli
        "end": 0.0,          # akhir potongan, dalam detik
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
            # Key baru setelah "Reset rekaman" menghasilkan perekam yang kosong.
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
                start, end = 0.0, duration  # seluruh rekaman, kecuali pengguna memilih rentang
                components.file_caption(source.name, duration)
                if crop_enabled:
                    start, end = st.slider(
                        "Rentang analisis (detik)", min_value=0.0, max_value=float(duration),
                        # Satu slider per file: key-nya memuat awal sidik jari file.
                        value=(0.0, float(duration)), step=0.01, key=f"range_{source_hash[:16]}"
                    )
                # Praproses sama dengan notebook: potong dulu, lalu skalakan hanya jika puncak > 1.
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
                    # Penanda "file ini + potongan ini"; hasil tersimpan hanya ditampilkan jika cocok.
                    signature=(source_hash, round(start, 6), round(end, 6)),
                )
            except (ValueError, OSError, RuntimeError) as error:
                # Fungsi audio memunculkan ValueError dengan pesan yang ditulis untuk pengguna.
                st.error(str(error))

        run_analysis = st.button(
            "Analisis suara batuk", type="primary",
            disabled=selection["segment"] is None, use_container_width=True
        )
        if run_analysis:
            analyze(selection)
    return selection


def analyze(selection):
    """Menjalankan model pada potongan terpilih dan menyimpan hasilnya di sesi."""
    try:
        with st.spinner("Memuat model dan membaca pola suara…"):
            # analyze() mengembalikan skor beserta penjelasan per frame dan AudioSet.
            prediction = load_predictor().analyze(selection["segment"])
        # Simpan hasil bersama penanda (signature) audio pemiliknya.
        # {**prediction} menyalin semua isi hasil ke dict baru.
        st.session_state["last_prediction"] = {"signature": selection["signature"], **prediction}
    except Exception as error:  # tampilkan kegagalan apa pun di halaman, jangan sampai aplikasi crash
        st.session_state.pop("last_prediction", None)
        st.error("Analisis belum berhasil. Pastikan paket model dan dependensi sudah terpasang lengkap.")
        with st.expander("Detail kesalahan"):
            st.code(str(error))
