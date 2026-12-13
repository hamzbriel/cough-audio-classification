"""State bersama: model yang di-cache dan apa yang diingat halaman di antara rerun.

Streamlit menjalankan ulang seluruh skrip setiap kali ada klik. Apa pun yang harus
bertahan setelah rerun (audio yang sudah di-decode, hasil terakhir) disimpan di
`st.session_state`; fungsi-fungsi di sini satu-satunya kode yang menulis ke sana.
"""

import hashlib

import streamlit as st

from coughlab import CoughPredictor, decode_audio

# Threshold yang dipakai di notebook; metrik test hanya berlaku untuk nilai ini.
DEFAULT_THRESHOLD = 0.5


# cache_resource: fungsi dijalankan sekali per server; panggilan berikutnya mengembalikan objek yang sama.
@st.cache_resource(show_spinner=False)
def load_predictor():
    """Memuat YAMNet dan Dense head sekali; Streamlit menyimpannya di antara rerun."""
    return CoughPredictor()


def reset_settings():
    """Callback tombol: kembalikan pengaturan sidebar ke nilai awal."""
    st.session_state["threshold"] = DEFAULT_THRESHOLD
    st.session_state["crop_audio"] = False


def reset_recording():
    """Callback tombol: lupakan rekaman dan hasilnya, pertahankan pengaturan.

    Mengganti key widget mikrofon membuat Streamlit membuat perekam baru yang kosong.
    """
    st.session_state["microphone_generation"] = st.session_state.get("microphone_generation", 0) + 1
    # list(...) membuat salinan, karena kita menghapus key sambil melakukan perulangan.
    for key in list(st.session_state):
        # Hasil tersimpan, audio yang sudah di-decode, dan setiap slider potongan ("range_<id file>").
        if key in {"last_prediction", "decode_key", "decoded_audio"} or key.startswith("range_"):
            del st.session_state[key]


def decode_cached(raw_bytes, name):
    """Decode file unggahan sekali lalu pakai ulang di rerun berikutnya (decoding menjalankan FFmpeg)."""
    # SHA-256 mengubah isi file menjadi sidik jari pendek: file sama → teks sama.
    decode_key = (hashlib.sha256(raw_bytes).hexdigest(), name)
    # Decode ulang hanya jika file yang datang berbeda.
    if st.session_state.get("decode_key") != decode_key:
        st.session_state["decoded_audio"] = decode_audio(raw_bytes, name)
        st.session_state["decode_key"] = decode_key
    return st.session_state["decoded_audio"], decode_key[0]


def current_prediction(selection):
    """Hasil tersimpan, tetapi hanya jika milik audio dan potongan yang sedang ditampilkan."""
    prediction = st.session_state.get("last_prediction")
    if prediction is None or selection["signature"] is None:
        return None
    # File atau potongan berbeda punya signature berbeda → hasil lama disembunyikan.
    return prediction if prediction["signature"] == selection["signature"] else None
