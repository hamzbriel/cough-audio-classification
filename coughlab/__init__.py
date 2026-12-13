"""Inti CoughLab: mengklasifikasikan rekaman batuk sebagai kering atau basah.

Paket ini tidak berisi kode Streamlit, jadi bisa dipakai dari notebook,
skrip, atau tes:

    audio.py  — membaca file audio dan menyiapkannya persis seperti saat pelatihan
    model.py  — memuat YAMNet + scaler + Dense head lalu membuat prediksi

Contoh:
    from coughlab import CoughPredictor, decode_audio, label_from_score
    waveform = decode_audio(open("cough.wav", "rb").read(), "cough.wav")
    score = CoughPredictor().predict(waveform)["wet_score"]
    print(label_from_score(score))   # "dry" atau "wet"
"""

from .audio import (
    MAX_BYTES, MAX_SECONDS, SAMPLE_RATE, decode_audio, prepare_waveform,
    select_segment, wav_bytes
)
from .model import CoughPredictor, label_from_score, read_config

# Nama-nama yang tersedia lewat `from coughlab import ...`.
__all__ = [
    "MAX_BYTES", "MAX_SECONDS", "SAMPLE_RATE", "CoughPredictor", "decode_audio",
    "label_from_score", "prepare_waveform", "read_config", "select_segment", "wav_bytes",
]
