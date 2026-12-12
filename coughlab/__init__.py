"""CoughLab core: classify a cough recording as dry or wet.

The package has no Streamlit code, so it can be used from a notebook, a
script or a test:

    audio.py  — read an audio file and prepare it exactly like in training
    model.py  — load YAMNet + scaler + Dense head and make predictions

Example:
    from coughlab import CoughPredictor, decode_audio, label_from_score
    waveform = decode_audio(open("cough.wav", "rb").read(), "cough.wav")
    score = CoughPredictor().predict(waveform)["wet_score"]
    print(label_from_score(score))   # "dry" or "wet"
"""

from .audio import (
    MAX_BYTES, MAX_SECONDS, SAMPLE_RATE, decode_audio, prepare_waveform,
    select_segment, wav_bytes
)
from .model import CoughPredictor, label_from_score, read_config

# The names available with `from coughlab import ...`.
__all__ = [
    "MAX_BYTES", "MAX_SECONDS", "SAMPLE_RATE", "CoughPredictor", "decode_audio",
    "label_from_score", "prepare_waveform", "read_config", "select_segment", "wav_bytes",
]
