"""CoughLab: klasifikasi batuk kering/basah dengan YAMNet beku + kepala Dense."""

from .audio import (
    MAX_BYTES, MAX_SECONDS, SAMPLE_RATE, decode_audio, prepare_waveform,
    select_segment, wav_bytes
)
from .model import CoughPredictor, label_from_score, read_config

__all__ = [
    "MAX_BYTES", "MAX_SECONDS", "SAMPLE_RATE", "CoughPredictor", "decode_audio",
    "label_from_score", "prepare_waveform", "read_config", "select_segment", "wav_bytes",
]
