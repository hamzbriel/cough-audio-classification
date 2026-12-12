"""Quick health check of the model files before a demo.

Run it with the project's Python, e.g.  .venv/Scripts/python.exe check_model.py

1. Compares every model file with the SHA-256 fingerprint in model_checksums.json,
   so a corrupted or replaced file is noticed.
2. Loads the full model and predicts a 2-second test tone, so a missing
   dependency or broken file shows up now instead of during the demo.
"""

import hashlib
import json
from pathlib import Path

import numpy as np

from coughlab import CoughPredictor, SAMPLE_RATE

root = Path(__file__).resolve().parent

# 1. Fingerprints: the same file always gives the same SHA-256 value.
checksums = json.loads((root / "model_checksums.json").read_text(encoding="utf-8"))
for filename, expected in checksums.items():
    actual = hashlib.sha256((root / filename).read_bytes()).hexdigest()
    if actual != expected:
        raise ValueError(f"File model berubah atau rusak: {filename}")
print("Checksum seluruh file model sesuai.")

# 2. End-to-end run on a synthetic 440 Hz tone (2 seconds, quiet volume).
model = CoughPredictor()
time = np.arange(SAMPLE_RATE * 2) / SAMPLE_RATE  # 32000 time points, in seconds
audio = (0.2 * np.sin(2 * np.pi * 440 * time)).astype(np.float32)
result = model.predict(audio)

print("Model, scaler, dan YAMNet berhasil dimuat.")
print("Uji teknis audio sintetis berhasil:", result)
print("Sinyal uji bukan batuk. Hasil ini hanya memeriksa alur program.")
