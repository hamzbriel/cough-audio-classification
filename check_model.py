import hashlib
import json
from pathlib import Path

import numpy as np

from inference import CoughPredictor, SAMPLE_RATE

root = Path(__file__).resolve().parent
checksums = json.loads((root / "model_checksums.json").read_text(encoding="utf-8"))
for filename, expected in checksums.items():
    actual = hashlib.sha256((root / filename).read_bytes()).hexdigest()
    if actual != expected:
        raise ValueError(f"File model berubah atau rusak: {filename}")
print("Checksum seluruh file model sesuai.")

model = CoughPredictor()
time = np.arange(SAMPLE_RATE * 2) / SAMPLE_RATE
audio = (0.2 * np.sin(2 * np.pi * 440 * time)).astype(np.float32)
result = model.predict(audio)

print("Model, scaler, dan YAMNet berhasil dimuat.")
print("Uji teknis audio sintetis berhasil:", result)
print("Sinyal uji bukan batuk. Hasil ini hanya memeriksa alur program.")
