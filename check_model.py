"""Pemeriksaan cepat file model sebelum demo.

Jalankan dengan Python milik proyek, misalnya  .venv/Scripts/python.exe check_model.py

1. Membandingkan setiap file model dengan sidik jari SHA-256 di model_checksums.json,
   sehingga file yang rusak atau tertukar langsung ketahuan.
2. Memuat model lengkap dan memprediksi nada uji 2 detik, sehingga dependensi
   yang hilang atau file yang rusak ketahuan sekarang, bukan saat demo.
"""

import hashlib
import json
from pathlib import Path

import numpy as np

from coughlab import CoughPredictor, SAMPLE_RATE

root = Path(__file__).resolve().parent

# 1. Sidik jari: file yang sama selalu menghasilkan nilai SHA-256 yang sama.
checksums = json.loads((root / "model_checksums.json").read_text(encoding="utf-8"))
for filename, expected in checksums.items():
    actual = hashlib.sha256((root / filename).read_bytes()).hexdigest()
    if actual != expected:
        raise ValueError(f"File model berubah atau rusak: {filename}")
print("Checksum seluruh file model sesuai.")

# 2. Uji dari awal sampai akhir dengan nada sintetis 440 Hz (2 detik, volume pelan).
model = CoughPredictor()
time = np.arange(SAMPLE_RATE * 2) / SAMPLE_RATE  # 32000 titik waktu, dalam detik
audio = (0.2 * np.sin(2 * np.pi * 440 * time)).astype(np.float32)
result = model.predict(audio)

print("Model, scaler, dan YAMNet berhasil dimuat.")
print("Uji teknis audio sintetis berhasil:", result)
print("Sinyal uji bukan batuk. Hasil ini hanya memeriksa alur program.")
