import numpy as np

from inference import CoughPredictor, SAMPLE_RATE

model = CoughPredictor()
time = np.arange(SAMPLE_RATE * 2) / SAMPLE_RATE
audio = (0.2 * np.sin(2 * np.pi * 440 * time)).astype(np.float32)
result = model.predict(audio)

print("Model, scaler, dan YAMNet berhasil dimuat.")
print("Uji teknis audio sintetis berhasil:", result)
print("Sinyal uji bukan batuk. Hasil ini hanya memeriksa alur program.")
