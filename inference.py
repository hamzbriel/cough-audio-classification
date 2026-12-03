import io
import json
import shutil
import subprocess
import tempfile
import threading
from pathlib import Path

import joblib
import numpy as np
from scipy.io import wavfile

BASE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BASE_DIR / "cough_project"
SAMPLE_RATE = 16000
MAX_SECONDS = 60
MAX_BYTES = 20 * 1024 * 1024


def read_config():
    return json.loads((PROJECT_DIR / "config.json").read_text(encoding="utf-8"))


def ffmpeg_path():
    installed = shutil.which("ffmpeg")
    if installed:
        return installed
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


def decode_audio(data, filename):
    if not data:
        raise ValueError("File audio kosong. Silakan pilih atau rekam ulang audio.")
    if len(data) > MAX_BYTES:
        raise ValueError("Ukuran audio maksimal 20 MB.")

    suffix = Path(filename).suffix.lower()
    allowed = {".wav", ".webm", ".ogg", ".mp3", ".m4a", ".flac"}
    if suffix not in allowed:
        raise ValueError("Format belum didukung. Gunakan WAV, WEBM, OGG, MP3, M4A, atau FLAC.")

    with tempfile.TemporaryDirectory(prefix="coughlab_") as directory:
        input_path = Path(directory) / f"input{suffix}"
        input_path.write_bytes(data)
        command = [
            ffmpeg_path(), "-nostdin", "-v", "error",
            # Batasi decoder ke file audio lokal; jangan terima playlist atau URL.
            "-protocol_whitelist", "file,pipe",
            "-format_whitelist", "wav,matroska,webm,ogg,mp3,mov,flac",
            "-i", str(input_path),
            "-vn", "-t", str(MAX_SECONDS + 1), "-ac", "1", "-ar", str(SAMPLE_RATE),
            "-f", "f32le", "pipe:1"
        ]
        try:
            result = subprocess.run(command, capture_output=True, timeout=45)
        except subprocess.TimeoutExpired as error:
            raise ValueError("Audio terlalu lama diproses. Coba file yang lebih pendek.") from error

    if result.returncode != 0:
        raise ValueError("Audio tidak dapat dibaca. Coba ekspor ulang sebagai WAV atau MP3.")
    audio = np.frombuffer(result.stdout, dtype="<f4").copy()
    if not audio.size or not np.isfinite(audio).all():
        raise ValueError("Sinyal audio kosong atau tidak valid.")
    if audio.size / SAMPLE_RATE > MAX_SECONDS:
        raise ValueError("Durasi maksimal 60 detik. Potong rekaman sebelum mengunggah.")
    if audio.size / SAMPLE_RATE < 1:
        raise ValueError("Audio minimal 1 detik. Rekam beberapa suara batuk secara jelas.")
    if np.max(np.abs(audio)) == 0:
        raise ValueError("Rekaman hanya berisi keheningan digital. Periksa mikrofon Anda.")
    return audio


def select_segment(audio, start=0.0, end=None):
    duration = len(audio) / SAMPLE_RATE
    end = duration if end is None else float(end)
    start = float(start)
    if start < 0 or end > duration + 1e-6 or start >= end:
        raise ValueError("Rentang waktu audio tidak valid.")
    segment = audio[round(start * SAMPLE_RATE):round(end * SAMPLE_RATE)].copy()
    if len(segment) < SAMPLE_RATE:
        raise ValueError("Bagian audio yang dipilih harus minimal 1 detik.")
    return segment


def prepare_waveform(audio):
    waveform = np.asarray(audio, dtype=np.float32)
    if waveform.ndim != 1 or not waveform.size or not np.isfinite(waveform).all():
        raise ValueError("Sinyal harus berupa audio mono yang valid.")
    peak = float(np.max(np.abs(waveform)))
    if peak == 0:
        raise ValueError("Bagian audio yang dipilih hanya berisi keheningan digital.")
    if peak > 1:
        waveform = waveform / peak
    return waveform


def wav_bytes(audio):
    waveform = prepare_waveform(audio)
    buffer = io.BytesIO()
    wavfile.write(buffer, SAMPLE_RATE, (waveform * 32767).astype(np.int16))
    return buffer.getvalue()


def label_from_score(score, threshold=0.5):
    if not np.isfinite(score) or not 0 <= score <= 1:
        raise ValueError("Score model tidak valid.")
    if not 0.05 <= threshold <= 0.95:
        raise ValueError("Threshold harus berada antara 0,05 dan 0,95.")
    return "wet" if score >= threshold else "dry"


class CoughPredictor:
    def __init__(self):
        import tensorflow as tf

        self.tf = tf
        self.lock = threading.Lock()
        models = PROJECT_DIR / "models"
        self.config = read_config()
        if self.config["sample_rate"] != SAMPLE_RATE:
            raise ValueError("Sample rate konfigurasi model tidak sesuai.")
        self.yamnet = tf.saved_model.load(str(models / "yamnet_savedmodel"))
        self.scaler = joblib.load(models / "yamnet_dense_scaler.joblib")
        self.head = tf.keras.models.load_model(
            models / "yamnet_dense_head.keras", compile=False
        )

    def predict(self, audio):
        """Waveform → YAMNet → mean pooling → scaler → Dense → wet score."""
        waveform = prepare_waveform(audio)
        with self.lock:
            _, embeddings, _ = self.yamnet(
                self.tf.convert_to_tensor(waveform, dtype=self.tf.float32)
            )
            features = self.tf.reduce_mean(embeddings, axis=0).numpy().astype(np.float32)
            if features.shape != (1024,) or not np.isfinite(features).all():
                raise ValueError("Ekstraksi fitur tidak menghasilkan nilai yang valid.")
            scaled = self.scaler.transform(features[None, :]).astype(np.float32)
            score = float(self.head(scaled, training=False).numpy().ravel()[0])
        label_from_score(score)
        return {"wet_score": score, "frames": int(embeddings.shape[0])}
