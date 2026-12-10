"""Model CoughLab: YAMNet beku → mean pooling → StandardScaler → Dense."""

import json
import threading
from pathlib import Path

import joblib
import numpy as np

from .audio import SAMPLE_RATE, prepare_waveform

ROOT_DIR = Path(__file__).resolve().parents[1]
PROJECT_DIR = ROOT_DIR / "cough_project"


def read_config():
    return json.loads((PROJECT_DIR / "config.json").read_text(encoding="utf-8"))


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
