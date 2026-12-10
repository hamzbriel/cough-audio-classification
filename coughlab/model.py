"""The trained model: frozen YAMNet → mean pooling → StandardScaler → Dense head.

Pipeline for one recording:

    waveform (16 kHz)
      → YAMNet: one 1024-d embedding and 521 AudioSet scores per 0.96 s frame
      → mean pooling over frames: one 1024-d feature vector
      → StandardScaler fitted on the training set
      → Dense head: a "wet score" between 0 (dry) and 1 (wet)
"""

import csv
import json
import threading
from pathlib import Path

import joblib
import numpy as np

from .audio import SAMPLE_RATE, prepare_waveform

ROOT_DIR = Path(__file__).resolve().parents[1]
PROJECT_DIR = ROOT_DIR / "cough_project"
MODELS_DIR = PROJECT_DIR / "models"

# YAMNet analyses 0.96 s windows that start every 0.48 s.
FRAME_WINDOW_SECONDS = 0.96
FRAME_HOP_SECONDS = 0.48
# Allowed range for the decision threshold in the app.
MIN_THRESHOLD = 0.05
MAX_THRESHOLD = 0.95


def read_config():
    """Load the experiment settings and test metrics exported by the notebook."""
    return json.loads((PROJECT_DIR / "config.json").read_text(encoding="utf-8"))


def read_class_names(models_dir=MODELS_DIR):
    """Return the 521 AudioSet class names, in YAMNet's output order."""
    class_map = models_dir / "yamnet_savedmodel" / "assets" / "yamnet_class_map.csv"
    with open(class_map, encoding="utf-8", newline="") as file:
        return [row["display_name"] for row in csv.DictReader(file)]


def label_from_score(score, threshold=0.5):
    """Turn a wet score into a label: "wet" if score ≥ threshold, else "dry"."""
    if not np.isfinite(score) or not 0 <= score <= 1:
        raise ValueError("Score model tidak valid.")
    if not MIN_THRESHOLD <= threshold <= MAX_THRESHOLD:
        raise ValueError("Threshold harus berada antara 0,05 dan 0,95.")
    return "wet" if score >= threshold else "dry"


class CoughPredictor:
    """Loads the model files once and classifies waveforms.

    Loading TensorFlow and YAMNet takes several seconds, so create one
    instance and reuse it for every request.
    """

    def __init__(self, models_dir=MODELS_DIR):
        # Imported here so that the rest of the package works without TensorFlow.
        import tensorflow as tf

        self.tf = tf
        # TensorFlow models are not guaranteed to be thread-safe; one call at a time.
        self.lock = threading.Lock()
        self.config = read_config()
        if self.config["sample_rate"] != SAMPLE_RATE:
            raise ValueError("Sample rate konfigurasi model tidak sesuai.")

        self.yamnet = tf.saved_model.load(str(models_dir / "yamnet_savedmodel"))
        # The scaler file comes from this repository; never load joblib files from untrusted sources.
        self.scaler = joblib.load(models_dir / "yamnet_dense_scaler.joblib")
        self.head = tf.keras.models.load_model(models_dir / "yamnet_dense_head.keras", compile=False)

        self.class_names = read_class_names(models_dir)
        if len(self.class_names) != 521:
            raise ValueError("Class map YAMNet harus berisi 521 kelas AudioSet.")
        self.cough_index = self.class_names.index("Cough")
        self.silence_index = self.class_names.index("Silence")

    def _run_yamnet(self, waveform):
        """Run YAMNet and return per-frame AudioSet scores (T×521) and embeddings (T×1024)."""
        with self.lock:
            scores, embeddings, _ = self.yamnet(self.tf.convert_to_tensor(waveform, dtype=self.tf.float32))
        return scores.numpy(), embeddings.numpy()

    def _run_head(self, features):
        """Standardise N×1024 features and return N wet scores from the Dense head."""
        scaled = self.scaler.transform(features).astype(np.float32)
        return self.head(scaled, training=False).numpy().ravel().astype(float)

    @staticmethod
    def _mean_features(embeddings):
        """Average the frame embeddings into the single vector the head was trained on."""
        features = embeddings.mean(axis=0).astype(np.float32)
        if features.shape != (1024,) or not np.isfinite(features).all():
            raise ValueError("Ekstraksi fitur tidak menghasilkan nilai yang valid.")
        return features

    def predict(self, audio):
        """Return the wet score of a recording and the number of YAMNet frames."""
        waveform = prepare_waveform(audio)
        _, embeddings = self._run_yamnet(waveform)
        score = float(self._run_head(self._mean_features(embeddings)[None, :])[0])
        label_from_score(score)  # sanity check: raises if the score is not in [0, 1]
        return {"wet_score": score, "frames": int(embeddings.shape[0])}

    def analyze(self, audio, top_k=5):
        """Predict a recording and explain it with the notebook's two XAI views.

        Temporal view: the Dense head is applied to every frame embedding. The
        head was trained on averaged embeddings, so frame scores are an
        illustration of where the signal comes from, not a calibrated output.

        Semantic view: YAMNet's average AudioSet scores for the clip. A low
        "Cough" score or a high "Silence" score warns that the input may not
        be a clear cough recording.

        Returns:
            A JSON-serialisable dict with the clip score, a per-frame timeline,
            the Cough and Silence scores, and the `top_k` AudioSet classes.
        """
        waveform = prepare_waveform(audio)
        scores, embeddings = self._run_yamnet(waveform)

        wet_score = float(self._run_head(self._mean_features(embeddings)[None, :])[0])
        label_from_score(wet_score)

        frame_wet_scores = self._run_head(embeddings.astype(np.float32))
        clip_scores = scores.mean(axis=0)
        top_indices = np.argsort(clip_scores)[::-1][:top_k]  # highest average score first

        return {
            "wet_score": wet_score,
            "frames": int(embeddings.shape[0]),
            "frame_window_seconds": FRAME_WINDOW_SECONDS,
            "frame_hop_seconds": FRAME_HOP_SECONDS,
            "timeline": [
                {
                    "start": round(i * FRAME_HOP_SECONDS, 2),
                    "wet_score": float(frame_wet_scores[i]),
                    "cough_score": float(scores[i, self.cough_index]),
                }
                for i in range(len(frame_wet_scores))
            ],
            "cough_score": float(clip_scores[self.cough_index]),
            "silence_score": float(clip_scores[self.silence_index]),
            "top_classes": [
                {"name": self.class_names[i], "score": float(clip_scores[i])} for i in top_indices
            ],
        }
