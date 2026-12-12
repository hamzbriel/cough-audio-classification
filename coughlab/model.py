"""The trained model: frozen YAMNet → mean pooling → StandardScaler → Dense head.

How one recording becomes a prediction:

    waveform (16 kHz samples)
      → YAMNet cuts it into 0.96 s frames. For every frame it returns
          • an embedding: 1024 numbers that describe how the frame sounds
          • 521 AudioSet scores: how much the frame sounds like each sound class
      → mean pooling: average the frame embeddings into ONE 1024-number vector
      → StandardScaler: rescale each number the same way as during training
      → Dense head: one "wet score" between 0 (dry) and 1 (wet)
      → label: "wet" if the score is at least the threshold, otherwise "dry"

YAMNet is Google's pretrained sound model and is used as-is ("frozen"). Only
the scaler and the small Dense head were trained in the notebook, on COUGHVID
recordings labelled dry or wet by doctors.

Shapes used in the comments: T = number of frames, N = number of rows.
"""

import csv
import json
import threading
from pathlib import Path

import joblib
import numpy as np

from .audio import SAMPLE_RATE, prepare_waveform

# Folder layout: <repo>/cough_project/models/ holds the exported model files.
ROOT_DIR = Path(__file__).resolve().parents[1]
PROJECT_DIR = ROOT_DIR / "cough_project"
MODELS_DIR = PROJECT_DIR / "models"

# YAMNet analyses 0.96 s windows that start every 0.48 s (so windows overlap by half).
FRAME_WINDOW_SECONDS = 0.96
FRAME_HOP_SECONDS = 0.48
# YAMNet returns one embedding of this size per frame.
EMBEDDING_SIZE = 1024
# Number of AudioSet sound classes YAMNet scores.
NUM_CLASSES = 521
# Allowed range for the decision threshold in the app.
MIN_THRESHOLD = 0.05
MAX_THRESHOLD = 0.95


def read_config():
    """Load the experiment settings and test metrics exported by the notebook."""
    return json.loads((PROJECT_DIR / "config.json").read_text(encoding="utf-8"))


def read_class_names(models_dir=MODELS_DIR):
    """Return the 521 AudioSet class names, in the same order as YAMNet's scores.

    Score number i from YAMNet belongs to class name number i in this list.
    """
    class_map = models_dir / "yamnet_savedmodel" / "assets" / "yamnet_class_map.csv"
    with open(class_map, encoding="utf-8", newline="") as file:
        return [row["display_name"] for row in csv.DictReader(file)]


def label_from_score(score, threshold=0.5):
    """Turn a wet score into a label: "wet" if score ≥ threshold, else "dry".

    Also acts as a safety check: an invalid score or threshold raises ValueError
    instead of silently producing a wrong label.
    """
    if not np.isfinite(score) or not 0 <= score <= 1:
        raise ValueError("Score model tidak valid.")
    if not MIN_THRESHOLD <= threshold <= MAX_THRESHOLD:
        raise ValueError("Threshold harus berada antara 0,05 dan 0,95.")
    return "wet" if score >= threshold else "dry"


class CoughPredictor:
    """Loads the three model files once and classifies waveforms.

    Loading TensorFlow and YAMNet takes several seconds, so create one instance
    and reuse it (the app caches it with `st.cache_resource`).

    Example:
        predictor = CoughPredictor()
        predictor.predict(waveform)   # → {"wet_score": 0.31, "frames": 20}
        predictor.analyze(waveform)   # → the same score plus the XAI details
    """

    def __init__(self, models_dir=MODELS_DIR):
        # TensorFlow is imported here, not at the top of the file, so that the
        # audio helpers and tests can run on machines without TensorFlow.
        import tensorflow as tf

        self.tf = tf
        # A TensorFlow model is not guaranteed to be safe when two requests use
        # it at the same moment, so a lock lets only one call run at a time.
        self.lock = threading.Lock()

        # The model was trained on 16 kHz audio; refuse to run with anything else.
        self.config = read_config()
        if self.config["sample_rate"] != SAMPLE_RATE:
            raise ValueError("Sample rate konfigurasi model tidak sesuai.")

        # 1. YAMNet (pretrained by Google, frozen): audio → embeddings + AudioSet scores.
        self.yamnet = tf.saved_model.load(str(models_dir / "yamnet_savedmodel"))
        # 2. StandardScaler fitted on the training set.
        #    Security: joblib can run code while loading, so only load this file
        #    from this repository, never from an untrusted source.
        self.scaler = joblib.load(models_dir / "yamnet_dense_scaler.joblib")
        # 3. Dense head trained in the notebook. compile=False: we only predict, no training.
        self.head = tf.keras.models.load_model(models_dir / "yamnet_dense_head.keras", compile=False)

        # Class names let us find the position of "Cough" in YAMNet's 521 scores.
        self.class_names = read_class_names(models_dir)
        if len(self.class_names) != NUM_CLASSES:
            raise ValueError("Class map YAMNet harus berisi 521 kelas AudioSet.")
        self.cough_index = self.class_names.index("Cough")
        self.silence_index = self.class_names.index("Silence")

    # -- Building blocks -----------------------------------------------------

    def _run_yamnet(self, waveform):
        """Run YAMNet on a waveform.

        Returns:
            scores: T×521 array, one row of AudioSet class scores per frame.
            embeddings: T×1024 array, one embedding per frame.
        """
        with self.lock:
            # YAMNet also returns a spectrogram as a third value; we do not need it.
            scores, embeddings, _ = self.yamnet(self.tf.convert_to_tensor(waveform, dtype=self.tf.float32))
        return scores.numpy(), embeddings.numpy()

    def _run_head(self, features):
        """Scale N×1024 feature rows and return N wet scores from the Dense head."""
        # Same scaling as in training: each of the 1024 numbers is shifted and
        # divided using the mean and spread measured on the training set.
        scaled = self.scaler.transform(features).astype(np.float32)
        # training=False: run in prediction mode (dropout is switched off).
        # ravel() turns the N×1 output into a flat list of N scores.
        return self.head(scaled, training=False).numpy().ravel().astype(float)

    @staticmethod
    def _mean_features(embeddings):
        """Average T frame embeddings into the single 1024-number vector the head was trained on."""
        # axis=0 averages over the frames (rows), keeping the 1024 columns.
        features = embeddings.mean(axis=0).astype(np.float32)
        if features.shape != (EMBEDDING_SIZE,) or not np.isfinite(features).all():
            raise ValueError("Ekstraksi fitur tidak menghasilkan nilai yang valid.")
        return features

    def _clip_score(self, embeddings):
        """Wet score for the whole recording: mean pooling → scaler → Dense head."""
        features = self._mean_features(embeddings)
        # The head expects a table of rows; [None, :] makes the vector a 1×1024 table.
        score = float(self._run_head(features[None, :])[0])
        label_from_score(score)  # safety check: raises if the score is not in [0, 1]
        return score

    # -- Public API ------------------------------------------------------------

    def predict(self, audio):
        """Return the wet score of a recording and how many YAMNet frames it had."""
        # Same amplitude rule as the notebook (divide by the peak only if it exceeds 1).
        waveform = prepare_waveform(audio)
        _, embeddings = self._run_yamnet(waveform)
        return {"wet_score": self._clip_score(embeddings), "frames": int(embeddings.shape[0])}

    def analyze(self, audio, top_k=5):
        """Predict a recording and explain it with the notebook's two XAI views.

        YAMNet runs only once; its output is reused for the prediction and for
        both explanations.

        Temporal view ("timeline"): the Dense head is applied to every single
        frame instead of the average. This shows which moments sound wet. The
        head was trained on averaged embeddings, so per-frame scores are an
        illustration, not a calibrated output.

        Semantic view ("top_classes", "cough_score"): YAMNet's own AudioSet
        scores averaged over the clip. They show what YAMNet hears, e.g.
        "Cough" or "Speech", to check that the input really is a cough.

        Returns:
            A JSON-ready dict:
                wet_score         — the prediction (same value as predict())
                frames            — number of YAMNet frames (T)
                timeline          — per frame: start time, wet score, Cough score
                cough_score       — average "Cough" score over the clip
                silence_score     — average "Silence" score over the clip
                top_classes       — the `top_k` classes with the highest average score
        """
        waveform = prepare_waveform(audio)
        scores, embeddings = self._run_yamnet(waveform)  # T×521 and T×1024

        # The prediction itself: identical to predict().
        wet_score = self._clip_score(embeddings)

        # Temporal view: one wet score per frame (T scores instead of one average).
        frame_wet_scores = self._run_head(embeddings.astype(np.float32))

        # Semantic view: average each AudioSet class over all frames → 521 numbers.
        clip_scores = scores.mean(axis=0)
        # argsort sorts from low to high; [::-1] flips it so the highest comes first.
        top_indices = np.argsort(clip_scores)[::-1][:top_k]

        return {
            "wet_score": wet_score,
            "frames": int(embeddings.shape[0]),
            "frame_window_seconds": FRAME_WINDOW_SECONDS,
            "frame_hop_seconds": FRAME_HOP_SECONDS,
            "timeline": [
                {
                    # Frame i starts i × 0.48 s after the beginning of the audio.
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
