"""Tes integrasi untuk CoughPredictor (memuat TensorFlow, butuh sekitar 10 detik)."""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from coughlab import SAMPLE_RATE, CoughPredictor
from coughlab.model import read_class_names


def synthetic_tone(seconds=3.0, frequency=440.0):
    """Gelombang sinus pelan: cukup untuk menguji pipeline, bukan batuk sungguhan."""
    time = np.arange(int(SAMPLE_RATE * seconds)) / SAMPLE_RATE
    return (0.2 * np.sin(2 * np.pi * frequency * time)).astype(np.float32)


class ClassMapTests(unittest.TestCase):
    def test_class_map_has_521_classes_including_cough_and_silence(self):
        names = read_class_names()
        self.assertEqual(len(names), 521)
        self.assertIn("Cough", names)
        self.assertIn("Silence", names)


class PredictorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Muat model sekali untuk semua tes di kelas ini (memuatnya lambat).
        cls.predictor = CoughPredictor()

    def test_analyze_matches_predict(self):
        audio = synthetic_tone()
        analysis = self.predictor.analyze(audio)
        prediction = self.predictor.predict(audio)
        # Prediksi yang dijelaskan harus bernilai sama dengan prediksi biasa.
        self.assertAlmostEqual(analysis["wet_score"], prediction["wet_score"], places=6)
        self.assertEqual(analysis["frames"], prediction["frames"])

    def test_analyze_output_shape(self):
        """Satu entri timeline per frame, skor di [0, 1], jarak frame 0,48 detik, kelas terurut."""
        analysis = self.predictor.analyze(synthetic_tone(), top_k=3)
        self.assertEqual(len(analysis["timeline"]), analysis["frames"])
        self.assertEqual(len(analysis["top_classes"]), 3)
        for frame in analysis["timeline"]:
            self.assertTrue(0 <= frame["wet_score"] <= 1)
            self.assertTrue(0 <= frame["cough_score"] <= 1)
        starts = [frame["start"] for frame in analysis["timeline"]]
        self.assertEqual(starts[:3], [0.0, 0.48, 0.96])
        scores = [item["score"] for item in analysis["top_classes"]]
        self.assertEqual(scores, sorted(scores, reverse=True))


if __name__ == "__main__":
    unittest.main()
