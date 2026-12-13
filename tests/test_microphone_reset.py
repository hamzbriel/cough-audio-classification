"""Tes aplikasi: "Reset rekaman" menghapus rekaman dan hasil, tetapi mempertahankan pengaturan.

AppTest menjalankan app.py tanpa browser, jadi widget bisa diklik dari kode.
"""

import io
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.io import wavfile
from streamlit.testing.v1 import AppTest

APP_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP_DIR))


class MicrophoneResetTests(unittest.TestCase):
    def test_reset_clears_recording_and_prediction_but_keeps_settings(self):
        recording = io.BytesIO()
        wavfile.write(recording, 16000, np.full(32000, 0.1, dtype=np.float32))
        recording.name = "recording.wav"
        initial_key = []

        # Mikrofon palsu: hanya mengembalikan rekaman untuk perekam pertama.
        # Setelah reset, perekam mendapat key baru dan kembali kosong.
        def audio_input(*args, **kwargs):
            key = kwargs.get("key")
            if not initial_key:
                initial_key.append(key)
            return recording if key == initial_key[0] else None

        with patch("streamlit.audio_input", side_effect=audio_input):
            app = AppTest.from_file(str(APP_DIR / "app.py")).run(timeout=30)
            app.radio[0].set_value("Rekam mikrofon").run(timeout=30)
            self.assertFalse(app.exception)
            app.slider(key="threshold").set_value(0.6).run(timeout=30)
            # Anggap analisis sudah pernah dijalankan dan slider potongan sudah ada.
            app.session_state["last_prediction"] = {"signature": None}
            app.session_state["range_old"] = (0.0, 1.0)
            buttons = [b for b in app.button if b.label == "Reset rekaman"]
            self.assertEqual(len(buttons), 1, "Reset rekaman button missing")
            buttons[0].click().run(timeout=30)
            self.assertFalse(app.exception)
            # Semua hal tentang rekaman lama sudah hilang…
            for key in ("last_prediction", "decode_key", "decoded_audio", "range_old"):
                self.assertNotIn(key, app.session_state)
            # …tetapi threshold pilihan pengguna tetap dipertahankan.
            self.assertEqual(app.slider(key="threshold").value, 0.6)
            self.assertTrue(next(b for b in app.button if b.label == "Analisis suara batuk").disabled)
