"""Tes untuk fungsi audio: decoding, aturan amplitudo, validasi, potongan, threshold."""

import io
import sys
import unittest
from pathlib import Path

import numpy as np
from scipy.io import wavfile

# Supaya folder utama repositori bisa di-import saat tes dijalankan dari folder lain.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from coughlab import (
    SAMPLE_RATE, decode_audio, label_from_score, prepare_waveform,
    select_segment, wav_bytes
)


class AudioTests(unittest.TestCase):
    def test_stereo_resampling_and_replay(self):
        """WAV stereo 48 kHz keluar sebagai mono 16 kHz dan bisa diputar."""
        rate = 48000
        time = np.arange(rate * 2) / rate
        mono = (0.3 * np.sin(2 * np.pi * 440 * time)).astype(np.float32)
        stereo = np.column_stack([mono, mono])
        buffer = io.BytesIO()
        wavfile.write(buffer, rate, stereo)
        decoded = decode_audio(buffer.getvalue(), "recording.wav")
        self.assertEqual(decoded.shape, (SAMPLE_RATE * 2,))
        # 48 kHz → 16 kHz mengambil setiap sampel ke-3, jadi sampel hasil ke-3k sama dengan
        # sampel asli ke-9k. FFmpeg mencampur dua kanal yang sama menjadi mono sebagai (L + R) / √2 = √2 · L.
        # Sampel pertama dan terakhir dilewati karena resampling mengaburkan bagian tepi.
        expected = mono[300:-300:9] * np.sqrt(2)
        np.testing.assert_allclose(decoded[100:-100:3], expected, atol=0.002)
        replay_rate, replay = wavfile.read(io.BytesIO(wav_bytes(decoded)))
        self.assertEqual(replay_rate, SAMPLE_RATE)
        self.assertEqual(replay.shape, decoded.shape)

    def test_default_amplitude_matches_notebook(self):
        """Audio keras dibagi nilai puncaknya; audio pelan dibiarkan."""
        audio = np.array([-1.6, 0.8, 0], dtype=np.float32)
        np.testing.assert_array_equal(prepare_waveform(audio), audio / 1.6)
        quiet = audio / 4
        np.testing.assert_array_equal(prepare_waveform(quiet), quiet)

    def test_audio_validation(self):
        """Input kosong, rusak, hening, NaN, atau stereo ditolak dengan ValueError."""
        for data, name in [(b"", "empty.wav"), (b"invalid", "broken.wav")]:
            with self.assertRaises(ValueError):
                decode_audio(data, name)
        for audio in [np.zeros(16000), np.array([np.nan]), np.ones((2, 2))]:
            with self.assertRaises(ValueError):
                prepare_waveform(audio)

    def test_segment_and_threshold(self):
        """Potongan harus valid dan ≥ 1 detik; skor yang sama dengan threshold dihitung basah."""
        audio = np.ones(SAMPLE_RATE * 3, dtype=np.float32)
        self.assertEqual(len(select_segment(audio, 1, 2.5)), SAMPLE_RATE * 1.5)
        with self.assertRaises(ValueError):
            select_segment(audio, 1, 1.5)
        with self.assertRaises(ValueError):
            select_segment(audio, -1, 2)
        self.assertEqual(label_from_score(0.5, 0.5), "wet")
        self.assertEqual(label_from_score(0.5, 0.6), "dry")
        with self.assertRaises(ValueError):
            label_from_score(float("nan"))


if __name__ == "__main__":
    unittest.main()
