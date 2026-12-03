import io
import sys
import unittest
from pathlib import Path

import numpy as np
from scipy.io import wavfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from inference import (
    SAMPLE_RATE, decode_audio, label_from_score, prepare_waveform,
    select_segment, wav_bytes
)


class AudioTests(unittest.TestCase):
    def test_stereo_resampling_and_replay(self):
        rate = 48000
        time = np.arange(rate * 2) / rate
        mono = (0.3 * np.sin(2 * np.pi * 440 * time)).astype(np.float32)
        stereo = np.column_stack([mono, mono])
        buffer = io.BytesIO()
        wavfile.write(buffer, rate, stereo)
        decoded = decode_audio(buffer.getvalue(), "recording.wav")
        self.assertEqual(decoded.shape, (SAMPLE_RATE * 2,))
        expected = mono[300:-300:9] * np.sqrt(2)
        np.testing.assert_allclose(decoded[100:-100:3], expected, atol=0.002)
        replay_rate, replay = wavfile.read(io.BytesIO(wav_bytes(decoded)))
        self.assertEqual(replay_rate, SAMPLE_RATE)
        self.assertEqual(replay.shape, decoded.shape)

    def test_default_amplitude_matches_notebook(self):
        audio = np.array([-1.6, 0.8, 0], dtype=np.float32)
        np.testing.assert_array_equal(prepare_waveform(audio), audio / 1.6)
        quiet = audio / 4
        np.testing.assert_array_equal(prepare_waveform(quiet), quiet)

    def test_audio_validation(self):
        for data, name in [(b"", "empty.wav"), (b"invalid", "broken.wav")]:
            with self.assertRaises(ValueError):
                decode_audio(data, name)
        for audio in [np.zeros(16000), np.array([np.nan]), np.ones((2, 2))]:
            with self.assertRaises(ValueError):
                prepare_waveform(audio)

    def test_segment_and_threshold(self):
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
