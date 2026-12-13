"""Tes keamanan: FFmpeg hanya boleh membaca file audio lokal, tidak boleh URL atau playlist."""

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from coughlab import decode_audio


class DecoderSecurityTests(unittest.TestCase):
    def test_decoder_only_allows_local_audio_formats(self):
        """Memeriksa perintah FFmpeg tanpa benar-benar menjalankan FFmpeg."""
        # Hasil FFmpeg palsu: sampel 1 detik, supaya decoding berhasil.
        result = SimpleNamespace(returncode=0, stdout=np.ones(16000, dtype='<f4').tobytes())
        # patch mengganti subprocess.run, jadi perintah yang diterimanya bisa diperiksa.
        with patch('coughlab.audio.subprocess.run', return_value=result) as run:
            decode_audio(b'file contents', 'recording.wav')
        command = run.call_args.args[0]
        self.assertIn('-protocol_whitelist', command)
        self.assertEqual(command[command.index('-protocol_whitelist') + 1], 'file,pipe')
        self.assertIn('-format_whitelist', command)
        formats = command[command.index('-format_whitelist') + 1].split(',')
        self.assertEqual(set(formats), {'wav', 'matroska', 'webm', 'ogg', 'mp3', 'mov', 'flac'})
        # Whitelist hanya berlaku jika diletakkan sebelum file input (-i).
        self.assertLess(command.index('-format_whitelist'), command.index('-i'))
