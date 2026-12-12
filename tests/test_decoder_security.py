"""Security test: FFmpeg may only read local audio files, never URLs or playlists."""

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
        """Check the FFmpeg command line without running FFmpeg."""
        # A fake FFmpeg result: 1 second of samples, so decoding succeeds.
        result = SimpleNamespace(returncode=0, stdout=np.ones(16000, dtype='<f4').tobytes())
        # patch replaces subprocess.run, so we can inspect the command it was given.
        with patch('coughlab.audio.subprocess.run', return_value=result) as run:
            decode_audio(b'file contents', 'recording.wav')
        command = run.call_args.args[0]
        self.assertIn('-protocol_whitelist', command)
        self.assertEqual(command[command.index('-protocol_whitelist') + 1], 'file,pipe')
        self.assertIn('-format_whitelist', command)
        formats = command[command.index('-format_whitelist') + 1].split(',')
        self.assertEqual(set(formats), {'wav', 'matroska', 'webm', 'ogg', 'mp3', 'mov', 'flac'})
        # The whitelist only works when it comes before the input file (-i).
        self.assertLess(command.index('-format_whitelist'), command.index('-i'))
