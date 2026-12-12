"""Audio input: decoding, validation, and preprocessing.

Every step here mirrors the training notebook so that the model sees audio
in exactly the same form it was trained on:

    any audio file → FFmpeg → mono, 16 kHz, float32 → (optional) segment
    → divide by peak only if the peak exceeds 1
"""

import io
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from scipy.io import wavfile

# YAMNet expects mono audio sampled at 16 kHz.
SAMPLE_RATE = 16000
# Upload limits that keep a request small and fast to process.
MAX_SECONDS = 60
MIN_SECONDS = 1
MAX_BYTES = 20 * 1024 * 1024
# File extensions accepted from the browser (uploads and microphone recordings).
ALLOWED_SUFFIXES = {".wav", ".webm", ".ogg", ".mp3", ".m4a", ".flac"}


def ffmpeg_path():
    """Return the FFmpeg executable: the system one if installed, else the bundled copy."""
    installed = shutil.which("ffmpeg")
    if installed:
        return installed
    # imageio-ffmpeg ships a static FFmpeg binary, so the app also works
    # on machines where FFmpeg was never installed.
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


def decode_audio(data, filename):
    """Decode raw file bytes into a mono 16 kHz float32 waveform.

    Args:
        data: The uploaded file content.
        filename: Original file name; only its extension is used.

    Returns:
        A 1-D NumPy array of samples in the range produced by FFmpeg.

    Raises:
        ValueError: With a user-friendly message when the file is empty, too
            large, in an unsupported format, unreadable, too short or too long,
            or contains only digital silence.
    """
    if not data:
        raise ValueError("File audio kosong. Silakan pilih atau rekam ulang audio.")
    if len(data) > MAX_BYTES:
        raise ValueError("Ukuran audio maksimal 20 MB.")

    suffix = Path(filename).suffix.lower()
    if suffix not in ALLOWED_SUFFIXES:
        raise ValueError("Format belum didukung. Gunakan WAV, WEBM, OGG, MP3, M4A, atau FLAC.")

    # The upload is written to a private temporary folder under a fixed name,
    # so the user's file name is never used as a path.
    with tempfile.TemporaryDirectory(prefix="coughlab_") as directory:
        input_path = Path(directory) / f"input{suffix}"
        input_path.write_bytes(data)
        command = [
            ffmpeg_path(), "-nostdin", "-v", "error",
            # Security: read local audio files only; no playlists or network URLs.
            "-protocol_whitelist", "file,pipe",
            "-format_whitelist", "wav,matroska,webm,ogg,mp3,mov,flac",
            "-i", str(input_path),
            # Drop video, stop just after the limit, downmix to mono, resample to 16 kHz.
            "-vn", "-t", str(MAX_SECONDS + 1), "-ac", "1", "-ar", str(SAMPLE_RATE),
            # Write raw little-endian float32 samples to stdout.
            "-f", "f32le", "pipe:1"
        ]
        try:
            result = subprocess.run(command, capture_output=True, timeout=45)
        except subprocess.TimeoutExpired as error:
            raise ValueError("Audio terlalu lama diproses. Coba file yang lebih pendek.") from error

    if result.returncode != 0:
        raise ValueError("Audio tidak dapat dibaca. Coba ekspor ulang sebagai WAV atau MP3.")
    # Interpret FFmpeg's raw bytes as float32 numbers ("<f4" = little-endian, 4 bytes).
    # .copy() because an array made from bytes is read-only.
    audio = np.frombuffer(result.stdout, dtype="<f4").copy()
    if not audio.size or not np.isfinite(audio).all():
        raise ValueError("Sinyal audio kosong atau tidak valid.")

    # Number of samples ÷ samples per second = length in seconds.
    duration = audio.size / SAMPLE_RATE
    if duration > MAX_SECONDS:
        raise ValueError("Durasi maksimal 60 detik. Potong rekaman sebelum mengunggah.")
    if duration < MIN_SECONDS:
        raise ValueError("Audio minimal 1 detik. Rekam beberapa suara batuk secara jelas.")
    # Every sample exactly 0 means the microphone recorded nothing at all.
    if np.max(np.abs(audio)) == 0:
        raise ValueError("Rekaman hanya berisi keheningan digital. Periksa mikrofon Anda.")
    return audio


def select_segment(audio, start=0.0, end=None):
    """Cut the part of the waveform between `start` and `end` seconds.

    `end=None` means "until the end of the recording". The selected part must
    be at least one second long, because YAMNet needs about one second of audio
    to produce its first frame.
    """
    duration = len(audio) / SAMPLE_RATE
    end = duration if end is None else float(end)
    start = float(start)
    # A small tolerance absorbs rounding from the browser's time values.
    if start < 0 or end > duration + 1e-6 or start >= end:
        raise ValueError("Rentang waktu audio tidak valid.")
    # Seconds → sample positions, e.g. 2.5 s × 16000 = sample 40000.
    segment = audio[round(start * SAMPLE_RATE):round(end * SAMPLE_RATE)].copy()
    if len(segment) < MIN_SECONDS * SAMPLE_RATE:
        raise ValueError("Bagian audio yang dipilih harus minimal 1 detik.")
    return segment


def prepare_waveform(audio):
    """Apply the notebook's amplitude rule and return a float32 waveform.

    The waveform is divided by its peak only when the peak exceeds 1. Quieter
    audio keeps its original loudness, exactly as during training.
    """
    waveform = np.asarray(audio, dtype=np.float32)
    if waveform.ndim != 1 or not waveform.size or not np.isfinite(waveform).all():
        raise ValueError("Sinyal harus berupa audio mono yang valid.")
    # The peak is the loudest sample, ignoring its sign.
    peak = float(np.max(np.abs(waveform)))
    if peak == 0:
        raise ValueError("Bagian audio yang dipilih hanya berisi keheningan digital.")
    if peak > 1:
        waveform = waveform / peak
    return waveform


def wav_bytes(audio):
    """Encode a waveform as 16-bit WAV bytes (used for playback and tests)."""
    waveform = prepare_waveform(audio)
    buffer = io.BytesIO()
    # float in [-1, 1] → 16-bit integer PCM.
    wavfile.write(buffer, SAMPLE_RATE, (waveform * 32767).astype(np.int16))
    return buffer.getvalue()
