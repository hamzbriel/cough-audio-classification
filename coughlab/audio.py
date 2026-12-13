"""Input audio: decoding, validasi, dan praproses.

Setiap langkah di sini sama dengan notebook pelatihan, supaya model menerima
audio dalam bentuk yang persis sama seperti saat dilatih:

    file audio apa pun → FFmpeg → mono, 16 kHz, float32 → (opsional) potongan
    → dibagi nilai puncak hanya jika puncaknya lebih dari 1
"""

import io
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from scipy.io import wavfile

# YAMNet membutuhkan audio mono dengan sample rate 16 kHz.
SAMPLE_RATE = 16000
# Batas unggahan supaya permintaan tetap kecil dan cepat diproses.
MAX_SECONDS = 60
MIN_SECONDS = 1
MAX_BYTES = 20 * 1024 * 1024
# Ekstensi file yang diterima dari browser (unggahan dan rekaman mikrofon).
ALLOWED_SUFFIXES = {".wav", ".webm", ".ogg", ".mp3", ".m4a", ".flac"}


def ffmpeg_path():
    """Mengembalikan program FFmpeg: milik sistem jika terpasang, jika tidak salinan bawaan."""
    installed = shutil.which("ffmpeg")
    if installed:
        return installed
    # imageio-ffmpeg membawa file FFmpeg siap pakai, jadi aplikasi tetap jalan
    # di komputer yang belum pernah memasang FFmpeg.
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


def decode_audio(data, filename):
    """Mengubah isi file mentah menjadi gelombang mono 16 kHz bertipe float32.

    Argumen:
        data: Isi file yang diunggah.
        filename: Nama file asli; hanya ekstensinya yang dipakai.

    Mengembalikan:
        Array NumPy 1 dimensi berisi sampel audio dari FFmpeg.

    Error:
        ValueError: Dengan pesan yang mudah dipahami pengguna jika file kosong,
            terlalu besar, formatnya tidak didukung, tidak terbaca, terlalu
            pendek atau panjang, atau hanya berisi keheningan digital.
    """
    if not data:
        raise ValueError("File audio kosong. Silakan pilih atau rekam ulang audio.")
    if len(data) > MAX_BYTES:
        raise ValueError("Ukuran audio maksimal 20 MB.")

    suffix = Path(filename).suffix.lower()
    if suffix not in ALLOWED_SUFFIXES:
        raise ValueError("Format belum didukung. Gunakan WAV, WEBM, OGG, MP3, M4A, atau FLAC.")

    # File unggahan ditulis ke folder sementara pribadi dengan nama tetap,
    # jadi nama file dari pengguna tidak pernah dipakai sebagai path.
    with tempfile.TemporaryDirectory(prefix="coughlab_") as directory:
        input_path = Path(directory) / f"input{suffix}"
        input_path.write_bytes(data)
        command = [
            ffmpeg_path(), "-nostdin", "-v", "error",
            # Keamanan: hanya membaca file audio lokal; tanpa playlist atau URL jaringan.
            "-protocol_whitelist", "file,pipe",
            "-format_whitelist", "wav,matroska,webm,ogg,mp3,mov,flac",
            "-i", str(input_path),
            # Buang video, berhenti sedikit setelah batas, jadikan mono, ubah ke 16 kHz.
            "-vn", "-t", str(MAX_SECONDS + 1), "-ac", "1", "-ar", str(SAMPLE_RATE),
            # Tulis sampel float32 mentah (little-endian) ke stdout.
            "-f", "f32le", "pipe:1"
        ]
        try:
            result = subprocess.run(command, capture_output=True, timeout=45)
        except subprocess.TimeoutExpired as error:
            raise ValueError("Audio terlalu lama diproses. Coba file yang lebih pendek.") from error

    if result.returncode != 0:
        raise ValueError("Audio tidak dapat dibaca. Coba ekspor ulang sebagai WAV atau MP3.")
    # Baca byte mentah dari FFmpeg sebagai angka float32 ("<f4" = little-endian, 4 byte).
    # .copy() karena array yang dibuat dari bytes bersifat read-only.
    audio = np.frombuffer(result.stdout, dtype="<f4").copy()
    if not audio.size or not np.isfinite(audio).all():
        raise ValueError("Sinyal audio kosong atau tidak valid.")

    # Jumlah sampel ÷ sampel per detik = panjang audio dalam detik.
    duration = audio.size / SAMPLE_RATE
    if duration > MAX_SECONDS:
        raise ValueError("Durasi maksimal 60 detik. Potong rekaman sebelum mengunggah.")
    if duration < MIN_SECONDS:
        raise ValueError("Audio minimal 1 detik. Rekam beberapa suara batuk secara jelas.")
    # Semua sampel tepat 0 berarti mikrofon sama sekali tidak merekam apa pun.
    if np.max(np.abs(audio)) == 0:
        raise ValueError("Rekaman hanya berisi keheningan digital. Periksa mikrofon Anda.")
    return audio


def select_segment(audio, start=0.0, end=None):
    """Memotong bagian gelombang antara detik `start` dan `end`.

    `end=None` berarti "sampai akhir rekaman". Potongan yang dipilih minimal
    satu detik, karena YAMNet butuh sekitar satu detik audio untuk
    menghasilkan frame pertamanya.
    """
    duration = len(audio) / SAMPLE_RATE
    end = duration if end is None else float(end)
    start = float(start)
    # Toleransi kecil untuk menampung pembulatan nilai waktu dari browser.
    if start < 0 or end > duration + 1e-6 or start >= end:
        raise ValueError("Rentang waktu audio tidak valid.")
    # Detik → posisi sampel, misalnya 2,5 s × 16000 = sampel ke-40000.
    segment = audio[round(start * SAMPLE_RATE):round(end * SAMPLE_RATE)].copy()
    if len(segment) < MIN_SECONDS * SAMPLE_RATE:
        raise ValueError("Bagian audio yang dipilih harus minimal 1 detik.")
    return segment


def prepare_waveform(audio):
    """Menerapkan aturan amplitudo dari notebook dan mengembalikan gelombang float32.

    Gelombang dibagi nilai puncaknya hanya jika puncak lebih dari 1. Audio
    yang lebih pelan dibiarkan dengan kerasnya semula, sama seperti saat pelatihan.
    """
    waveform = np.asarray(audio, dtype=np.float32)
    if waveform.ndim != 1 or not waveform.size or not np.isfinite(waveform).all():
        raise ValueError("Sinyal harus berupa audio mono yang valid.")
    # Puncak adalah sampel paling keras, tanpa melihat tanda plus/minus.
    peak = float(np.max(np.abs(waveform)))
    if peak == 0:
        raise ValueError("Bagian audio yang dipilih hanya berisi keheningan digital.")
    if peak > 1:
        waveform = waveform / peak
    return waveform


def wav_bytes(audio):
    """Mengubah gelombang menjadi bytes WAV 16-bit (untuk pemutar audio dan tes)."""
    waveform = prepare_waveform(audio)
    buffer = io.BytesIO()
    # float dalam rentang [-1, 1] → bilangan bulat PCM 16-bit.
    wavfile.write(buffer, SAMPLE_RATE, (waveform * 32767).astype(np.int16))
    return buffer.getvalue()
