"""Bagian-bagian halaman CoughLab, satu modul untuk setiap bagian layar.

    state.py        — memori sesi, model yang di-cache, callback tombol
    sidebar.py      — 1. pengaturan dan informasi model
    audio_input.py  — 2. unggah atau rekam audio, dengarkan, jalankan model
    result.py       — 3. prediksi, bar skor, ekspor JSON
    explanation.py  — 4. alasan model memberi skor ini (XAI)

`app.py` memanggilnya dengan urutan ini; baca file-filenya dengan urutan yang sama.
"""
