# CoughLab

Aplikasi Streamlit untuk klasifikasi suara batuk kering (dry) dan basah (wet), menggunakan model dari notebook COUGHVID Anda. Model sudah disertakan; tidak perlu melatih atau mengunduh ulang YAMNet.

## Menjalankan di Windows

1. Ekstrak seluruh ZIP ke folder biasa, misalnya `D:\CoughLab`. Jangan menjalankan langsung dari dalam ZIP.
2. Gunakan **Python 3.12 atau 3.13 64-bit** dari https://www.python.org/downloads/. Setup memakai Python pada PATH jika versinya sesuai, lalu mencoba launcher `py`.
3. Klik dua kali `setup_windows.bat`. Instalasi pertama membutuhkan internet dan dapat memerlukan beberapa menit karena TensorFlow cukup besar.
4. Setelah berhasil, klik `run_windows.bat`. Jika dependensi sudah terpasang pada Python di PATH, skrip ini juga dapat dijalankan langsung tanpa `.venv`. Environment `.venv` tetap diprioritaskan jika tersedia.
5. Buka **http://localhost:8501**. Biarkan terminal tetap terbuka; gunakan Ctrl+C untuk menghentikan aplikasi.

Jika menggunakan terminal, jalankan dari folder aplikasi:

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m streamlit run app.py
```

## Menjalankan di Linux atau macOS

Gunakan Python 3.12 dan virtual environment:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

FFmpeg sistem digunakan jika tersedia. Jika tidak, paket `imageio-ffmpeg` menyediakan binary-nya. Pada platform tanpa binary yang cocok, instal FFmpeg melalui pengelola paket sistem. Tampilan menggunakan fallback font lokal.

## Menggunakan aplikasi

1. Pilih **Upload audio** atau **Rekam mikrofon**.
2. Untuk upload, pilih WAV, WEBM, OGG, MP3, M4A, atau FLAC. Batas: 20 MB dan 1–60 detik.
3. Untuk merekam, izinkan mikrofon, mulai rekaman, batuk, lalu hentikan. Gunakan sekitar 5–10 detik di ruangan tenang.
4. Dengarkan audio pada pemutar sebelum memilih **Analisis suara batuk**.
5. Baca prediksi, skor wet, dan ambang. Hasil dapat diunduh sebagai JSON.

Mikrofon browser memerlukan localhost atau HTTPS dan izin mikrofon dari browser/OS. Pada Windows periksa Settings → Privacy & security → Microphone. Pilih perangkat yang sesuai melalui pengaturan situs browser. Tombol rekam tidak merekam otomatis.

## Parameter yang dapat diubah

| Parameter | Nilai bawaan | Pengaruh |
| --- | --- | --- |
| Ambang prediksi wet | 0,50 | Skor wet ≥ ambang menghasilkan wet. Nilai lebih rendah mempermudah prediksi wet. Label diperbarui tanpa menjalankan ulang YAMNet. |
| Pilih bagian audio | Nonaktif | Analisis rentang waktu pilihan, minimal 1 detik. Pemutar menampilkan bagian yang akan dianalisis. Klik analisis ulang setelah mengganti rentang. |
| Tampilkan gelombang suara | Aktif | Mengatur tampilan waveform saja. |

Ambang dan rentang audio adalah parameter inferensi. Learning rate, epoch, dan arsitektur memerlukan pelatihan ulang di notebook. Sample rate 16 kHz dan mean pooling dipertahankan sesuai model. Tombol pengembalian parameter memulihkan ambang 0,50 dan audio utuh.

## Kesesuaian dengan notebook

Alur: FFmpeg → mono 16 kHz float32 → audio utuh secara bawaan → bagi dengan peak jika peak > 1 → YAMNet → mean embedding 1024 → StandardScaler tersimpan → Dense tersimpan → ambang.

Pemutaran ulang memakai WAV PCM 16-bit untuk kompatibilitas browser; inferensi tetap menggunakan float32 sebelum konversi pemutar. Tidak ada denoising, pemotongan keheningan, atau perubahan bobot model. Hasil lama disembunyikan saat input atau rentang berubah. Model dimuat lokal dan di-cache. Akses model bersama dilindungi lock. Audio ditahan dalam sesi, bukan diarsipkan permanen; file decoding sementara dibersihkan setelah digunakan. Tidak ada API prediksi eksternal.

## Hasil dan batasan eksperimen

| Metrik test notebook | Nilai |
| --- | --- |
| Accuracy | 68,93% |
| Balanced accuracy | 62,14% |
| Macro-F1 | 0,6066 |
| ROC-AUC | 0,6406 |
| Recall wet | 49,37% |

Evaluasi memakai 338 rekaman test, audio utuh, dan ambang 0,50. Perubahan parameter aplikasi tidak memiliki metrik test baru. Pembagian data dilakukan per rekaman, belum terverifikasi per peserta. Aplikasi mengasumsikan audio berisi batuk; bicara, musik, atau noise belum ditolak otomatis. Keheningan digital, input rusak, dan rentang tidak valid ditolak. Skor sigmoid belum dikalibrasi sebagai probabilitas klinis. Prediksi eksperimen ini bukan diagnosis medis.

Dataset: https://www.kaggle.com/datasets/orvile/coughvid-v3

## Isi paket

- `app.py`: tampilan dan interaksi Streamlit.
- `inference.py`: decoding, preprocessing, dan prediksi.
- `cough_project/models/`: YAMNet SavedModel, Dense `.keras`, dan scaler.
- `cough_project/config.json`: konfigurasi asli dan metrik notebook.
- `requirements.txt`: dependensi aplikasi.
- `check_model.py`: uji teknis alur model dengan sinyal sintetis.
- `tests/test_inference.py`: uji preprocessing dan parameter.

Paket aplikasi hanya membawa model yang dipakai. Dataset, audio pelatihan, classifier pembanding, dan fitur eksperimen tidak diduplikasi.

## Pemeriksaan teknis

```bash
python -m unittest discover -s tests -v
python check_model.py
```

`check_model.py` memakai nada sintetis, bukan suara batuk. Keberhasilannya hanya membuktikan alur model berjalan. Rincian pemeriksaan terdapat dalam `VERIFICATION.md`.

## Jika muncul masalah

- **Model tidak ditemukan:** pastikan seluruh folder `cough_project/models` ikut diekstrak dan struktur folder tidak berubah.
- **Instalasi TensorFlow gagal:** pastikan Python 3.12 atau 3.13 64-bit dan gunakan environment baru. Lihat pesan pip untuk keterbatasan platform.
- **Audio gagal dibaca:** ekspor ulang sebagai WAV atau periksa FFmpeg.
- **Mikrofon tidak aktif:** gunakan localhost/HTTPS dan berikan izin browser serta OS.
- **Port dipakai:** jalankan `python -m streamlit run app.py --server.port 8502`.
- **Warning TensorFlow:** pesan informasi perangkat CPU bukan otomatis kegagalan aplikasi. Periksa apakah ada traceback atau kegagalan prediksi.
