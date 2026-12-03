# CoughLab

Aplikasi Streamlit untuk memprediksi **batuk kering (dry)** atau **batuk basah (wet)** dari file audio atau rekaman mikrofon. Model YAMNet, scaler, dan Dense sudah tersedia di repository.

## Menjalankan aplikasi

Gunakan **Python 3.12 atau 3.13 64-bit**. Di Windows, jalankan `setup_windows.bat` sekali untuk instalasi, lalu `run_windows.bat`. Buka [localhost:8501](http://localhost:8501).

Alternatif melalui terminal dari folder repository:

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m streamlit run app.py
```

Linux/macOS: buat virtual environment, aktifkan dengan `source .venv/bin/activate`, lalu jalankan `python -m pip install -r requirements.txt` dan `python -m streamlit run app.py`.

## Struktur kode

```text
CoughLab/
├── app.py                  # Antarmuka dan alur interaksi pengguna
├── inference.py            # Validasi, decoding, preprocessing, dan prediksi
├── style.css               # Desain visual
├── requirements.txt        # Dependensi aplikasi
├── setup_windows.bat       # Instalasi Windows
├── run_windows.bat         # Menjalankan aplikasi Windows
├── .streamlit/config.toml  # Tema, batas upload, dan alamat lokal
├── cough_project/
│   ├── config.json         # Konfigurasi eksperimen dan metrik test
│   └── models/             # YAMNet SavedModel, scaler, dan Dense
├── check_model.py          # Pemeriksaan checksum dan alur model
├── model_checksums.json    # Sidik file model untuk mendeteksi perubahan
└── tests/                  # Pengujian audio, reset rekaman, dan launcher
```

Untuk menjelaskan kode, mulai dari **`app.py`**, lalu ikuti pemanggilan fungsi ke **`inference.py`**. Folder model adalah hasil pelatihan yang dipakai saat prediksi; isi SavedModel harus tetap lengkap. Konfigurasi eksperimen dipertahankan agar asal model dapat ditelusuri.

## Alur aplikasi untuk presentasi

```mermaid
flowchart TD
    A[Upload audio atau rekam mikrofon] --> B[Validasi file dan decoding FFmpeg]
    B --> C[Audio mono 16 kHz float32]
    C --> D[Pilih segmen opsional dan sesuaikan amplitude]
    D --> E[Preview audio dan waveform]
    E --> F[Klik Analisis suara batuk]
    F --> G[YAMNet: embedding per frame]
    G --> H[Mean pooling: 1024 fitur]
    H --> I[StandardScaler tersimpan]
    I --> J[Dense: wet score]
    J --> K{Score >= threshold?}
    K -->|Ya| L[Batuk basah]
    K -->|Tidak| M[Batuk kering]
```

1. **Input dan validasi:** `decode_audio()` menerima WAV, WEBM, OGG, MP3, M4A, atau FLAC, maksimal 20 MB dan 1–60 detik. FFmpeg mengubah audio menjadi mono 16 kHz.
2. **Preprocessing:** `select_segment()` memilih bagian minimal 1 detik. `prepare_waveform()` membagi amplitude dengan peak hanya jika peak melebihi 1, sesuai notebook.
3. **Ekstraksi fitur:** `CoughPredictor.predict()` menjalankan YAMNet dan merata-ratakan embedding sepanjang waktu menjadi 1024 fitur.
4. **Klasifikasi:** fitur distandardisasi dengan scaler hasil training, lalu Dense menghasilkan wet score. `label_from_score()` membandingkannya dengan threshold, default 0,50.
5. **Hasil:** tampilkan label, score, dan threshold; hasil bisa diunduh sebagai JSON.

Model dimuat sekali dan di-cache. Perubahan threshold langsung memperbarui label tanpa menjalankan model ulang. Mengubah segmen memerlukan analisis ulang. **Reset rekaman** menghapus rekaman serta hasil lama; **Reset parameter ke default** memulihkan threshold dan pilihan audio utuh.

## Keamanan dan batas penggunaan

Aplikasi disiapkan untuk **demo lokal di satu komputer**. Konfigurasi bawaan hanya mendengarkan `127.0.0.1`; tidak menyediakan login atau pembatasan jumlah permintaan untuk layanan publik.

- Ukuran file, durasi, sinyal tidak valid, keheningan digital, dan segmen terlalu pendek diperiksa. Proses decoding memiliki timeout 45 detik.
- FFmpeg dibatasi pada format audio yang didukung dan protokol `file,pipe`; playlist dan akses protokol jaringan tidak diizinkan oleh decoder.
- Nama file upload tidak dipakai sebagai path penyimpanan. File sementara dibersihkan setelah decoding. Audio yang aktif masih berada dalam sesi aplikasi.
- Model dan scaler dimuat dari paket lokal. Jangan menggantinya dengan file dari sumber tidak tepercaya; `joblib` dapat menjalankan kode ketika memuat file.
- `.gitignore` mengecualikan `.env`, secrets Streamlit, cache, dan virtual environment. Checksum mendeteksi perubahan file model terhadap daftar yang disertakan, bukan membuktikan kepercayaan sumbernya.

Untuk hosting publik, perlu peninjauan deployment: HTTPS, kontrol akses sesuai kebutuhan, pembatasan penggunaan/resource, pembaruan dependensi, dan kebijakan penyimpanan audio. Pemeriksaan kode dan tes ini bukan pentest atau jaminan bebas celah keamanan.

## Hasil model dan keterbatasan

Evaluasi notebook memakai **338 rekaman test**, audio utuh, dan threshold 0,50:

| Metrik | Nilai |
| --- | --- |
| Accuracy | 68,93% |
| Balanced accuracy | 62,14% |
| Macro-F1 | 0,6066 |
| ROC-AUC | 0,6406 |
| Recall wet | 49,37% |

Input diasumsikan berisi batuk. Bicara, musik, dan noise belum otomatis ditolak. Wet score belum dikalibrasi sebagai probabilitas klinis. Pembagian data dilakukan per rekaman, belum terverifikasi per peserta. Perubahan threshold atau segmen tidak memiliki metrik test baru. **Prediksi ini untuk eksperimen, bukan diagnosis medis.**

Dataset: [COUGHVID v3](https://www.kaggle.com/datasets/orvile/coughvid-v3).

## Pemeriksaan sebelum demo

```powershell
python -m unittest discover -s tests -v
python check_model.py
```

`check_model.py` memverifikasi checksum lalu menjalankan model dengan nada sintetis. Hasilnya membuktikan alur teknis berjalan, bukan menilai kemampuan klasifikasi batuk. Coba izin mikrofon dan rekaman nyata di browser sebelum presentasi. Mikrofon memerlukan localhost atau HTTPS.

Jika port 8501 dipakai, jalankan `python -m streamlit run app.py --server.port 8502`. Jika audio tidak terbaca, ekspor sebagai WAV. FFmpeg sistem dipakai jika tersedia; paket `imageio-ffmpeg` menjadi fallback.
