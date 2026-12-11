# CoughLab

Aplikasi Streamlit untuk memprediksi **batuk kering (dry)** atau **batuk basah (wet)** dari file audio atau rekaman mikrofon. Model YAMNet, scaler, dan Dense sudah tersedia di repository. Setiap prediksi disertai penjelasan (XAI): skor per potongan waktu dan suara yang dikenali YAMNet.

## Identitas kelompok

**Mata kuliah:** Machine Learning

**Program studi:** Teknik Informatika

**Universitas:** Universitas Padjadjaran

| **NPM** | **Nama** |
| --- | --- |
| 140810240029 | Hamzah Abdillah Gabriela |
| 140810240061 | Renadi Wilantara |
| 140810240073 | Muhammad Rizky Khatami |

## Menjalankan aplikasi

Gunakan **Python 3.12 atau 3.13 64-bit**. Instalasi dependensi pertama membutuhkan internet; model sudah disertakan di repository.

### 1. Unduh repository

```powershell
git clone https://github.com/hamzbriel/cough-audio-classification.git
cd cough-audio-classification
```

Jika repository sudah tersedia, buka terminal di folder yang berisi `app.py`.

### 2. Instal dependensi dan jalankan

**Windows (PowerShell):**

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m streamlit run app.py
```

**Linux/macOS:**

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m streamlit run app.py
```

Pastikan `python` atau `python3` menunjuk ke versi yang disebutkan di atas. Perintah memakai Python di virtual environment secara langsung sehingga tidak perlu mengaktifkannya.

Buka [localhost:8501](http://localhost:8501). Biarkan terminal tetap terbuka selama aplikasi digunakan. Tekan **Ctrl+C** untuk menghentikannya.

### 3. Menjalankan kembali

Pembuatan virtual environment dan instalasi dependensi cukup dilakukan sekali, kecuali `requirements.txt` berubah. Pada penggunaan berikutnya, buka terminal di folder aplikasi dan jalankan:

```powershell
.venv\Scripts\python.exe -m streamlit run app.py
```

Di Linux/macOS gunakan `.venv/bin/python -m streamlit run app.py`.

## Struktur repository

```text
cough-audio-classification/
├── README.md
├── app.py                              # Titik masuk: menyusun keempat bagian halaman
├── sections/                           # Satu file per bagian halaman
│   ├── state.py                        # Model ter-cache, memori sesi, callback tombol
│   ├── sidebar.py                      # 1. Tema, pengaturan, info model
│   ├── audio_input.py                  # 2. Upload/rekam, pilih segmen, jalankan model
│   ├── result.py                       # 3. Label, score bar, ekspor JSON
│   └── explanation.py                  # 4. Penjelasan XAI
├── coughlab/                           # Logika model, tanpa Streamlit
│   ├── audio.py                        # Decoding, validasi, dan preprocessing audio
│   └── model.py                        # CoughPredictor: predict() dan analyze() (XAI)
├── ui/                                 # Komponen tampilan yang dipakai ulang
│   ├── theme.py                        # Token warna dan pilihan tema Sistem/Terang/Gelap
│   ├── components.py                   # Blok HTML: hero, label hasil, score bar, dll.
│   └── charts.py                       # Waveform, grafik temporal, dan kelas AudioSet
├── style.css                           # Aturan CSS (warna diambil dari ui/theme.py)
├── requirements.txt                    # Dependensi untuk menjalankan aplikasi
├── .streamlit/
│   └── config.toml                     # Tema terang/gelap, font, batas upload, alamat lokal
├── notebooks/
│   └── cough_dry_wet_yamnet_dense.ipynb # Notebook training dan evaluasi terbaru
├── cough_project/
│   ├── config.json                     # Konfigurasi dan metrik eksperimen terbaru
│   └── models/
│       ├── yamnet_dense_head.keras      # Dense classifier hasil training
│       ├── yamnet_dense_scaler.joblib   # StandardScaler yang di-fit pada train
│       └── yamnet_savedmodel/           # YAMNet lengkap: graph, variables, assets
├── check_model.py                      # Pemeriksaan checksum dan alur model
├── model_checksums.json                # SHA-256 artefak model yang disertakan
├── tests/
│   ├── test_inference.py               # Preprocessing dan aturan threshold
│   ├── test_model.py                   # Prediksi dan penjelasan XAI analyze()
│   ├── test_decoder_security.py        # Pembatasan decoder audio
│   └── test_microphone_reset.py        # Reset rekaman dan hasil prediksi
├── docs/
│   └── laporan-analisis.md             # Catatan pemeriksaan notebook versi sebelumnya
├── .gitignore
└── .gitattributes
```

[Notebook terbaru](notebooks/cough_dry_wet_yamnet_dense.ipynb) digunakan untuk training, evaluasi, dan ekspor model. **Aplikasi tidak menjalankan training**: aplikasi memakai model yang sudah tersedia dalam `cough_project/models/`. Isi SavedModel harus tetap lengkap.

Untuk membaca kode, mulai dari **`app.py`** (sekitar 40 baris): file ini memanggil `render_sidebar()`, `render_input()`, `render_result()`, dan `render_explanation()` secara berurutan. Setiap fungsi berada di file sendiri dalam **`sections/`**, dengan urutan yang sama seperti di layar. Logika model ada di **`coughlab/`** (tanpa Streamlit), sedangkan komponen tampilan yang dipakai ulang ada di **`ui/`**. Setiap fungsi memiliki docstring.

Notebook menyertakan output tabel dan grafik hasil eksperimen. Dataset/audio COUGHVID, cache fitur, dan ZIP hasil training tidak disertakan dalam repository. `docs/laporan-analisis.md` adalah catatan historis versi sebelumnya; ringkasan eksperimen terkini ada di README ini dan notebook terbaru.

## Eksperimen notebook terbaru

Notebook berfokus pada **pretrained YAMNet sebagai frozen feature extractor + Dense classifier**. Eksperimen model klasik pada versi sebelumnya sudah tidak digunakan dalam notebook terbaru.

1. **Seleksi label:** anotasi dokter dengan kualitas `good` atau `ok`, majority voting dry/wet, dan mengeluarkan kasus seri. Terpilih **2.247 rekaman**: 1.726 dry dan 521 wet.
2. **Persiapan audio:** FFmpeg mengubah rekaman menjadi mono 16 kHz float32; amplitude dibagi dengan peak hanya jika peak melebihi 1. Audit memeriksa sinyal dan hash audio.
3. **Pembagian data:** stratified split 70/15/15 dengan seed 42: **1.572 train, 337 validation, 338 test**. ID rekaman dan hash audio diperiksa agar tidak tumpang tindih antar split.
4. **Ekstraksi fitur:** mean pooling embedding YAMNet menghasilkan 1.024 fitur per rekaman. `StandardScaler` hanya di-fit pada train, lalu dipakai untuk validation dan test.
5. **Training:** menguji **8 konfigurasi Dense** dengan class weight balanced, optimizer Adam, binary cross-entropy, maksimum 80 epoch, dan batch size 32. Early stopping memantau `val_loss` dengan patience 10 dan mengembalikan bobot terbaik.
6. **Pemilihan model:** kandidat dipilih berdasarkan macro-F1 validation pada threshold 0,50. Test digunakan untuk pelaporan evaluasi akhir dalam alur notebook.

### Hasil delapan konfigurasi Dense

| Eksperimen | Units | Dropout | L2 | Learning rate | Macro-F1 validation |
| --- | --- | --- | --- | --- | --- |
| 1 | 32 | 0,3 | 0,001 | 0,0001 | 0,5544 |
| 2 | 32 | 0,5 | 0,001 | 0,0001 | 0,5771 |
| 3 | 64 | 0,3 | 0,001 | 0,0001 | 0,5459 |
| **4** | **64** | **0,5** | **0,001** | **0,0001** | **0,5916** |
| 5 | 64 | 0,5 | 0,01 | 0,0001 | 0,5562 |
| 6 | 64 | 0,5 | 0,001 | 0,0005 | 0,5529 |
| 7 | 128 | 0,5 | 0,001 | 0,0001 | 0,5485 |
| 8 | 128 | 0,5 | 0,01 | 0,0005 | 0,5322 |

Konfigurasi terbaik adalah **eksperimen 4**, dengan checkpoint terbaik pada **epoch 30**. Arsitekturnya: input 1.024 fitur → Dense 64 (ReLU, L2 0,001) → Dropout 0,5 → Dense 1 (sigmoid). Scaler dan model hasil ekspor inilah yang disertakan untuk aplikasi.

Notebook juga memuat **stratified bootstrap 1.000 kali** untuk confidence interval, verifikasi save/reload, serta XAI temporal dan semantik AudioSet. XAI merupakan analisis eksploratif terpisah; aplikasi tetap memprediksi dari rata-rata embedding seluruh audio/segmen. Score per frame tidak setara dengan penjelasan tervalidasi karena classifier dilatih pada rata-rata embedding per rekaman.

Eksperimen delapan konfigurasi merupakan pengembangan setelah evaluasi versi sebelumnya sudah diketahui, sehingga tidak boleh diklaim sebagai eksperimen baru yang sepenuhnya buta terhadap test set. Evaluasi memakai satu seed dan split per rekaman. Hasil test lengkap ditampilkan pada bagian berikutnya.

### Menjalankan notebook

Buka notebook di Kaggle dan tambahkan dataset **COUGHVID v3** dari tautan dataset pada bagian hasil. Notebook menggunakan path `/kaggle/input/` dan menyimpan hasil ke `/kaggle/working/cough_project/`. Environment training memerlukan TensorFlow Hub dan library analisis seperti Matplotlib, Seaborn, dan tqdm; `requirements.txt` di repository ditujukan untuk **aplikasi**, bukan seluruh environment training.

Notebook mengekspor model, scaler, konfigurasi, metrik/prediksi test, tabel eksperimen, cache fitur, grafik, dan ZIP hasil. Repository menyimpan notebook beserta output-nya serta artefak yang diperlukan aplikasi. Menjalankan web tidak memerlukan dataset atau menjalankan ulang notebook.

## Alur aplikasi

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
    G --> N[XAI temporal: Dense per frame + skor Cough]
    G --> O[XAI semantik: kelas AudioSet teratas]
```

1. **Input dan validasi:** `decode_audio()` menerima WAV, WEBM, OGG, MP3, M4A, atau FLAC, maksimal 20 MB dan 1–60 detik. FFmpeg mengubah audio menjadi mono 16 kHz.
2. **Preprocessing:** `select_segment()` memilih bagian minimal 1 detik. `prepare_waveform()` membagi amplitude dengan peak hanya jika peak melebihi 1, sesuai notebook.
3. **Ekstraksi fitur:** `CoughPredictor.analyze()` menjalankan YAMNet dan merata-ratakan embedding sepanjang waktu menjadi 1024 fitur.
4. **Klasifikasi:** fitur distandardisasi dengan scaler hasil training, lalu Dense menghasilkan wet score. `label_from_score()` membandingkannya dengan threshold, default 0,50.
5. **Hasil:** tampilkan label, score, dan threshold; hasil bisa diunduh sebagai JSON.
6. **Penjelasan (XAI):** dua analisis dari notebook.
   - *Temporal:* kepala Dense diterapkan ke embedding setiap frame (jendela 0,96 detik, langkah 0,48 detik) dan ditampilkan bersama skor "Cough" YAMNet. Model dilatih pada rata-rata frame, sehingga skor per frame hanya ilustrasi.
   - *Semantik:* lima kelas AudioSet dengan skor rata-rata tertinggi, serta skor Cough dibandingkan kelas teratas yang terdeteksi (atau kelas berikutnya jika kelas teratasnya Cough). Aplikasi memberi peringatan jika audio hampir tidak berisi batuk atau sebagian besar hening.

Model dimuat sekali dan di-cache. Perubahan threshold langsung memperbarui label tanpa menjalankan model ulang. Mengubah segmen memerlukan analisis ulang. **Reset rekaman** menghapus rekaman serta hasil lama; **Reset parameter ke default** memulihkan threshold dan pilihan audio utuh.

## Desain antarmuka

Tampilan mengikuti design system **UI UX Pro Max** gaya *Minimalism & Swiss Style*: dasar tinta dan putih, satu aksen biru, warna kelas **amber = kering** dan **biru = basah**, font Figtree untuk judul dan Noto Sans untuk teks. Aturan CSS mengikuti **Modern Web Guidance** (Google Chrome): kontras teks minimal 4,5:1, focus ring terlihat untuk keyboard, ukuran berbasis `rem`, dukungan *reduced motion* dan Windows High Contrast. Tema dapat dipilih di sidebar: **Sistem** (mengikuti pengaturan komputer), **Terang**, atau **Gelap**.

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
.venv\Scripts\python.exe -m unittest discover -s tests -v
.venv\Scripts\python.exe check_model.py
```

Di Linux/macOS, ganti `.venv\Scripts\python.exe` dengan `.venv/bin/python`.

`check_model.py` memverifikasi checksum lalu menjalankan model dengan nada sintetis. Hasilnya membuktikan alur teknis berjalan, bukan menilai kemampuan klasifikasi batuk. Coba izin mikrofon dan rekaman nyata di browser sebelum presentasi. Mikrofon memerlukan localhost atau HTTPS.
