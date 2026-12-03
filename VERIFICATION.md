# Pemeriksaan aplikasi

Dilakukan pada 1 Desember 2026 di Linux, Python 3.12.14, TensorFlow CPU 2.21.0, Keras 3.15.1, Streamlit 1.67.0, scikit-learn 1.6.1. Pengujian browser menggunakan Chromium headless.

## Hasil

| Pemeriksaan | Hasil |
| --- | --- |
| Memuat YAMNet SavedModel, scaler, dan Dense dari paket pengguna | Berhasil |
| Membandingkan prediksi Dense + scaler pada 338 fitur test tersimpan dengan hasil notebook | Semua label identik; selisih skor absolut maksimum 0,000000480 |
| Uji alur YAMNet → mean embedding → scaler → Dense dengan audio sintetis | Berhasil |
| Uji stereo 48 kHz menjadi mono 16 kHz dan pemutaran WAV | Berhasil |
| Normalisasi amplitudo sesuai aturan notebook | Berhasil |
| Penolakan input kosong, rusak, nonfinite, dan keheningan digital | Berhasil pada kasus uji |
| Pemilihan rentang dan aturan threshold | Berhasil |
| Halaman awal dan tombol analisis nonaktif tanpa audio | Berhasil |
| Upload WAV → preview → prediksi melalui browser | Berhasil |
| Perubahan threshold mengubah label tanpa ekstraksi ulang | Berhasil |
| Pengembalian threshold bawaan | Berhasil |
| Perubahan rentang menyembunyikan hasil lama dan dapat dianalisis ulang | Berhasil |
| Memilih mode rekaman mikrofon | Berhasil |
| Rekam → hentikan → preview → prediksi di browser dengan perangkat mikrofon simulasi | Berhasil |
| Tidak ada overflow horizontal body pada viewport 390 px dalam pemeriksaan browser | Berhasil |
| Kompilasi file Python | Berhasil |
| Konsistensi dependensi environment (`pip check`) | Berhasil |

Empat kelompok unit test dapat dijalankan ulang dengan `python -m unittest discover -s tests -v`.

## Batas pemeriksaan

- Audio browser yang dipakai untuk pemeriksaan teknis adalah sinyal sintetis, bukan tambahan sampel evaluasi kesehatan.
- Perbandingan 338 rekaman memakai fitur test yang sudah disimpan, sehingga memverifikasi kompatibilitas scaler/classifier; bukan decoding ulang 338 audio asli yang tidak disertakan dalam ZIP sumber.
- Mikrofon fisik laptop pengguna dan izin OS perlu diperiksa saat menjalankan aplikasi di perangkat pengguna. Pengujian rekaman di sini memakai mikrofon simulasi browser.
- Skrip Windows disediakan untuk instalasi dan peluncuran; tidak dieksekusi di Windows pada lingkungan pemeriksaan ini.
- Model tidak dilatih ulang, threshold default tetap 0,50, dan metrik test asli tidak diubah.

## Debugging lokal Windows — 1 Desember 2026

- Python lokal: 3.13.7; TensorFlow 2.21.0; Keras 3.15.1; Streamlit 1.67.0.
- Masalah terkonfirmasi: setup hanya memilih Python 3.12, sedangkan Python lokal adalah 3.13; launcher menolak berjalan tanpa .venv meskipun dependensi sudah tersedia di PATH.
- Perbaikan: setup menerima Python 3.12/3.13 64-bit; run memprioritaskan .venv dan memakai Python di PATH jika .venv belum tersedia.
- Uji regresi launcher gagal sebelum perbaikan dan lulus sesudahnya. Lima unit test lulus dengan `python -B -m unittest discover -s tests -v`.
- YAMNet, scaler, dan Dense berhasil dimuat. check_model.py menghasilkan wet_score 0.02843090146780014 dan 4 frame dari audio sintetis.
- Streamlit AppTest: halaman awal dan pergantian ke mode mikrofon tidak menghasilkan exception; tombol analisis nonaktif tanpa audio.
- Peluncuran nyata melalui run_windows.bat berhasil pada port 8502; endpoint /_stcore/health mengembalikan HTTP 200 dan ok.
- Tidak melakukan instalasi ulang dependensi atau menjalankan setup sampai instalasi pip. Mikrofon fisik dan interaksi upload melalui browser belum diuji ulang. Bobot model tidak diubah.