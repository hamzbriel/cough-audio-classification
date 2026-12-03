# Laporan Analisis Notebook dan Repository CoughLab

Tanggal pemeriksaan: 3 Desember 2026

Bahan yang diperiksa:

- Notebook `ml-project (2).ipynb` (29 sel, 14 sel kode, semua sudah dijalankan di Kaggle dengan GPU, tanpa error).
- Repository ini pada commit `015473f` ("Remove BAT launchers and document terminal setup").

Yang **tidak** diperiksa: notebook belum dijalankan ulang, file audio COUGHVID tidak diunduh, dan unit test repository belum dijalankan karena FFmpeg, TensorFlow, dan Streamlit belum terpasang di komputer pemeriksa.

## 1. Ringkasan

Notebook baru adalah versi rapi dari pipeline YAMNet + Dense. Semua angka di notebook konsisten satu sama lain dan **sama persis** dengan angka di `cough_project/config.json`, README, dan paper. Tambahan utamanya ada tiga: eksperimen 6 konfigurasi Dense, dua analisis XAI, dan ekspor artefak untuk aplikasi.

Temuan terpenting:

1. **Bug checksum.** `check_model.py` gagal pada clone baru (diperbaiki di commit ini, lihat bagian 4).
2. **Konfigurasi Dense dipilih ulang setelah hasil test diketahui.** Pemenangnya konfigurasi yang sama dengan versi sebelumnya, tetapi urutan kerjanya perlu diungkapkan di paper.
3. **XAI temporal secara metodologis lemah.** Model diterapkan pada embedding per frame, padahal dilatih pada rata-rata embedding.
4. **XAI semantik memberi sinyal peringatan.** Pembeda terbesar antara prediksi wet dan dry adalah kelas *Silence*, bukan ciri batuk.

## 2. Pipeline notebook

| Tahap | Isi | Hasil |
| --- | --- | --- |
| Label | Suara dokter valid jika `cough_type` dry/wet dan `quality` good/ok; mayoritas; seri dibuang | 34.434 rekaman → 2.247 terpilih (1.726 dry, 521 wet); 32.180 tanpa suara valid; 7 seri; 37 ada beda pendapat |
| Format | Rekaman terpilih hanya `.webm` (2.182) dan `.ogg` (65) | Tidak ada `.wav` asli yang terpilih |
| Audio | FFmpeg → 16 kHz mono float32; audit durasi, peak, RMS, SHA-256 | 2.247 berhasil, 0 gagal, 0 duplikat, 0 di bawah 1 detik, 347 dengan peak > 1 |
| Split | Stratified 70/15/15, seed 42, cek tumpang tindih ID dan hash | Train 1.208/364, validasi 259/78, test 259/79 (dry/wet) |
| Fitur | YAMNet beku, mean pooling 1024 dimensi + rata-rata skor 521 kelas AudioSet | (1572, 1024), (337, 1024), (338, 1024) |
| Baseline | Dummy, LR, SVM, RF dengan class weight | Macro-F1 validasi: LR 0,5379, SVM 0,5365, Dummy 0,4346, RF 0,4317 |
| GridSearchCV | LR dan SVM, 5-fold, macro-F1 | Terbaik LR C=0,01 balanced: CV 0,5556 ± 0,0212, validasi 0,5427 |
| Dense | 6 konfigurasi, early stopping pada val_loss, dipilih dengan macro-F1 validasi | Terbaik units 64, dropout 0,5, L2 0,001, lr 0,0001: validasi 0,5916, epoch terbaik 30 |
| Test | Threshold 0,50 | Accuracy 0,6893; balanced accuracy 0,6214; macro-F1 0,6066; ROC-AUC 0,6406; AP wet 0,3566 |
| Bootstrap | 1.000 resample per kelas | Macro-F1 0,6066 [0,5488–0,6628]; recall wet 0,4937 [0,3921–0,5953] |

Hal yang sudah baik: label dan audio diaudit, ada pemeriksaan kebocoran ID dan hash, scaler hanya di-fit pada data train, ada baseline Dummy, ada CI, dan save/reload model diverifikasi.

## 3. Catatan metodologi

### 3.1 Pemilihan konfigurasi Dense

Konfigurasi `64 / 0,5 / 0,001 / 0,0001` sudah dipakai dan sudah diuji pada test set sebelum eksperimen 6 konfigurasi ditambahkan. Markdown sel 15 juga menyebut tujuannya agar pilihan arsitektur "memiliki dasar eksperimen". Karena itu eksperimen ini adalah pembenaran setelah hasil diketahui, bukan pemilihan yang buta terhadap test. Hasil test tidak berubah, tetapi paper harus menuliskan urutan ini apa adanya.

Selain itu:

- Validasi dipakai dua kali: untuk early stopping dan untuk memilih konfigurasi. Skor validasi 0,5916 cenderung optimis.
- Hanya satu seed. Selisih konfigurasi 2 (0,5916) dan konfigurasi 1 (0,5771) kemungkinan masih dalam variasi acak.
- Konfigurasi 1 (32 unit) justru punya ROC-AUC validasi lebih tinggi (0,6206 dibanding 0,6087). Pemenang bergantung pada metrik yang dipakai.

### 3.2 XAI temporal (sel 24)

Classifier dilatih pada **rata-rata** embedding seluruh rekaman. Di sel ini classifier yang sama diterapkan pada embedding **satu frame**. Sebaran embedding per frame berbeda (variansnya lebih besar, ada frame hening, ada frame batuk), dan scaler di-fit pada rata-rata. Akibatnya probabilitas per frame berada di luar sebaran data latih dan tidak bisa dibaca sebagai "di detik ini model melihat ciri wet".

Contoh juga dipilih dari prediksi benar yang paling yakin, sehingga grafiknya cenderung meyakinkan. Kalau dipakai di paper, sebut sebagai ilustrasi kualitatif, bukan bukti. Waktu frame `i * 0,48` adalah awal jendela 0,96 detik, bukan titik tengahnya.

### 3.3 XAI semantik (sel 26)

Pengelompokan memakai **prediksi** model, bukan label dokter, jadi yang dijelaskan adalah perilaku model. Hasilnya:

| Kelas AudioSet | Rata-rata prediksi dry | Rata-rata prediksi wet | Selisih |
| --- | --- | --- | --- |
| Silence | 0,3966 | 0,1795 | −0,2171 |
| Cough | 0,2479 | 0,3208 | +0,0729 |
| Throat clearing | 0,1207 | 0,1746 | +0,0539 |

Selisih *Silence* tiga kali lebih besar daripada *Cough*. Artinya model kemungkinan besar memakai porsi keheningan atau kepadatan batuk dalam rekaman. Itu jalan pintas: lebih banyak batuk per rekaman belum tentu berarti batuk basah. Ini cocok dengan keterbatasan mean pooling yang sudah disebut di paper. Saran pemeriksaan:

- korelasi skor wet dengan skor *Silence*, RMS, dan durasi rekaman, dipisah per label sebenarnya;
- ulangi pelatihan dengan rata-rata hanya pada frame yang skor *Cough*-nya tinggi, lalu bandingkan ROC-AUC.

### 3.4 Lain-lain

- Split per rekaman, bukan per orang. COUGHVID tidak punya ID pengguna, jadi satu orang bisa muncul di train dan test.
- Accuracy test (0,6893) lebih rendah daripada model yang selalu menebak dry (0,7663). Balanced accuracy dan macro-F1 tetap metrik utama.
- Belum ada CI untuk ROC-AUC.

## 4. Repository

### 4.1 Bug yang diperbaiki di commit ini

`model_checksums.json` mencatat SHA-256 `yamnet_class_map.csv` dari salinan berakhiran baris CRLF (`cdf24d19…`). File yang di-commit berakhiran LF (`b03d48f9…`). `.gitattributes` menandai folder model `-text`, jadi Git tidak mengubahnya saat checkout. Akibatnya, pada clone baru `check_model.py` selalu berhenti dengan "File model berubah atau rusak".

Sudah dicek: hash file di repo setelah diubah ke CRLF sama dengan `cdf24d19…`, dan enam file model lain cocok dengan checksum. Commit ini mengganti nilai checksum menjadi hash file yang benar-benar ada di repo. Isi model tidak diubah.

### 4.2 Kesesuaian notebook dan repository

- `config.json` di repo masih bernama `yamnet_mean_pooling_dense_v1`, sedangkan notebook baru mengekspor `yamnet_mean_pooling_dense_v2_revised` dan menambahkan `best_dense_hyperparameters`.
- Val macro-F1, epoch terbaik, dan semua metrik test identik. Kemungkinan besar bobot model sama, tetapi file model dari notebook baru belum ada untuk dibandingkan checksum-nya.
- Kalau `config.json` diganti dengan versi notebook baru, beberapa kunci di versi repo akan hilang (`tensorflow_version`, `selection_metric`, `checkpoint_selection`, `candidate_selection`, `training_data`). Aplikasi hanya membaca `sample_rate` dan `test_metrics`, jadi tetap berjalan, tetapi jejak eksperimennya berkurang.
- Notebook belum ada di repository.

### 4.3 Aplikasi

Struktur kodenya rapi: `app.py` untuk tampilan, `inference.py` untuk logika, dan ada tes untuk decoder, preprocessing, dan reset mikrofon. Preprocessing di aplikasi sama dengan notebook: 16 kHz mono, dibagi peak hanya jika peak > 1, mean pooling, scaler tersimpan, threshold 0,50. Pengamanan decoder (whitelist protokol dan format, batas ukuran dan durasi, timeout) sudah baik, dan README jujur soal batas penggunaan.

Catatan:

- Aplikasi menerima audio sampai 60 detik dan potongan minimal 1 detik, padahal model dilatih pada rekaman 1,4–10 detik (rata-rata sekitar 8,4 detik). Hasil untuk input yang jauh di luar rentang itu belum teruji.
- Rekaman mikrofon dan file dari aplikasi lain berbeda dengan rekaman COUGHVID. README sudah menyatakan hasilnya bukan diagnosis.
- `tests/test_microphone_reset.py` punya fallback ke folder `CoughLab` yang tidak ada di repo. Tidak berbahaya, tetapi sebaiknya dihapus.

## 5. Dampak ke paper

1. Bagian metode menyebut satu konfigurasi Dense. Perlu ditambah tabel 6 konfigurasi beserta catatan bahwa eksperimen ini dibuat setelah hasil test versi sebelumnya diketahui.
2. Kalau XAI dimasukkan, beri catatan seperti bagian 3.2 dan 3.3, dan masukkan temuan *Silence* ke pembahasan sebagai kemungkinan jalan pintas.
3. Angka test, bootstrap, dan split di paper sudah sesuai dengan notebook ini. Tidak ada yang perlu diganti.

## 6. Saran berikutnya

1. Masukkan notebook ke repository bersama `config.json` versi barunya, lalu perbarui `model_checksums.json` jika file model ikut berubah.
2. Jalankan `python -m unittest discover -s tests -v` dan `python check_model.py` pada clone baru.
3. Ulangi pelatihan Dense dengan beberapa seed dan laporkan rata-rata ± simpangan baku.
4. Hitung CI untuk ROC-AUC dengan bootstrap yang sama.
5. Uji hipotesis *Silence* (bagian 3.3) sebelum XAI dijadikan klaim.
