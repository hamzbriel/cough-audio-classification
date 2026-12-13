"""Model hasil pelatihan: YAMNet beku → mean pooling → StandardScaler → Dense head.

Cara satu rekaman menjadi prediksi:

    gelombang (sampel 16 kHz)
      → YAMNet memotongnya menjadi frame 0,96 detik. Untuk setiap frame keluarannya:
          • embedding: 1024 angka yang menggambarkan karakter suara frame itu
          • 521 skor AudioSet: seberapa mirip frame itu dengan tiap jenis suara
      → mean pooling: rata-ratakan embedding semua frame menjadi SATU vektor 1024 angka
      → StandardScaler: skalakan setiap angka dengan cara yang sama seperti saat pelatihan
      → Dense head: satu "skor basah" antara 0 (kering) dan 1 (basah)
      → label: "wet" jika skor minimal sama dengan threshold, selain itu "dry"

YAMNet adalah model suara pretrained dari Google dan dipakai apa adanya
("beku"). Hanya scaler dan Dense head kecil yang dilatih di notebook, memakai
rekaman COUGHVID yang diberi label kering atau basah oleh dokter.

Notasi ukuran di komentar: T = jumlah frame, N = jumlah baris.
"""

import csv
import json
import threading
from pathlib import Path

import joblib
import numpy as np

from .audio import SAMPLE_RATE, prepare_waveform

# Susunan folder: <repo>/cough_project/models/ berisi file model hasil ekspor.
ROOT_DIR = Path(__file__).resolve().parents[1]
PROJECT_DIR = ROOT_DIR / "cough_project"
MODELS_DIR = PROJECT_DIR / "models"

# YAMNet menganalisis jendela 0,96 detik yang dimulai setiap 0,48 detik (jadi saling tumpang tindih setengah).
FRAME_WINDOW_SECONDS = 0.96
FRAME_HOP_SECONDS = 0.48
# YAMNet mengembalikan satu embedding sebesar ini untuk setiap frame.
EMBEDDING_SIZE = 1024
# Jumlah kelas suara AudioSet yang diberi skor oleh YAMNet.
NUM_CLASSES = 521
# Rentang yang diizinkan untuk threshold keputusan di aplikasi.
MIN_THRESHOLD = 0.05
MAX_THRESHOLD = 0.95


def read_config():
    """Memuat pengaturan eksperimen dan metrik test yang diekspor notebook."""
    return json.loads((PROJECT_DIR / "config.json").read_text(encoding="utf-8"))


def read_class_names(models_dir=MODELS_DIR):
    """Mengembalikan 521 nama kelas AudioSet, dengan urutan yang sama seperti skor YAMNet.

    Skor ke-i dari YAMNet milik nama kelas ke-i di daftar ini.
    """
    class_map = models_dir / "yamnet_savedmodel" / "assets" / "yamnet_class_map.csv"
    with open(class_map, encoding="utf-8", newline="") as file:
        return [row["display_name"] for row in csv.DictReader(file)]


def label_from_score(score, threshold=0.5):
    """Mengubah skor basah menjadi label: "wet" jika skor ≥ threshold, selain itu "dry".

    Sekaligus menjadi pengaman: skor atau threshold yang tidak valid memunculkan
    ValueError, bukan diam-diam menghasilkan label yang salah.
    """
    if not np.isfinite(score) or not 0 <= score <= 1:
        raise ValueError("Score model tidak valid.")
    if not MIN_THRESHOLD <= threshold <= MAX_THRESHOLD:
        raise ValueError("Threshold harus berada antara 0,05 dan 0,95.")
    return "wet" if score >= threshold else "dry"


class CoughPredictor:
    """Memuat tiga file model sekali, lalu mengklasifikasikan gelombang audio.

    Memuat TensorFlow dan YAMNet butuh beberapa detik, jadi buat satu objek
    lalu pakai ulang (aplikasi menyimpannya dengan `st.cache_resource`).

    Contoh:
        predictor = CoughPredictor()
        predictor.predict(waveform)   # → {"wet_score": 0.31, "frames": 20}
        predictor.analyze(waveform)   # → skor yang sama ditambah detail XAI
    """

    def __init__(self, models_dir=MODELS_DIR):
        # TensorFlow di-import di sini, bukan di atas file, supaya fungsi audio
        # dan tes tetap bisa jalan di komputer tanpa TensorFlow.
        import tensorflow as tf

        self.tf = tf
        # Model TensorFlow belum tentu aman jika dipakai dua permintaan di saat
        # yang sama, jadi lock memastikan hanya satu panggilan yang berjalan.
        self.lock = threading.Lock()

        # Model dilatih dengan audio 16 kHz; tolak jalan jika pengaturannya berbeda.
        self.config = read_config()
        if self.config["sample_rate"] != SAMPLE_RATE:
            raise ValueError("Sample rate konfigurasi model tidak sesuai.")

        # 1. YAMNet (pretrained dari Google, beku): audio → embedding + skor AudioSet.
        self.yamnet = tf.saved_model.load(str(models_dir / "yamnet_savedmodel"))
        # 2. StandardScaler yang di-fit pada data latih.
        #    Keamanan: joblib bisa menjalankan kode saat memuat file, jadi hanya muat
        #    file ini dari repositori ini, jangan dari sumber yang tidak dipercaya.
        self.scaler = joblib.load(models_dir / "yamnet_dense_scaler.joblib")
        # 3. Dense head yang dilatih di notebook. compile=False: kita hanya memprediksi, tidak melatih.
        self.head = tf.keras.models.load_model(models_dir / "yamnet_dense_head.keras", compile=False)

        # Nama kelas dipakai untuk mencari posisi "Cough" di antara 521 skor YAMNet.
        self.class_names = read_class_names(models_dir)
        if len(self.class_names) != NUM_CLASSES:
            raise ValueError("Class map YAMNet harus berisi 521 kelas AudioSet.")
        self.cough_index = self.class_names.index("Cough")
        self.silence_index = self.class_names.index("Silence")

    # -- Komponen dasar --------------------------------------------------------

    def _run_yamnet(self, waveform):
        """Menjalankan YAMNet pada sebuah gelombang audio.

        Mengembalikan:
            scores: array T×521, satu baris skor kelas AudioSet per frame.
            embeddings: array T×1024, satu embedding per frame.
        """
        with self.lock:
            # YAMNet juga mengembalikan spektrogram sebagai nilai ketiga; tidak kita pakai.
            scores, embeddings, _ = self.yamnet(self.tf.convert_to_tensor(waveform, dtype=self.tf.float32))
        return scores.numpy(), embeddings.numpy()

    def _run_head(self, features):
        """Menskalakan N baris fitur 1024 angka dan mengembalikan N skor basah dari Dense head."""
        # Penskalaan sama seperti saat pelatihan: setiap angka dari 1024 itu dikurangi
        # rata-rata lalu dibagi simpangan baku yang diukur dari data latih.
        scaled = self.scaler.transform(features).astype(np.float32)
        # training=False: jalan dalam mode prediksi (dropout dimatikan).
        # ravel() mengubah keluaran N×1 menjadi daftar datar berisi N skor.
        return self.head(scaled, training=False).numpy().ravel().astype(float)

    @staticmethod
    def _mean_features(embeddings):
        """Merata-ratakan T embedding frame menjadi satu vektor 1024 angka, sesuai data latih head."""
        # axis=0 merata-ratakan sepanjang frame (baris) dan mempertahankan 1024 kolom.
        features = embeddings.mean(axis=0).astype(np.float32)
        if features.shape != (EMBEDDING_SIZE,) or not np.isfinite(features).all():
            raise ValueError("Ekstraksi fitur tidak menghasilkan nilai yang valid.")
        return features

    def _clip_score(self, embeddings):
        """Skor basah untuk seluruh rekaman: mean pooling → scaler → Dense head."""
        features = self._mean_features(embeddings)
        # Head menerima tabel berisi baris; [None, :] mengubah vektor menjadi tabel 1×1024.
        score = float(self._run_head(features[None, :])[0])
        label_from_score(score)  # pengaman: error jika skor tidak berada di [0, 1]
        return score

    # -- API publik ------------------------------------------------------------

    def predict(self, audio):
        """Mengembalikan skor basah sebuah rekaman dan jumlah frame YAMNet-nya."""
        # Aturan amplitudo sama dengan notebook (dibagi puncak hanya jika lebih dari 1).
        waveform = prepare_waveform(audio)
        _, embeddings = self._run_yamnet(waveform)
        return {"wet_score": self._clip_score(embeddings), "frames": int(embeddings.shape[0])}

    def analyze(self, audio, top_k=5):
        """Memprediksi rekaman dan menjelaskannya dengan dua tampilan XAI dari notebook.

        YAMNet hanya dijalankan sekali; keluarannya dipakai ulang untuk prediksi
        dan kedua penjelasan.

        Tampilan temporal ("timeline"): Dense head diterapkan pada setiap frame,
        bukan pada rata-ratanya. Hasilnya menunjukkan momen mana yang terdengar
        basah. Head dilatih pada embedding rata-rata, jadi skor per frame hanya
        ilustrasi, bukan keluaran yang terkalibrasi.

        Tampilan semantik ("top_classes", "cough_score"): skor AudioSet milik
        YAMNet sendiri, dirata-ratakan sepanjang klip. Skor ini menunjukkan apa
        yang "didengar" YAMNet, misalnya "Cough" atau "Speech", untuk memastikan
        bahwa input memang batuk.

        Mengembalikan:
            Dict yang siap dijadikan JSON:
                wet_score         — prediksi (nilainya sama dengan predict())
                frames            — jumlah frame YAMNet (T)
                timeline          — per frame: waktu mulai, skor basah, skor Cough
                cough_score       — rata-rata skor "Cough" sepanjang klip
                silence_score     — rata-rata skor "Silence" sepanjang klip
                top_classes       — `top_k` kelas dengan skor rata-rata tertinggi
        """
        waveform = prepare_waveform(audio)
        scores, embeddings = self._run_yamnet(waveform)  # T×521 dan T×1024

        # Prediksinya sendiri: sama persis dengan predict().
        wet_score = self._clip_score(embeddings)

        # Tampilan temporal: satu skor basah per frame (T skor, bukan satu rata-rata).
        frame_wet_scores = self._run_head(embeddings.astype(np.float32))

        # Tampilan semantik: rata-ratakan setiap kelas AudioSet di semua frame → 521 angka.
        clip_scores = scores.mean(axis=0)
        # argsort mengurutkan dari kecil ke besar; [::-1] membaliknya supaya yang tertinggi di depan.
        top_indices = np.argsort(clip_scores)[::-1][:top_k]

        return {
            "wet_score": wet_score,
            "frames": int(embeddings.shape[0]),
            "frame_window_seconds": FRAME_WINDOW_SECONDS,
            "frame_hop_seconds": FRAME_HOP_SECONDS,
            "timeline": [
                {
                    # Frame ke-i dimulai i × 0,48 detik setelah awal audio.
                    "start": round(i * FRAME_HOP_SECONDS, 2),
                    "wet_score": float(frame_wet_scores[i]),
                    "cough_score": float(scores[i, self.cough_index]),
                }
                for i in range(len(frame_wet_scores))
            ],
            "cough_score": float(clip_scores[self.cough_index]),
            "silence_score": float(clip_scores[self.silence_index]),
            "top_classes": [
                {"name": self.class_names[i], "score": float(clip_scores[i])} for i in top_indices
            ],
        }
