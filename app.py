"""CoughLab: aplikasi Streamlit yang mengklasifikasikan rekaman batuk sebagai kering atau basah.

Streamlit menjalankan ulang file ini dari atas ke bawah setiap kali pengguna
mengklik sesuatu. Halaman dibangun dari empat bagian, masing-masing di file
tersendiri di dalam `sections/`:
    1. Sidebar        — tema, pengaturan analisis, informasi model
    2. Kartu input    — unggah atau rekam audio, pilih potongan, dengarkan
    3. Kartu hasil    — prediksi, bar skor, dan ekspor JSON
    4. Penjelasan     — alasan model memberi skor ini (XAI dari notebook)

Kode model ada di `coughlab/`; potongan tampilan yang dipakai ulang ada di `ui/`.
"""

import streamlit as st

from coughlab import read_config
from sections.audio_input import render_input
from sections.explanation import render_explanation
from sections.result import render_reading_guide, render_result
from sections.sidebar import render_sidebar
from sections.state import current_prediction
from ui import components
from ui.theme import apply_theme

# Harus menjadi perintah Streamlit pertama: judul tab browser, ikon, dan tata letak lebar penuh.
st.set_page_config(page_title="CoughLab · Klasifikasi suara batuk", page_icon="∿", layout="wide")
apply_theme()  # warna mode terang/gelap + style.css

# 1. Sidebar: mengembalikan pengaturan yang dipilih pengguna.
threshold, crop_enabled, show_waveform = render_sidebar(read_config())
components.hero()

# 2 dan 3. Dua kolom berdampingan: input di kiri (lebih lebar), hasil di kanan.
input_col, result_col = st.columns([1.3, 1], gap="large")
with input_col:
    selection = render_input(threshold, crop_enabled, show_waveform)
# Hasil terakhir, tetapi hanya jika masih milik audio yang sedang ditampilkan.
prediction = current_prediction(selection)
with result_col:
    render_result(selection, prediction, threshold, crop_enabled)
    render_reading_guide()

# 4. Penjelasan baru bermakna setelah ada hasil.
if prediction is not None:
    render_explanation(selection, prediction, threshold)

components.footnote()
