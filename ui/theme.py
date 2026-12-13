"""Design token untuk bagian HTML khusus di aplikasi.

Streamlit mewarnai widget bawaannya dari `.streamlit/config.toml`. Bagian khusus
(hero, label hasil, bar skor, grafik penjelasan) memakai warna di bawah ini.
Warna ditulis ke variabel CSS (`--color-...`), jadi `style.css` tidak pernah
berisi warna yang ditulis langsung, dan setiap tema punya nilainya sendiri.
"""

import json
from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components

STYLE_FILE = Path(__file__).resolve().parents[1] / "style.css"

# Satu entri per token: (nilai mode terang, nilai mode gelap).
# Warna teks memenuhi rasio kontras 4,5:1 terhadap latarnya (WCAG AA).
TOKENS = {
    # Mode terang: halaman abu-abu lembut supaya kartu putih terlihat menonjol.
    "bg": ("#F1F5F9", "#0B1120"),
    "card": ("#FFFFFF", "#111A2E"),
    "surface": ("#F8FAFC", "#111A2E"),
    "text": ("#0F172A", "#E2E8F0"),
    "text-muted": ("#334155", "#94A3B8"),
    "border": ("#CBD5E1", "#26324D"),
    "border-strong": ("#64748B", "#475569"),
    "accent": ("#2563EB", "#60A5FA"),
    # Warna kelas: kuning tua = kering, biru = basah.
    "dry": ("#B45309", "#FBBF24"),
    "dry-soft": ("#FEF3C7", "#3A2A0A"),
    "wet": ("#1D4ED8", "#60A5FA"),
    "wet-soft": ("#DBEAFE", "#102449"),
}


# Pilihan tema yang ditampilkan ke pengguna → nama tema yang disimpan Streamlit di browser.
THEME_CHOICES = {"Sistem": "System", "Terang": "Light", "Gelap": "Dark"}
# Key penyimpanan browser tempat Streamlit mengingat tema yang dipilih.
THEME_STORAGE_KEY = "stActiveTheme-/-v2"


def theme_picker():
    """Tombol Sistem / Terang / Gelap.

    Streamlit hanya membaca tema saat halaman dimuat, jadi tombol ini menyimpan
    pilihan di browser (tempat yang sama dengan menu Settings bawaan Streamlit)
    lalu memuat ulang halaman. Pilihan juga disimpan di URL (?tema=Gelap) supaya
    tombol menampilkan opsi yang benar setelah halaman dimuat ulang.
    """
    current = st.query_params.get("tema", "Sistem")
    if current not in THEME_CHOICES:
        current = "Sistem"
    choice = st.segmented_control(
        "Tema tampilan", list(THEME_CHOICES), default=current, key="theme_choice",
        help="Sistem mengikuti pengaturan terang/gelap komputer Anda."
    )
    if choice and choice != current:
        st.query_params["tema"] = choice
        # Streamlit menyimpan tema sebagai string JSON ("Dark" dengan tanda kutip); dump dua kali
        # menghasilkan string JavaScript yang berisi string JSON tersebut.
        stored_value = json.dumps(json.dumps(THEME_CHOICES[choice]))
        # Skrip kecil tak terlihat: simpan tema di penyimpanan halaman, lalu muat ulang halaman.
        components.html(
            f"<script>window.parent.localStorage.setItem('{THEME_STORAGE_KEY}', {stored_value});"
            "window.parent.location.reload();</script>",
            height=0,
        )


def is_dark_mode():
    """True jika pengguna melihat aplikasi dengan tema gelap Streamlit."""
    return st.context.theme.type == "dark"


def color(name):
    """Mengembalikan satu token untuk tema aktif, misalnya color("wet") → "#1D4ED8"."""
    light, dark = TOKENS[name]
    return dark if is_dark_mode() else light


def apply_theme():
    """Menyisipkan variabel CSS untuk tema aktif, lalu stylesheet bersama."""
    # misalnya "--color-wet: #1D4ED8;" — lalu style.css memakai var(--color-wet).
    variables = "\n".join(f"  --color-{name}: {color(name)};" for name in TOKENS)
    stylesheet = STYLE_FILE.read_text(encoding="utf-8")
    st.markdown(f"<style>\n:root {{\n{variables}\n}}\n{stylesheet}\n</style>", unsafe_allow_html=True)
