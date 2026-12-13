"""Bagian 4 — alasan model memberi skor ini: dua tampilan XAI dari notebook."""

import streamlit as st

from ui import charts, components

# Di bawah rata-rata skor "Cough" ini, klip kemungkinan hanya sedikit berisi batuk yang terdengar.
LOW_COUGH_SCORE = 0.1
# Di atas rata-rata skor "Silence" ini, sebagian besar klip hening.
HIGH_SILENCE_SCORE = 0.3


def render_explanation(selection, prediction, threshold):
    """Dua tampilan XAI dari notebook pelatihan, di bawah kartu utama."""
    st.markdown("### Mengapa model memberi skor ini?")
    st.caption("Dua penjelasan dari notebook pelatihan: skor per potongan waktu dan suara yang dikenali YAMNet.")
    # Timeline mendapat ruang lebih besar (3 bagian) daripada grafik kelas (2 bagian).
    timeline_col, classes_col = st.columns([3, 2], gap="large")

    with timeline_col, st.container(border=True, key="card_timeline"):
        components.section_header(
            "03 / Penjelasan temporal", "Skor per potongan waktu",
            f"YAMNet memotong audio menjadi jendela {prediction['frame_window_seconds']:.2f} detik setiap "
            f"{prediction['frame_hop_seconds']:.2f} detik. Garis biru menunjukkan potongan yang terdengar paling "
            "basah; garis putus-putus menunjukkan di mana YAMNet mendengar batuk."
        )
        charts.timeline(prediction, selection["start"], threshold)
        st.caption(
            "Model dilatih pada rata-rata embedding seluruh frame, jadi skor per frame hanya ilustrasi dan "
            "rata-ratanya tidak harus sama dengan skor akhir."
        )
        with st.expander("Lihat data sebagai tabel"):
            st.dataframe(charts.timeline_table(prediction, selection["start"]), hide_index=True, use_container_width=True)

    with classes_col, st.container(border=True, key="card_classes"):
        components.section_header(
            "04 / Penjelasan semantik", "Apa yang didengar YAMNet",
            "Lima kelas AudioSet dengan skor rata-rata tertinggi, untuk memeriksa apakah audio memang berisi batuk."
        )
        charts.top_classes(prediction)
        left, right = st.columns(2)
        left.metric("Skor “Cough”", f"{prediction['cough_score']:.1%}")
        # Bandingkan Cough dengan suara yang paling banyak didengar YAMNet. Jika Cough
        # sendiri yang teratas, tampilkan peringkat kedua supaya dua angkanya tidak sama kelasnya.
        top = prediction["top_classes"][0]
        if top["name"] == "Cough" and len(prediction["top_classes"]) > 1:
            top = prediction["top_classes"][1]
        right.metric(f"Skor “{top['name']}”", f"{top['score']:.1%}")
        # Paling banyak satu peringatan: "tidak ada batuk" lebih penting daripada "terlalu hening".
        if prediction["cough_score"] < LOW_COUGH_SCORE:
            st.warning("YAMNet hampir tidak mendengar batuk pada bagian ini. Pastikan audio berisi suara batuk yang jelas.")
        elif prediction["silence_score"] > HIGH_SILENCE_SCORE:
            st.warning("Sebagian besar bagian ini hening. Pangkas bagian sunyi agar model fokus pada batuk.")
