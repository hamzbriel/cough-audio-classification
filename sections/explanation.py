"""Section 4 — why the model gave this score: the two XAI views from the notebook."""

import streamlit as st

from ui import charts, components

# Below this average "Cough" score the clip probably holds little audible coughing.
LOW_COUGH_SCORE = 0.1
# Above this average "Silence" score much of the clip is quiet.
HIGH_SILENCE_SCORE = 0.3


def render_explanation(selection, prediction, threshold):
    """The two XAI views from the training notebook, below the main cards."""
    st.markdown("### Mengapa model memberi skor ini?")
    st.caption("Dua penjelasan dari notebook pelatihan: skor per potongan waktu dan suara yang dikenali YAMNet.")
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
        # Compare Cough with whatever YAMNet hears most. If Cough itself is on top,
        # show the runner-up instead so the two numbers are never the same class.
        top, title = prediction["top_classes"][0], "Kelas teratas"
        if top["name"] == "Cough" and len(prediction["top_classes"]) > 1:
            top, title = prediction["top_classes"][1], "Kelas teratas setelah Cough"
        right.metric(title, f"{top['score']:.1%}")
        # The class name goes on its own line: long names ("Inside, small room") would be cut off in the metric.
        right.markdown(f"**{top['name']}**")
        if prediction["cough_score"] < LOW_COUGH_SCORE:
            st.warning("YAMNet hampir tidak mendengar batuk pada bagian ini. Pastikan audio berisi suara batuk yang jelas.")
        elif prediction["silence_score"] > HIGH_SILENCE_SCORE:
            st.warning("Sebagian besar bagian ini hening. Pangkas bagian sunyi agar model fokus pada batuk.")
