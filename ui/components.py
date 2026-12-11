"""Small HTML building blocks shown with st.markdown.

Each function draws one piece of the page. Styling lives in style.css and the
colours in ui/theme.py, so this file only describes structure and text.
"""

import html

import streamlit as st

# Indonesian names for the two classes the model predicts.
LABEL_TITLES = {"dry": "Batuk kering", "wet": "Batuk basah"}


def _show(markup):
    """Render trusted HTML written in this file (never raw user input)."""
    st.markdown(markup, unsafe_allow_html=True)


def brand():
    """Logo and product name at the top of the sidebar."""
    _show('<div class="brand"><span class="brand-mark" aria-hidden="true">∿</span>CoughLab</div>')


def divider():
    """Thin horizontal line between sidebar groups."""
    _show('<div class="side-rule"></div>')


def hero():
    """Page introduction: what the app does, in one heading and one sentence."""
    _show('<span class="pill">SUARA BATUK · DRY / WET</span>')
    _show("""
<div class="hero">
  <div class="eyebrow">Dari suara menjadi pola</div>
  <h1>Dengarkan batuk.<br>Kenali polanya.</h1>
  <p>Unggah atau rekam suara batuk, dengarkan ulang, lalu lihat prediksi batuk kering atau basah
  beserta penjelasan mengapa model memilihnya.</p>
  <svg class="hero-wave" viewBox="0 0 260 140" aria-hidden="true">
    <g stroke="currentColor" stroke-width="5" stroke-linecap="round">
      <path d="M25 64v12m14-25v38m14-47v56m14-39v22m14-43v64m14-90v116m14-83v50m14-69v88m14-104v120m14-81v42m14-65v88m14-56v24m14-45v66m14-44v22m14-16v10"/>
    </g>
  </svg>
</div>
""")


def section_header(step, title, subtitle):
    """Step number, title and one-line explanation at the top of a card."""
    _show(
        f'<div class="step">{step}</div>'
        f'<div class="section-title">{title}</div>'
        f'<div class="section-subtitle">{subtitle}</div>'
    )


def note(text):
    """Soft grey hint box."""
    _show(f'<div class="mini-note">{text}</div>')


def empty_result():
    """Placeholder shown before the first analysis."""
    _show(
        '<div class="empty"><div class="circle" aria-hidden="true">∿</div><h3>Siap mendengarkan</h3>'
        '<p>Siapkan audio di sebelah kiri, dengarkan ulang, lalu pilih <b>Analisis suara batuk</b>.</p></div>'
    )


def result_label(label):
    """Large coloured badge with the predicted class."""
    _show(f'<span class="pill">PREDIKSI MODEL</span><br><div class="result-label {label}">{LABEL_TITLES[label]}</div>')
    _show('<div class="result-sub">Klasifikasi pola suara dari rekaman yang Anda pilih.</div>')


def score_bar(score, threshold, label):
    """0–1 bar: the fill is the wet score, the vertical line is the threshold."""
    _show(
        '<div class="score-track" role="img" '
        f'aria-label="Skor basah {score:.2f} dari 1, threshold {threshold:.2f}">'
        f'<div class="score-fill {label}" style="width:{score * 100:.3f}%"></div>'
        f'<div class="score-threshold" style="left:{threshold * 100:.3f}%"></div></div>'
        '<div class="score-labels"><span>0 · arah dry</span><span>arah wet · 1</span></div>'
    )


def file_caption(name, duration):
    """File name and duration under the audio input. The name comes from the user, so escape it."""
    st.caption(f"{html.escape(name)} · {duration:.2f} detik · mono 16 kHz")


def footnote():
    """Medical disclaimer at the bottom of the page."""
    _show(
        '<div class="footnote"><b>Prototipe penelitian.</b> Prediksi ini bukan diagnosis medis. Pada test notebook, '
        'model mengenali 39 dari 79 rekaman wet. Gunakan hasil untuk eksplorasi model, bukan untuk menentukan '
        'kondisi kesehatan.</div>'
    )
