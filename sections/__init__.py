"""Page sections of CoughLab, one module per part of the screen.

    state.py        — session memory, cached model, button callbacks
    sidebar.py      — 1. settings and model information
    audio_input.py  — 2. upload or record audio, preview, run the model
    result.py       — 3. prediction, score bar, JSON export
    explanation.py  — 4. why the model gave this score (XAI)

`app.py` calls them in this order; read the files in the same order.
"""
