"""Shared state: the cached model and what the page remembers between reruns.

Streamlit reruns the whole script after every click. Anything that must
survive a rerun (the decoded audio, the last result) lives in
`st.session_state`; the helpers here are the only code that writes to it.
"""

import hashlib

import streamlit as st

from coughlab import CoughPredictor, decode_audio

# Threshold used in the notebook; the test metrics are only valid for this value.
DEFAULT_THRESHOLD = 0.5


# cache_resource: the function runs once per server; every later call returns the same object.
@st.cache_resource(show_spinner=False)
def load_predictor():
    """Load YAMNet and the Dense head once; Streamlit keeps it between reruns."""
    return CoughPredictor()


def reset_settings():
    """Button callback: put the sidebar settings back to their defaults."""
    st.session_state["threshold"] = DEFAULT_THRESHOLD
    st.session_state["crop_audio"] = False


def reset_recording():
    """Button callback: forget the recording and its result, keep the settings.

    Changing the microphone widget's key makes Streamlit create a fresh, empty recorder.
    """
    st.session_state["microphone_generation"] = st.session_state.get("microphone_generation", 0) + 1
    # list(...) makes a copy, because we delete keys while looping over them.
    for key in list(st.session_state):
        # Saved result, decoded audio, and every segment slider ("range_<file id>").
        if key in {"last_prediction", "decode_key", "decoded_audio"} or key.startswith("range_"):
            del st.session_state[key]


def decode_cached(raw_bytes, name):
    """Decode the upload once and reuse it on later reruns (decoding runs FFmpeg)."""
    # SHA-256 turns the file content into a short fingerprint: same file → same text.
    decode_key = (hashlib.sha256(raw_bytes).hexdigest(), name)
    # Only decode again when a different file arrives.
    if st.session_state.get("decode_key") != decode_key:
        st.session_state["decoded_audio"] = decode_audio(raw_bytes, name)
        st.session_state["decode_key"] = decode_key
    return st.session_state["decoded_audio"], decode_key[0]


def current_prediction(selection):
    """The stored result, but only if it belongs to the audio and segment shown now."""
    prediction = st.session_state.get("last_prediction")
    if prediction is None or selection["signature"] is None:
        return None
    # A different file or segment has a different signature → the old result is hidden.
    return prediction if prediction["signature"] == selection["signature"] else None
