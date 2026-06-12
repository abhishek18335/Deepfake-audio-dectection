#!/usr/bin/env python
"""
app.py - Deepfake Audio Detection (Streamlit)
Layout: colored top zone (black -> green if genuine / red if deepfake) with
title, uploader and verdict; light waveform + spectrogram panels below.

Run:  python -m streamlit run app.py
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

st.set_page_config(page_title="Deepfake Audio Detection", page_icon="🎙️", layout="centered")

GREEN = "#009A17"
RED = "#B40000"
BLACK = "#000000"
PANEL = "#D9D9D9"   # light grey panels (waveform / spectrogram)

# ---- model guard ----
if not (ROOT / "models" / "meta.json").exists():
    st.error("No trained model found. Train one first (e.g. `python train_w2v.py`), then reload.")
    st.stop()
from predict import predict_file  # noqa: E402


def panels(y, sr):
    """Waveform + mel-spectrogram as light-grey panels."""
    import librosa
    import librosa.display
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figs = []
    # waveform
    f1, a1 = plt.subplots(figsize=(9, 2.4))
    f1.patch.set_facecolor(PANEL); a1.set_facecolor(PANEL)
    t = np.arange(len(y)) / sr
    a1.plot(t, y, color="#111111", linewidth=0.6)
    a1.set_xlim(0, t[-1] if len(t) else 1); a1.set_yticks([]); a1.set_xticks([])
    for s in a1.spines.values(): s.set_visible(False)
    a1.text(0.01, 0.92, "Waveform", transform=a1.transAxes, fontsize=12, color="#333",
            ha="left", va="top", family="Helvetica")
    f1.tight_layout(); figs.append(f1)

    # mel spectrogram
    f2, a2 = plt.subplots(figsize=(9, 3.0))
    f2.patch.set_facecolor(PANEL); a2.set_facecolor(PANEL)
    S = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128, fmax=8000)
    Sdb = librosa.power_to_db(S, ref=np.max)
    librosa.display.specshow(Sdb, sr=sr, x_axis="time", y_axis="mel", fmax=8000, ax=a2, cmap="magma")
    a2.set_title(""); a2.tick_params(colors="#333", labelsize=7)
    a2.xaxis.label.set_color("#333"); a2.yaxis.label.set_color("#333")
    a2.text(0.01, 0.95, "Spectrogram", transform=a2.transAxes, fontsize=12, color="#fff",
            ha="left", va="top", family="Helvetica")
    f2.tight_layout(); figs.append(f2)
    return figs


# ---- static styling (Helvetica; layout) ----
st.markdown("""
<style>
html, body, [class*="css"], .stApp, .stMarkdown, h1, p, div, span, label, button {
    font-family: 'Helvetica Neue', Helvetica, Arial, sans-serif !important;
    font-weight: 400 !important;
}
.block-container { max-width: 1000px; padding: 2.2rem 2rem 0 2rem; }
.title { color:#fff; font-size: 3rem; line-height:1.05; margin:0 0 .4rem 0; letter-spacing:-0.5px; }
.subtitle { color:#fff; opacity:.85; font-size:.95rem; max-width:34ch; margin:0 0 1.6rem 0; }
.uplabel { color:#fff; font-size:.85rem; margin-bottom:.25rem; }
.verdict { background:#ECECEC; color:#111; border-radius:6px; padding:1.6rem 1.8rem;
           min-height:150px; display:flex; flex-direction:column; justify-content:center;
           margin:.4rem 0 1.6rem 0; }
.verdict .big { font-size:2.4rem; line-height:1; }
.verdict .sub { font-size:1rem; color:#444; margin-top:.4rem; }
.verdict .ph  { font-size:2rem; color:#9a9a9a; }
.verdict .details { margin-top:1.1rem; }
.verdict .row { display:flex; justify-content:space-between; align-items:baseline;
                padding:.5rem 0; border-bottom:1px dotted #c4c4c4; font-size:.95rem; }
.verdict .row .k { color:#555; }
.verdict .row .v { color:#111 !important;
                   font-family:'JetBrains Mono','SF Mono',Consolas,monospace !important; }
.stApp label { color:#fff !important; }
footer, #MainMenu { visibility:hidden; }
/* keep the file-uploader compact */
[data-testid="stFileUploaderDropzone"] { padding:.6rem 1rem; }
</style>
""", unsafe_allow_html=True)

# ---- header ----
st.markdown('<div class="title">Deepfake Audio Detection</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">Upload a speech clip. The model inspects its acoustic '
            'fingerprint and returns a verdict with a confidence score.</div>', unsafe_allow_html=True)

# ---- uploader ----
st.markdown('<div class="uplabel">Upload audio (.wav, .flac, .mp3)</div>', unsafe_allow_html=True)
uploaded = st.file_uploader("upload", type=["wav", "flac", "mp3"], label_visibility="collapsed")

result, is_fake, bg, y, sr = None, False, BLACK, None, None
if uploaded is not None:
    suffix = Path(uploaded.name).suffix or ".wav"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(uploaded.getbuffer()); tmp_path = tmp.name
    with st.spinner("Analysing acoustic fingerprint..."):
        result = predict_file(tmp_path)
        import librosa
        y, sr = librosa.load(tmp_path, sr=16000, mono=True)
    is_fake = result["label"].startswith("Deepfake")
    bg = RED if is_fake else GREEN

# ---- dynamic background (the "screen" colour) ----
st.markdown(f"<style>.stApp {{ background:{bg}; transition: background .25s ease; }}</style>",
            unsafe_allow_html=True)

# ---- after analysis: audio player, verdict, waveform, spectrogram ----
# (until a clip is analysed, only the coloured background + title + uploader show)
if uploaded is not None:
    st.audio(uploaded)
    verdict = "DEEPFAKE" if is_fake else "GENUINE"
    dur = (len(y) / sr) if sr else 0.0
    decision = "deepfake" if is_fake else "genuine"
    st.markdown(f"""
    <div class="verdict">
      <div class="big">{verdict}</div>
      <div class="sub">{result['confidence']*100:.1f}% confidence</div>
      <div class="details">
        <div class="row"><span class="k">P(deepfake)</span><span class="v">{result['prob_deepfake']:.4f}</span></div>
        <div class="row"><span class="k">Decision</span><span class="v">{decision}</span></div>
        <div class="row"><span class="k">Duration</span><span class="v">{dur:.2f}s</span></div>
        <div class="row" style="border:none;"><span class="k">Sample rate</span><span class="v">{sr} Hz</span></div>
      </div>
    </div>""", unsafe_allow_html=True)
    for fig in panels(y, sr):
        st.pyplot(fig, use_container_width=True)