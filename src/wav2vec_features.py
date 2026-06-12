"""
wav2vec_features.py
-------------------
Turns audio into a 768-dim Wav2Vec2 embedding — a rich "fingerprint" from a
model pretrained on thousands of hours of speech. A simple classifier on top of
these generalises much better to unseen voices than a CNN trained from scratch.

Uses Hugging Face 'transformers' (no torchaudio dependency).
"""
from __future__ import annotations

import sys
from functools import lru_cache
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from spectrogram import load_wav      # fast soundfile loader, 16 kHz mono

SR = 16000
TARGET_LEN = SR * 2                    # for-2sec clips are 2 s
MODEL_NAME = "facebook/wav2vec2-base"


@lru_cache(maxsize=1)
def get_model(device: str = "cpu"):
    """Load the pretrained Wav2Vec2 model + feature extractor once."""
    from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2Model
    model = Wav2Vec2Model.from_pretrained(MODEL_NAME).to(device).eval()
    fe = Wav2Vec2FeatureExtractor.from_pretrained(MODEL_NAME)
    return (model, fe)


def load_fixed(path: str, target_len: int = TARGET_LEN) -> np.ndarray:
    """Load a clip and pad/crop it to a fixed number of samples."""
    y = load_wav(path, sr=SR)
    if len(y) >= target_len:
        return y[:target_len]
    return np.pad(y, (0, target_len - len(y))).astype(np.float32)


def embed_batch(model_fe, waveforms: np.ndarray, device: str) -> np.ndarray:
    """waveforms: (batch, samples) -> (batch, 768) mean-pooled embeddings."""
    import torch
    model, fe = model_fe
    inputs = fe([w for w in waveforms], sampling_rate=SR,
                return_tensors="pt", padding=True)
    input_values = inputs["input_values"].to(device)
    with torch.inference_mode():
        out = model(input_values)
        emb = out.last_hidden_state.mean(dim=1)   # mean over time -> (batch, 768)
    return emb.detach().cpu().numpy().astype(np.float32)


def embed_file(path: str, device: str = "cpu") -> np.ndarray:
    """One file -> (768,) embedding. Used at inference time."""
    model_fe = get_model(device)
    y = load_fixed(path)[None, :]              # (1, samples)
    return embed_batch(model_fe, y, device)[0]
