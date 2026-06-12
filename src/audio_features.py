"""
audio_features.py
-----------------
Turns a raw audio file into a fixed list of numbers (a "feature vector")
that a classifier can learn from.

Two steps:
  1) preprocess  -> clean the audio (mono, 16 kHz, trim silence, normalise volume,
                    fix the length so every clip is comparable)
  2) features    -> measure useful properties of the sound (MFCC, chroma, etc.)
                    and summarise each one with its mean and standard deviation.

The SAME functions are used by train.py, predict.py, and the Streamlit app,
so a clip is always processed identically everywhere (no train/serve mismatch).
"""
from __future__ import annotations

import numpy as np

SAMPLE_RATE = 16000      # the spec's FoR norm data is 16 kHz
MAX_SECONDS = 4.0        # every clip is padded/cut to this length
TRIM_TOP_DB = 30.0       # silence quieter than this (dB below peak) is trimmed


# --------------------------------------------------------------------------- #
# 1) PREPROCESSING
# --------------------------------------------------------------------------- #
def preprocess(path: str, sample_rate: int = SAMPLE_RATE,
               max_seconds: float = MAX_SECONDS) -> np.ndarray:
    """Load and clean one audio file. Returns a 1-D float32 waveform."""
    import librosa

    y, _ = librosa.load(path, sr=sample_rate, mono=True)   # load + resample + mono
    if y.size == 0:
        return np.zeros(int(max_seconds * sample_rate), dtype=np.float32)

    y, _ = librosa.effects.trim(y, top_db=TRIM_TOP_DB)     # cut leading/trailing silence

    # volume normalisation (RMS) so loud/quiet clips look the same to the model
    rms = float(np.sqrt(np.mean(y ** 2)) + 1e-9)
    y = y * (0.05 / rms)

    # fix length: cut if too long, zero-pad if too short
    target = int(round(max_seconds * sample_rate))
    if len(y) >= target:
        y = y[:target]
    else:
        y = np.pad(y, (0, target - len(y)))
    return y.astype(np.float32)


# --------------------------------------------------------------------------- #
# 2) FEATURE EXTRACTION
# --------------------------------------------------------------------------- #
def _summarise(matrix: np.ndarray, prefix: str) -> tuple[list[float], list[str]]:
    """Reduce a (features x frames) matrix to its per-row mean and std."""
    if matrix.ndim == 1:
        matrix = matrix[None, :]
    means = np.mean(matrix, axis=1)
    stds = np.std(matrix, axis=1)
    values = list(means) + list(stds)
    names = ([f"{prefix}_{i:02d}_mean" for i in range(means.shape[0])] +
             [f"{prefix}_{i:02d}_std" for i in range(stds.shape[0])])
    return values, names


def extract_features(y: np.ndarray, sample_rate: int = SAMPLE_RATE,
                     n_mfcc: int = 20) -> tuple[np.ndarray, list[str]]:
    """Measure several audio properties and return one flat feature vector
    plus the human-readable name of every number in it."""
    import librosa

    values: list[float] = []
    names: list[str] = []
    stft = np.abs(librosa.stft(y))

    # MFCC (+ its 1st and 2nd derivatives): the shape of the spectrum over time.
    # AI voices often smooth this in ways real voices don't.
    mfcc = librosa.feature.mfcc(y=y, sr=sample_rate, n_mfcc=n_mfcc)
    for mat, pre in [(mfcc, "mfcc"),
                     (librosa.feature.delta(mfcc), "mfcc_d1"),
                     (librosa.feature.delta(mfcc, order=2), "mfcc_d2")]:
        v, n = _summarise(mat, pre); values += v; names += n

    # Chroma: which pitch classes are present.
    v, n = _summarise(librosa.feature.chroma_stft(S=stft, sr=sample_rate), "chroma")
    values += v; names += n

    # Spectral contrast: peak-vs-valley energy per band (synthesis can flatten this).
    v, n = _summarise(librosa.feature.spectral_contrast(S=stft, sr=sample_rate), "contrast")
    values += v; names += n

    # Tonnetz: harmonic / tonal structure.
    v, n = _summarise(librosa.feature.tonnetz(y=librosa.effects.harmonic(y), sr=sample_rate), "tonnetz")
    values += v; names += n

    # Zero-crossing rate: how "noisy" the signal is.
    v, n = _summarise(librosa.feature.zero_crossing_rate(y), "zcr")
    values += v; names += n

    # RMS energy: loudness contour over time (TTS is often flatter).
    v, n = _summarise(librosa.feature.rms(y=y), "rms")
    values += v; names += n

    vector = np.nan_to_num(np.asarray(values, dtype=np.float32))
    return vector, names


def features_from_file(path: str, n_mfcc: int = 20) -> tuple[np.ndarray, list[str]]:
    """Convenience: preprocess + extract in one call."""
    y = preprocess(path)
    return extract_features(y, n_mfcc=n_mfcc)
