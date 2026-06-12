"""
spectrogram.py
--------------
Turns an audio file into a fixed-size log-mel spectrogram — the "image" of the
sound that the CNN looks at. Real and AI voices leave different patterns here.

Loading uses soundfile (fast) because the FoR for-norm data is already 16 kHz,
so we avoid the slow librosa/audioread resampling path.
"""
from __future__ import annotations

import numpy as np

SR = 16000
N_MELS = 64
N_FFT = 1024
HOP = 256
FMAX = 8000
MAX_FRAMES = 192          # ~3.1 s; clips are padded/cropped to this width


def load_wav(path: str, sr: int = SR) -> np.ndarray:
    """Load mono audio quickly. Falls back to librosa for odd formats."""
    try:
        import soundfile as sf
        y, file_sr = sf.read(path, dtype="float32", always_2d=False)
        if y.ndim > 1:
            y = y.mean(axis=1)
        if file_sr != sr:
            import librosa
            y = librosa.resample(y, orig_sr=file_sr, target_sr=sr)
    except Exception:
        import librosa
        y, _ = librosa.load(path, sr=sr, mono=True)
    return np.asarray(y, dtype=np.float32)


def log_mel(y: np.ndarray, sr: int = SR, n_mels: int = N_MELS,
            max_frames: int = MAX_FRAMES) -> np.ndarray:
    """Return a (n_mels, max_frames) log-mel spectrogram, normalised to ~[-1,1]."""
    import librosa
    if y.size == 0:
        return np.zeros((n_mels, max_frames), dtype=np.float32)

    # light volume normalisation so loud/quiet clips look comparable
    rms = float(np.sqrt(np.mean(y ** 2)) + 1e-9)
    y = y * (0.05 / rms)

    S = librosa.feature.melspectrogram(y=y, sr=sr, n_fft=N_FFT, hop_length=HOP,
                                       n_mels=n_mels, fmax=FMAX)
    S = librosa.power_to_db(S, ref=np.max)          # to decibels
    S = (S + 40.0) / 40.0                            # roughly centre around 0

    # pad or crop the time axis to a fixed width
    if S.shape[1] >= max_frames:
        S = S[:, :max_frames]
    else:
        S = np.pad(S, ((0, 0), (0, max_frames - S.shape[1])), mode="constant",
                   constant_values=S.min())
    return S.astype(np.float32)


def mel_from_file(path: str, n_mels: int = N_MELS, max_frames: int = MAX_FRAMES) -> np.ndarray:
    return log_mel(load_wav(path), n_mels=n_mels, max_frames=max_frames)
