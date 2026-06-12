#!/usr/bin/env python
"""
predict.py
----------
Classifies a NEW audio file as Genuine or Deepfake, with a confidence score.
Auto-detects which model you trained last (CNN or Wav2Vec2) by reading
models/meta.json. Used by the command line and the Streamlit app.

Usage:
    python predict.py path/to/clip.wav
"""
from __future__ import annotations

import json
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

MODEL_DIR = Path(__file__).resolve().parent / "models"


@lru_cache(maxsize=1)
def _load(model_dir: str = str(MODEL_DIR)):
    model_dir = Path(model_dir)
    meta = json.loads((model_dir / "meta.json").read_text())
    kind = meta.get("model", "cnn")

    if "wav2vec" in kind:
        import joblib
        clf = joblib.load(model_dir / "w2v_clf.joblib")
        scaler = joblib.load(model_dir / "w2v_scaler.joblib")
        return {"kind": "w2v", "clf": clf, "scaler": scaler, "meta": meta}

    import torch
    from cnn import SpectroCNN
    model = SpectroCNN(n_mels=int(meta.get("n_mels", 64)))
    model.load_state_dict(torch.load(model_dir / "cnn.pt", map_location="cpu"))
    model.eval()
    return {"kind": "cnn", "model": model, "meta": meta}


def _prob_deepfake(path: str, bundle: dict) -> float:
    meta = bundle["meta"]
    if bundle["kind"] == "w2v":
        from wav2vec_features import embed_file
        emb = embed_file(path, device="cpu").reshape(1, -1)
        emb = bundle["scaler"].transform(emb)
        return float(bundle["clf"].predict_proba(emb)[0, 1])
    # cnn
    import torch
    from spectrogram import mel_from_file
    mel = mel_from_file(path, n_mels=int(meta.get("n_mels", 64)),
                        max_frames=int(meta.get("max_frames", 192)))
    x = torch.from_numpy(mel.astype(np.float32)).unsqueeze(0)
    with torch.no_grad():
        return float(torch.sigmoid(bundle["model"](x)).item())


def predict_file(path: str, model_dir: str = str(MODEL_DIR)) -> dict:
    """Return {'label', 'confidence', 'prob_deepfake'} for one audio file."""
    bundle = _load(model_dir)
    prob_deepfake = _prob_deepfake(path, bundle)
    threshold = float(bundle["meta"].get("threshold", 0.5))
    is_fake = prob_deepfake >= threshold
    label = "Deepfake (AI-Generated)" if is_fake else "Genuine (Human)"
    confidence = prob_deepfake if is_fake else (1.0 - prob_deepfake)
    return {"label": label, "confidence": round(confidence, 4),
            "prob_deepfake": round(prob_deepfake, 4)}


def main() -> int:
    if len(sys.argv) < 2:
        print("Usage: python predict.py <audio_file>")
        return 1
    r = predict_file(sys.argv[1])
    print(f"Prediction : {r['label']}")
    print(f"Confidence : {r['confidence']*100:.1f}%")
    print(f"P(deepfake): {r['prob_deepfake']:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
