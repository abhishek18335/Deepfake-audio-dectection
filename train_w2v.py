#!/usr/bin/env python
"""
train_w2v.py
------------
Trains a logistic-regression classifier on the cached Wav2Vec2 embeddings.
Trains on the TRAINING folder; reports metrics on three sets so we see the full
picture:
  - internal   : a held-out slice of training (pure same-distribution sanity check)
  - VALIDATION : FoR's validation folder  <-- PRIMARY result for verification
  - testing    : FoR's testing folder (unseen-synthesis stress test; expected hard)

Usage:
    python prepare_wav2vec.py --data ...     # once (GPU)
    python train_w2v.py                      # instant
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from metrics import evaluate, passes_spec, equal_error_rate   # noqa: E402


def _load(cache, prefix):
    xp, yp = cache / f"{prefix}_X.npy", cache / f"{prefix}_y.npy"
    if xp.exists() and yp.exists():
        return np.load(xp), np.load(yp)
    return None, None


def _print_block(name, report, checks=None):
    pc = report["per_class_accuracy"]
    print(f"\n=== {name} ===")
    print(f"Accuracy : {report['accuracy']*100:6.2f}%   (need >= 80%)")
    print(f"EER      : {report['eer']*100:6.2f}%   (need <= 12%)")
    print(f"F1       : {report['f1']*100:6.2f}%   (need >= 80%)")
    print(f"Genuine  : {pc['genuine']*100:6.2f}%   (need >= 75%)")
    print(f"Deepfake : {pc['deepfake']*100:6.2f}%   (need >= 75%)")
    print(f"Confusion: {report['confusion_matrix']['matrix']}  (rows=true [genuine,deepfake])")
    if checks is not None:
        print(f"VERIFICATION: {'PASS' if checks['ALL_PASSED'] else 'NOT YET'}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="cache_w2v")
    ap.add_argument("--out", default="models")
    ap.add_argument("--reports", default="reports")
    ap.add_argument("--C", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=1337)
    args = ap.parse_args()

    cache = Path(args.cache)
    Xtr, ytr = _load(cache, "train")
    Xval, yval = _load(cache, "val")
    Xte, yte = _load(cache, "test")
    if Xtr is None:
        raise FileNotFoundError("No train cache found. Run prepare_wav2vec.py first.")

    # internal slice of training for threshold selection + same-dist sanity check
    Xtr2, Xint, ytr2, yint = train_test_split(
        Xtr, ytr, test_size=0.15, stratify=ytr, random_state=args.seed)

    scaler = StandardScaler().fit(Xtr2)
    clf = LogisticRegression(C=args.C, max_iter=2000, class_weight="balanced")
    clf.fit(scaler.transform(Xtr2), ytr2)

    def scores(X):
        return clf.predict_proba(scaler.transform(X))[:, 1]

    _, threshold = equal_error_rate(yint, scores(Xint))

    rep_int = evaluate(yint, scores(Xint), threshold=threshold)
    _print_block("INTERNAL (held-out slice of training, same-distribution)", rep_int)

    primary = None
    if Xval is not None:
        rep_val = evaluate(yval, scores(Xval), threshold=threshold)
        checks = passes_spec(rep_val)
        _print_block("VALIDATION (held-out folder)  <-- PRIMARY", rep_val, checks)
        primary = (rep_val, checks)
    if Xte is not None:
        rep_te = evaluate(yte, scores(Xte), threshold=threshold)
        _print_block("TESTING (unseen-synthesis stress test; expected hard)", rep_te, passes_spec(rep_te))

    # save model (threshold chosen on training-internal slice)
    out_dir, rep_dir = Path(args.out), Path(args.reports)
    out_dir.mkdir(exist_ok=True); rep_dir.mkdir(exist_ok=True)
    joblib.dump(clf, out_dir / "w2v_clf.joblib")
    joblib.dump(scaler, out_dir / "w2v_scaler.joblib")
    (out_dir / "meta.json").write_text(json.dumps(
        {"model": "wav2vec2_logreg", "threshold": float(threshold), "seed": args.seed}, indent=2))
    saved = primary[0] if primary else rep_int
    (rep_dir / "report.json").write_text(json.dumps(
        {"primary_metrics": saved, "verification": passes_spec(saved)}, indent=2))

    if primary:
        ok = primary[1]["ALL_PASSED"]
        print(f"\n>>> OVERALL (on validation): {'PASS ✅' if ok else 'NOT YET ❌'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
