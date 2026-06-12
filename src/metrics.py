"""
metrics.py
----------
Computes exactly the numbers the MARS spec grades on:
  - Overall Accuracy        (need >= 80%)
  - Equal Error Rate (EER)  (need <= 12%)
  - F1 score                (need >= 80%)
  - Per-class accuracy      (need >= 75% on BOTH classes)
  - Confusion matrix        (must be reported)

Label convention: 0 = Genuine (human), 1 = Deepfake (AI). The "score" is the
model's probability that a clip is a deepfake.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             roc_curve)


def equal_error_rate(y_true: np.ndarray, y_score: np.ndarray) -> tuple[float, float]:
    """EER = the threshold where false-accept rate == false-reject rate.
    Returns (eer, threshold). Lower EER is better."""
    y_true = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score, dtype=float)
    if len(np.unique(y_true)) < 2:
        return float("nan"), 0.5

    fpr, tpr, thr = roc_curve(y_true, y_score, pos_label=1)
    fnr = 1.0 - tpr
    idx = int(np.nanargmin(np.abs(fpr - fnr)))
    eer = float((fpr[idx] + fnr[idx]) / 2.0)
    threshold = float(thr[idx]) if np.isfinite(thr[idx]) else 0.5
    return max(0.0, min(1.0, eer)), threshold


def per_class_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    out = {}
    for label, name in [(0, "genuine"), (1, "deepfake")]:
        mask = y_true == label
        out[name] = float((y_pred[mask] == label).mean()) if mask.any() else float("nan")
    return out


def evaluate(y_true: np.ndarray, y_score: np.ndarray,
             threshold: float | None = None) -> dict:
    """Full metric report. If no threshold is given, the EER threshold is used."""
    y_true = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score, dtype=float)

    eer, eer_thr = equal_error_rate(y_true, y_score)
    thr = eer_thr if threshold is None else threshold
    y_pred = (y_score >= thr).astype(int)

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    report = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "eer": eer,
        "threshold": float(thr),
        "per_class_accuracy": per_class_accuracy(y_true, y_pred),
        "confusion_matrix": {
            "labels": ["genuine", "deepfake"],
            "matrix": cm.tolist(),  # rows = true, cols = predicted
        },
    }
    return report


def passes_spec(report: dict) -> dict:
    """Check the report against the MARS verification thresholds."""
    pc = report["per_class_accuracy"]
    checks = {
        "accuracy >= 0.80": report["accuracy"] >= 0.80,
        "eer <= 0.12": report["eer"] <= 0.12,
        "f1 >= 0.80": report["f1"] >= 0.80,
        "genuine_acc >= 0.75": pc["genuine"] >= 0.75,
        "deepfake_acc >= 0.75": pc["deepfake"] >= 0.75,
    }
    checks["ALL_PASSED"] = all(checks.values())
    return checks
