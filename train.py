#!/usr/bin/env python
"""
train.py
--------
Trains the deepfake-audio detector on the FoR dataset and reports every metric
the MARS spec grades on, then saves the trained model.

Usage:
    python train.py --data /path/to/for-norm
    python train.py --data /path/to/for-norm --limit 4000   # quick subsampled run

Outputs (in ./models): model.json, scaler.joblib, feature_names.json, meta.json
Outputs (in ./reports): report.json, confusion_matrix.png
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from audio_features import extract_features, preprocess          # noqa: E402
from data import load_manifest, train_test_frames                # noqa: E402
from metrics import evaluate, passes_spec                        # noqa: E402


def build_matrix(df: pd.DataFrame, n_mfcc: int, n_jobs: int):
    """Turn a table of files into a feature matrix X and label vector y."""
    def one(path):
        return extract_features(preprocess(path), n_mfcc=n_mfcc)

    results = joblib.Parallel(n_jobs=n_jobs, prefer="threads")(
        joblib.delayed(one)(p) for p in tqdm(df["filepath"].tolist(), desc="features")
    )
    X = np.vstack([r[0] for r in results]).astype(np.float32)
    names = results[0][1]
    y = df["label"].to_numpy().astype(int)
    return X, y, names


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="Path to the FoR for-norm folder.")
    ap.add_argument("--out", default="models")
    ap.add_argument("--reports", default="reports")
    ap.add_argument("--n-mfcc", type=int, default=20)
    ap.add_argument("--limit", type=int, default=0, help="Max clips per class (0 = all).")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--seed", type=int, default=1337)
    args = ap.parse_args()

    np.random.seed(args.seed)
    out_dir, rep_dir = Path(args.out), Path(args.reports)
    out_dir.mkdir(parents=True, exist_ok=True); rep_dir.mkdir(parents=True, exist_ok=True)

    # ---- load data --------------------------------------------------------
    manifest = load_manifest(args.data)
    train_df, test_df = train_test_frames(manifest)
    if args.limit:  # subsample evenly per class for fast experiments
        parts = [g.sample(min(len(g), args.limit), random_state=args.seed)
                 for _, g in train_df.groupby("label")]
        train_df = pd.concat(parts).reset_index(drop=True)
    print(f"train clips: {len(train_df)} | test clips: {len(test_df)}")

    # ---- features ---------------------------------------------------------
    X_tr, y_tr, names = build_matrix(train_df, args.n_mfcc, args.jobs)
    X_te, y_te, _ = build_matrix(test_df, args.n_mfcc, args.jobs)

    # carve a validation slice out of train to pick the decision threshold
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_tr, y_tr, test_size=0.15, stratify=y_tr, random_state=args.seed)

    scaler = StandardScaler().fit(X_tr)
    X_tr, X_val, X_te = scaler.transform(X_tr), scaler.transform(X_val), scaler.transform(X_te)

    # ---- train ------------------------------------------------------------
    from xgboost import XGBClassifier
    pos = max(1, int((y_tr == 1).sum())); neg = max(1, int((y_tr == 0).sum()))
    clf = XGBClassifier(
        n_estimators=600, max_depth=6, learning_rate=0.04,
        subsample=0.85, colsample_bytree=0.85, reg_lambda=1.5,
        tree_method="hist", eval_metric="logloss",
        early_stopping_rounds=40, scale_pos_weight=neg / pos,
        n_jobs=args.jobs, random_state=args.seed,
    )
    clf.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], verbose=False)

    # ---- pick threshold on validation, evaluate on test ------------------
    from metrics import equal_error_rate
    _, thr = equal_error_rate(y_val, clf.predict_proba(X_val)[:, 1])
    test_scores = clf.predict_proba(X_te)[:, 1]
    report = evaluate(y_te, test_scores, threshold=thr)
    checks = passes_spec(report)

    # ---- save model + report ---------------------------------------------
    clf.save_model(str(out_dir / "model.json"))
    joblib.dump(scaler, out_dir / "scaler.joblib")
    (out_dir / "feature_names.json").write_text(json.dumps(names, indent=2))
    (out_dir / "meta.json").write_text(json.dumps(
        {"n_mfcc": args.n_mfcc, "threshold": report["threshold"], "seed": args.seed}, indent=2))
    (rep_dir / "report.json").write_text(json.dumps(
        {"metrics": report, "verification": checks}, indent=2))
    _save_confusion_png(report, rep_dir / "confusion_matrix.png")

    # ---- print summary ----------------------------------------------------
    print("\n=== TEST RESULTS ===")
    print(f"Accuracy        : {report['accuracy']*100:.2f}%   (need >= 80%)")
    print(f"EER             : {report['eer']*100:.2f}%   (need <= 12%)")
    print(f"F1              : {report['f1']*100:.2f}%   (need >= 80%)")
    print(f"Genuine  acc    : {report['per_class_accuracy']['genuine']*100:.2f}%   (need >= 75%)")
    print(f"Deepfake acc    : {report['per_class_accuracy']['deepfake']*100:.2f}%   (need >= 75%)")
    print(f"Confusion matrix: {report['confusion_matrix']['matrix']}  (rows=true [genuine,deepfake])")
    print(f"\nVERIFICATION   : {'PASS ✅' if checks['ALL_PASSED'] else 'NOT YET ❌'}")
    return 0


def _save_confusion_png(report: dict, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cm = np.array(report["confusion_matrix"]["matrix"])
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1], ["Genuine", "Deepfake"])
    ax.set_yticks([0, 1], ["Genuine", "Deepfake"])
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, int(cm[i, j]), ha="center", va="center")
    ax.set_title("Confusion Matrix")
    fig.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)


if __name__ == "__main__":
    raise SystemExit(main())
