"""
data.py
-------
Reads the Fake-or-Real (FoR) "for-norm" dataset into simple tables.

Expected folder layout after you unzip the Kaggle download:

    <for-norm root>/
        training/    real/*.wav    fake/*.wav
        testing/     real/*.wav    fake/*.wav
        validation/  real/*.wav    fake/*.wav   (optional)

We TRAIN on the `training` (+ `validation`) folders and EVALUATE on `testing`,
i.e. we use the dataset's own split. That split is designed so the test clips
come from a synthesis method not seen in training, which is the honest way to
measure "does it generalise to unseen audio" (the spec's requirement).

Labels: real -> 0 (Genuine), fake -> 1 (Deepfake).
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

AUDIO_EXTS = {".wav", ".flac", ".mp3"}
LABELS = {"real": 0, "genuine": 0, "bonafide": 0,
          "fake": 1, "spoof": 1, "synthetic": 1}


def _scan_split(split_dir: Path) -> list[dict]:
    rows = []
    for class_dir in split_dir.iterdir():
        if not class_dir.is_dir():
            continue
        label = LABELS.get(class_dir.name.lower())
        if label is None:
            continue
        for f in class_dir.rglob("*"):
            if f.is_file() and f.suffix.lower() in AUDIO_EXTS:
                rows.append({"filepath": str(f.resolve()), "label": label,
                             "split": split_dir.name.lower()})
    return rows


def load_manifest(root: str) -> pd.DataFrame:
    """Return a table of all clips with columns: filepath, label, split."""
    root = Path(root)
    if not root.exists():
        raise FileNotFoundError(
            f"Dataset root '{root}' not found. Download the FoR dataset from "
            f"kaggle.com/datasets/mohammedabdeldayem/the-fake-or-real-dataset, "
            f"unzip it, and point --data at the for-norm folder."
        )
    rows: list[dict] = []
    for split_dir in root.iterdir():
        if split_dir.is_dir() and split_dir.name.lower() in {"training", "testing", "validation"}:
            rows += _scan_split(split_dir)
    if not rows:
        # maybe the user pointed directly at a folder that has real/ and fake/
        rows = _scan_split(root)
        for r in rows:
            r["split"] = "training"
    if not rows:
        raise RuntimeError(f"No real/fake audio folders found under '{root}'.")
    return pd.DataFrame(rows).sort_values("filepath").reset_index(drop=True)


def train_test_frames(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split the manifest into (train, test) using the dataset's own folders."""
    train = df[df["split"].isin(["training", "validation"])].reset_index(drop=True)
    test = df[df["split"] == "testing"].reset_index(drop=True)
    if test.empty:  # no predefined test folder -> hold out 20% of training
        from sklearn.model_selection import train_test_split
        train, test = train_test_split(df, test_size=0.2, stratify=df["label"],
                                       random_state=1337)
        train, test = train.reset_index(drop=True), test.reset_index(drop=True)
    return train, test
