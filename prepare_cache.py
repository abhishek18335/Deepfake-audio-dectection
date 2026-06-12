#!/usr/bin/env python
"""
prepare_cache.py
----------------
Computes log-mel spectrograms for every clip ONCE and saves them to ./cache as
numpy arrays. After this, train_cnn.py re-runs in seconds instead of hours, so
you can iterate freely. Run this once per dataset.

Usage:
    python prepare_cache.py --data /path/to/for-norm
    python prepare_cache.py --data /path/to/for-norm --limit 8000   # quick subset
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from data import load_manifest, train_test_frames           # noqa: E402
from spectrogram import mel_from_file, N_MELS, MAX_FRAMES    # noqa: E402


def subsample_per_class(df: pd.DataFrame, per_class: int, seed: int) -> pd.DataFrame:
    """Keep at most `per_class` clips of each label. Version-proof (no
    groupby.apply, which drops the grouping column on pandas 3.x)."""
    parts = [g.sample(min(len(g), per_class), random_state=seed)
             for _, g in df.groupby("label")]
    return pd.concat(parts).reset_index(drop=True)


def build_split(df, n_mels, max_frames):
    X = np.zeros((len(df), n_mels, max_frames), dtype=np.float16)
    y = df["label"].to_numpy().astype(np.int64)
    for i, path in enumerate(tqdm(df["filepath"].tolist(), desc="mel")):
        X[i] = mel_from_file(path, n_mels=n_mels, max_frames=max_frames).astype(np.float16)
    return X, y


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--cache", default="cache")
    ap.add_argument("--limit", type=int, default=0, help="Max clips per class (0 = all).")
    ap.add_argument("--seed", type=int, default=1337)
    args = ap.parse_args()

    cache = Path(args.cache); cache.mkdir(exist_ok=True)
    manifest = load_manifest(args.data)
    train_df, test_df = train_test_frames(manifest)
    if args.limit:
        train_df = subsample_per_class(train_df, args.limit, args.seed)
        test_df = subsample_per_class(test_df, args.limit, args.seed)

    print(f"caching {len(train_df)} train + {len(test_df)} test spectrograms...")
    Xtr, ytr = build_split(train_df, N_MELS, MAX_FRAMES)
    Xte, yte = build_split(test_df, N_MELS, MAX_FRAMES)

    np.save(cache / "train_X.npy", Xtr); np.save(cache / "train_y.npy", ytr)
    np.save(cache / "test_X.npy", Xte);  np.save(cache / "test_y.npy", yte)
    meta = {"n_mels": N_MELS, "max_frames": MAX_FRAMES}
    (cache / "cache_meta.json").write_text(__import__("json").dumps(meta, indent=2))
    print(f"saved to {cache}/  (train_X {Xtr.shape}, test_X {Xte.shape})")
    print(f"train balance: genuine={int((ytr==0).sum())} deepfake={int((ytr==1).sum())}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
