#!/usr/bin/env python
"""
prepare_wav2vec.py
------------------
Computes Wav2Vec2 embeddings for every clip ONCE (on the GPU) and caches them,
keeping FoR's three folders separate: training / validation / testing.

Usage:
    python prepare_wav2vec.py --data "C:\\...\\for-2sec\\for-2seconds"
    python prepare_wav2vec.py --data ... --limit 8000   # quick subset
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from data import load_manifest                                   # noqa: E402
from wav2vec_features import get_model, load_fixed, embed_batch   # noqa: E402


def subsample_per_class(df, per_class, seed):
    parts = [g.sample(min(len(g), per_class), random_state=seed)
             for _, g in df.groupby("label")]
    return pd.concat(parts).reset_index(drop=True)


def build_split(df, model, device, batch=32):
    paths = df["filepath"].tolist()
    y = df["label"].to_numpy().astype(np.int64)
    embs = []
    for i in tqdm(range(0, len(paths), batch), desc="w2v"):
        wavs = np.stack([load_fixed(p) for p in paths[i:i + batch]])
        embs.append(embed_batch(model, wavs, device))
    return np.concatenate(embs).astype(np.float32), y


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--cache", default="cache_w2v")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--seed", type=int, default=1337)
    args = ap.parse_args()

    import torch
    torch.backends.cudnn.enabled = False   # robust conv for any batch size
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", device)
    model = get_model(device)

    cache = Path(args.cache); cache.mkdir(exist_ok=True)
    manifest = load_manifest(args.data)

    # FoR's three folders -> cache file prefixes
    folder_to_prefix = {"training": "train", "validation": "val", "testing": "test"}
    for folder, prefix in folder_to_prefix.items():
        sub = manifest[manifest["split"] == folder].reset_index(drop=True)
        if sub.empty:
            print(f"(no '{folder}' folder found - skipping)")
            continue
        if args.limit:
            sub = subsample_per_class(sub, args.limit, args.seed)
        print(f"embedding {len(sub)} {folder} clips...")
        X, y = build_split(sub, model, device, args.batch)
        np.save(cache / f"{prefix}_X.npy", X); np.save(cache / f"{prefix}_y.npy", y)
        print(f"  saved {prefix}_X {X.shape} | genuine={int((y==0).sum())} deepfake={int((y==1).sum())}")

    (cache / "cache_meta.json").write_text(json.dumps({"dim": 768}, indent=2))
    print(f"done -> {cache}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
