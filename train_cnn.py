#!/usr/bin/env python
"""
train_cnn.py
------------
Trains the mel-spectrogram CNN on the cached spectrograms (run prepare_cache.py
first). Uses the GPU automatically if available. Reports every spec metric and
saves the model.

Usage:
    python prepare_cache.py --data /path/to/for-norm     # once
    python train_cnn.py                                  # fast, re-runnable
    python train_cnn.py --epochs 40 --batch 128
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from cnn import SpectroCNN                               # noqa: E402
from metrics import evaluate, passes_spec, equal_error_rate   # noqa: E402


class MelDataset(Dataset):
    """Serves spectrograms from an in-memory float16 array (casts to float32)."""
    def __init__(self, X: np.ndarray, y: np.ndarray, augment: bool = False):
        self.X, self.y, self.augment = X, y, augment

    def __len__(self):
        return len(self.X)

    def __getitem__(self, i):
        x = torch.from_numpy(self.X[i].astype(np.float32))
        if self.augment:
            x = spec_augment(x)
        return x, torch.tensor(float(self.y[i]))


def spec_augment(x: torch.Tensor, n_mels_mask: int = 8, n_time_mask: int = 16) -> torch.Tensor:
    """Mask a random frequency band and time span (helps generalisation)."""
    x = x.clone()
    f = np.random.randint(0, n_mels_mask + 1)
    f0 = np.random.randint(0, max(1, x.shape[0] - f))
    x[f0:f0 + f, :] = 0.0
    t = np.random.randint(0, n_time_mask + 1)
    t0 = np.random.randint(0, max(1, x.shape[1] - t))
    x[:, t0:t0 + t] = 0.0
    return x


@torch.no_grad()
def predict_scores(model, X, device, batch=256):
    model.eval()
    out = []
    for i in range(0, len(X), batch):
        xb = torch.from_numpy(X[i:i + batch].astype(np.float32)).to(device)
        out.append(torch.sigmoid(model(xb)).cpu().numpy())
    return np.concatenate(out)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="cache")
    ap.add_argument("--out", default="models")
    ap.add_argument("--reports", default="reports")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--patience", type=int, default=6)
    ap.add_argument("--seed", type=int, default=1337)
    args = ap.parse_args()

    torch.manual_seed(args.seed); np.random.seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", device)

    cache = Path(args.cache)
    Xtr_all = np.load(cache / "train_X.npy"); ytr_all = np.load(cache / "train_y.npy")
    Xte = np.load(cache / "test_X.npy");      yte = np.load(cache / "test_y.npy")
    cmeta = json.loads((cache / "cache_meta.json").read_text())

    # carve a stratified validation slice out of train (for threshold + early stop)
    from sklearn.model_selection import train_test_split
    idx = np.arange(len(Xtr_all))
    tr_idx, val_idx = train_test_split(idx, test_size=0.15, stratify=ytr_all,
                                       random_state=args.seed)
    Xtr, ytr = Xtr_all[tr_idx], ytr_all[tr_idx]
    Xval, yval = Xtr_all[val_idx], ytr_all[val_idx]
    print(f"train {len(Xtr)} | val {len(Xval)} | test {len(Xte)}")

    train_loader = DataLoader(MelDataset(Xtr, ytr, augment=True),
                              batch_size=args.batch, shuffle=True, num_workers=0)

    model = SpectroCNN(n_mels=cmeta["n_mels"]).to(device)
    pos = max(1, int((ytr == 1).sum())); neg = max(1, int((ytr == 0).sum()))
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([neg / pos], device=device))
    optim = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=args.epochs)

    best_eer, best_state, bad = 1.0, None, 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        running = 0.0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optim.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward(); optim.step()
            running += loss.item() * len(xb)
        sched.step()

        val_scores = predict_scores(model, Xval, device)
        val_eer, _ = equal_error_rate(yval, val_scores)
        print(f"epoch {epoch:02d} | loss {running/len(Xtr):.4f} | val EER {val_eer*100:.2f}%")

        if val_eer < best_eer:
            best_eer, bad = val_eer, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= args.patience:
                print(f"early stopping at epoch {epoch}")
                break

    model.load_state_dict(best_state)

    # threshold from val, evaluate on test
    _, threshold = equal_error_rate(yval, predict_scores(model, Xval, device))
    test_scores = predict_scores(model, Xte, device)
    report = evaluate(yte, test_scores, threshold=threshold)
    checks = passes_spec(report)

    out_dir, rep_dir = Path(args.out), Path(args.reports)
    out_dir.mkdir(exist_ok=True); rep_dir.mkdir(exist_ok=True)
    torch.save(model.state_dict(), out_dir / "cnn.pt")
    (out_dir / "meta.json").write_text(json.dumps(
        {"model": "cnn", "n_mels": cmeta["n_mels"], "max_frames": cmeta["max_frames"],
         "threshold": report["threshold"], "seed": args.seed}, indent=2))
    (rep_dir / "report.json").write_text(json.dumps(
        {"metrics": report, "verification": checks}, indent=2))
    _save_confusion_png(report, rep_dir / "confusion_matrix.png")

    print("\n=== TEST RESULTS (CNN) ===")
    print(f"Accuracy        : {report['accuracy']*100:.2f}%   (need >= 80%)")
    print(f"EER             : {report['eer']*100:.2f}%   (need <= 12%)")
    print(f"F1              : {report['f1']*100:.2f}%   (need >= 80%)")
    print(f"Genuine  acc    : {report['per_class_accuracy']['genuine']*100:.2f}%   (need >= 75%)")
    print(f"Deepfake acc    : {report['per_class_accuracy']['deepfake']*100:.2f}%   (need >= 75%)")
    print(f"Confusion matrix: {report['confusion_matrix']['matrix']}  (rows=true [genuine,deepfake])")
    print(f"\nVERIFICATION   : {'PASS ✅' if checks['ALL_PASSED'] else 'NOT YET ❌'}")
    return 0


def _save_confusion_png(report, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cm = np.array(report["confusion_matrix"]["matrix"])
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1], ["Genuine", "Deepfake"]); ax.set_yticks([0, 1], ["Genuine", "Deepfake"])
    ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title("Confusion Matrix")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, int(cm[i, j]), ha="center", va="center")
    fig.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)


if __name__ == "__main__":
    raise SystemExit(main())
