"""
cnn.py
------
A small convolutional network that reads a log-mel spectrogram and outputs a
single number: the logit for "this clip is a deepfake". Apply sigmoid to get a
probability. Kept deliberately small so it trains fast on a single GPU.
"""
from __future__ import annotations

import torch
import torch.nn as nn


def _block(cin: int, cout: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(cin, cout, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


class SpectroCNN(nn.Module):
    def __init__(self, n_mels: int = 64, dropout: float = 0.3):
        super().__init__()
        self.features = nn.Sequential(
            _block(1, 32),
            _block(32, 64),
            _block(64, 128),
            _block(128, 128),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(128, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, n_mels, frames) -> add channel dim
        if x.dim() == 3:
            x = x.unsqueeze(1)
        x = self.features(x)
        x = self.pool(x)
        return self.head(x).squeeze(1)   # (batch,) logits
