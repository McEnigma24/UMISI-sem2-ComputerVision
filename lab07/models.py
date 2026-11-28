# -*- coding: utf-8 -*-
"""Modele: C3DLite, CNN+BiLSTM, CNN+Transformer."""

from __future__ import annotations

import math

import torch
import torch.nn as nn


class C3DLite(nn.Module):
    def __init__(self, num_classes: int = 17, dropout: float = 0.3):
        super().__init__()
        chs = [1, 32, 64, 128, 256]
        layers = []
        for i in range(len(chs) - 1):
            layers += [
                nn.Conv3d(chs[i], chs[i + 1], 3, padding=1),
                nn.BatchNorm3d(chs[i + 1]),
                nn.ReLU(inplace=True),
                nn.MaxPool3d((1, 2, 2)),
            ]
        self.features = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool3d(1)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(chs[-1], num_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.pool(self.features(x)).flatten(1))


class FrameCNN(nn.Module):
    def __init__(self, out_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(True),
            nn.AdaptiveAvgPool2d(1),
        )
        self.out_dim = out_dim
        self.proj = nn.Linear(128, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n, c, t, h, w = x.shape
        x = x.permute(0, 2, 1, 3, 4).reshape(n * t, c, h, w)
        f = self.net(x).flatten(1)
        f = self.proj(f).view(n, t, -1)
        return f


class CNNLSTM(nn.Module):
    def __init__(self, num_classes: int = 17, hidden: int = 128):
        super().__init__()
        self.encoder = FrameCNN(hidden)
        self.lstm = nn.LSTM(hidden, hidden, num_layers=2, batch_first=True, bidirectional=True, dropout=0.2)
        self.fc = nn.Linear(hidden * 2, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        seq = self.encoder(x)
        _, (h, _) = self.lstm(seq)
        h = torch.cat([h[-2], h[-1]], dim=-1)
        return self.fc(h)


class CNNTransformer(nn.Module):
    def __init__(self, num_classes: int = 17, d_model: int = 128, nhead: int = 4, layers: int = 2):
        super().__init__()
        self.encoder = FrameCNN(d_model)
        self.cls = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        enc = nn.TransformerEncoderLayer(
            d_model, nhead, dim_feedforward=d_model * 4, batch_first=True, dropout=0.1
        )
        self.transformer = nn.TransformerEncoder(enc, num_layers=layers)
        self.fc = nn.Linear(d_model, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        seq = self.encoder(x)
        cls = self.cls.expand(seq.size(0), -1, -1)
        tok = torch.cat([cls, seq], dim=1)
        out = self.transformer(tok)
        return self.fc(out[:, 0])


def build_model(name: str, num_classes: int = 17) -> nn.Module:
    name = name.lower()
    if name == "c3d":
        return C3DLite(num_classes)
    if name == "cnnlstm":
        return CNNLSTM(num_classes)
    if name == "cnntransformer":
        return CNNTransformer(num_classes)
    raise ValueError(name)


def count_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters() if p.requires_grad)