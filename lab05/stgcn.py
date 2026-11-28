# -*- coding: utf-8 -*-
"""ST-GCN (PyTorch) i baseline BiGRU."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class GraphConv(nn.Module):
    def __init__(self, in_c: int, out_c: int, A: torch.Tensor):
        super().__init__()
        self.register_buffer("A", A)  # [K,V,V]
        self.K = A.shape[0]
        self.mlp = nn.Conv2d(in_c, out_c * self.K, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: N,C,T,V
        n, _, t, v = x.shape
        w = self.mlp(x).view(n, self.K, -1, t, v)  # N,K,C',T,V
        out = torch.einsum("nkctv,kvw->nctw", w, self.A)
        return out


class STGCNBlock(nn.Module):
    def __init__(
        self,
        in_c: int,
        out_c: int,
        A: torch.Tensor,
        stride: int = 1,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.gcn = GraphConv(in_c, out_c, A)
        self.tcn = nn.Sequential(
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_c, out_c, (9, 1), (stride, 1), (4, 0)),
            nn.BatchNorm2d(out_c),
            nn.Dropout(dropout),
        )
        self.res = (
            nn.Identity()
            if in_c == out_c and stride == 1
            else nn.Sequential(
                nn.Conv2d(in_c, out_c, 1),
                nn.BatchNorm2d(out_c),
            )
        )
        if stride > 1:
            self.res = nn.Sequential(self.res, nn.MaxPool2d((stride, 1), (stride, 1)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.tcn(self.gcn(x)) + self.res(x)


class STGCN(nn.Module):
    def __init__(
        self,
        A: torch.Tensor,
        num_classes: int,
        in_channels: int = 2,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.data_bn = nn.BatchNorm1d(in_channels * A.shape[1])
        channels = [64, 64, 128, 128, 256, 256]
        strides = [1, 1, 2, 1, 2, 1]
        layers = []
        c_in = in_channels
        for c_out, st in zip(channels, strides):
            layers.append(STGCNBlock(c_in, c_out, A, stride=st, dropout=dropout))
            c_in = c_out
        self.layers = nn.ModuleList(layers)
        self.fc = nn.Linear(c_in, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: N,C,T,V
        n, c, t, v = x.shape
        x = x.permute(0, 3, 1, 2).contiguous().view(n, v * c, t)
        x = self.data_bn(x)
        x = x.view(n, v, c, t).permute(0, 2, 3, 1).contiguous()
        for layer in self.layers:
            x = layer(x)
        x = x.mean(dim=(2, 3))
        return self.fc(x)


class SkeletonGRU(nn.Module):
    def __init__(self, num_joints: int, in_channels: int, num_classes: int, hidden: int = 128):
        super().__init__()
        self.input_sz = num_joints * in_channels
        self.gru = nn.GRU(self.input_sz, hidden, num_layers=2, batch_first=True, bidirectional=True, dropout=0.2)
        self.fc = nn.Linear(hidden * 2, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # N,C,T,V -> N,T,features
        n, c, t, v = x.shape
        seq = x.permute(0, 2, 1, 3).contiguous().view(n, t, c * v)
        _, h = self.gru(seq)
        h = torch.cat([h[-2], h[-1]], dim=-1)
        return self.fc(h)