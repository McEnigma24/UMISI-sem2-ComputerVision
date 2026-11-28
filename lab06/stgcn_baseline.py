# -*- coding: utf-8 -*-
"""ST-GCN baseline (tylko coco17) — kopia z lab05."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

COCO17_EDGES = [
    (0, 1), (0, 2), (1, 3), (2, 4),
    (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
    (5, 11), (6, 12), (11, 12),
    (11, 13), (13, 15), (12, 14), (14, 16),
]


def spatial_partition(num_v: int, edges: list[tuple[int, int]], root: int) -> np.ndarray:
    dist = np.full(num_v, 10**9, dtype=np.int32)
    adj = [[] for _ in range(num_v)]
    for i, j in edges:
        adj[i].append(j)
        adj[j].append(i)
    dist[root] = 0
    q = [root]
    for u in q:
        for v in adj[u]:
            if dist[v] > dist[u] + 1:
                dist[v] = dist[u] + 1
                q.append(v)
    a = np.zeros((3, num_v, num_v), dtype=np.float32)
    for i, j in edges:
        if dist[i] == dist[j]:
            a[0, i, j] = a[0, j, i] = 1.0
        elif dist[i] < dist[j]:
            a[1, i, j] = 1.0
            a[2, j, i] = 1.0
        else:
            a[1, j, i] = 1.0
            a[2, i, j] = 1.0
    for v in range(num_v):
        a[0, v, v] = 1.0
    for k in range(3):
        rs = a[k].sum(1, keepdims=True)
        rs[rs < 1e-6] = 1.0
        a[k] /= rs
    return a


def coco_adjacency() -> torch.Tensor:
    a = spatial_partition(17, COCO17_EDGES, 11)
    return torch.tensor(a, dtype=torch.float32)


class GraphConv(nn.Module):
    def __init__(self, in_c: int, out_c: int, a: torch.Tensor):
        super().__init__()
        self.register_buffer("A", a)
        self.mlp = nn.Conv2d(in_c, out_c * a.shape[0], 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n, _, t, v = x.shape
        w = self.mlp(x).view(n, self.A.shape[0], -1, t, v)
        return torch.einsum("nkctv,kvw->nctw", w, self.A)


class STGCNBlock(nn.Module):
    def __init__(self, in_c: int, out_c: int, a: torch.Tensor, stride: int = 1, dropout: float = 0.0):
        super().__init__()
        self.gcn = GraphConv(in_c, out_c, a)
        self.tcn = nn.Sequential(
            nn.BatchNorm2d(out_c), nn.ReLU(True),
            nn.Conv2d(out_c, out_c, (9, 1), (stride, 1), (4, 0)),
            nn.BatchNorm2d(out_c), nn.Dropout(dropout),
        )
        self.res = nn.Identity() if in_c == out_c and stride == 1 else nn.Sequential(
            nn.Conv2d(in_c, out_c, 1), nn.BatchNorm2d(out_c)
        )
        if stride > 1:
            self.res = nn.Sequential(self.res, nn.MaxPool2d((stride, 1), (stride, 1)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.tcn(self.gcn(x)) + self.res(x)


class STGCN(nn.Module):
    def __init__(self, a: torch.Tensor, num_classes: int, in_channels: int = 2, dropout: float = 0.2):
        super().__init__()
        self.data_bn = nn.BatchNorm1d(in_channels * a.shape[1])
        layers, c_in = [], in_channels
        for c_out, st in zip([64, 64, 128, 128, 256, 256], [1, 1, 2, 1, 2, 1]):
            layers.append(STGCNBlock(c_in, c_out, a, st, dropout))
            c_in = c_out
        self.layers = nn.ModuleList(layers)
        self.fc = nn.Linear(c_in, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n, c, t, v = x.shape
        x = x.permute(0, 3, 1, 2).contiguous().view(n, v * c, t)
        x = self.data_bn(x).view(n, v, c, t).permute(0, 2, 3, 1).contiguous()
        for layer in self.layers:
            x = layer(x)
        return self.fc(x.mean(dim=(2, 3)))