#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Poprawiony ST-GCN (torch_geometric GCNConv) na danych toy."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch_geometric.nn import GCNConv

DATA = Path(__file__).resolve().parent / "data" / "toy_train.npz"


def toy_edge_index() -> torch.Tensor:
    edges = [(0, 1), (0, 4), (1, 2), (2, 3), (4, 5), (5, 6), (1, 4)]
    undir = []
    for i, j in edges:
        undir.extend([(i, j), (j, i)])
    return torch.tensor(undir, dtype=torch.long).t().contiguous()


class SeqModelPyG(nn.Module):
    def __init__(self, t: int = 50, v: int = 7, num_classes: int = 3):
        super().__init__()
        self.t, self.v = t, v
        self.conv1 = GCNConv(2, 64)
        self.conv2 = GCNConv(64, 128)
        self.temporal = nn.Conv1d(128 * v, 256, 3, padding=1)
        self.fc = nn.Linear(256 * t, num_classes)

    def forward(self, seq: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        n, _c, t, v = seq.shape
        out = []
        for b in range(n):
            frame_h = []
            for ti in range(t):
                xf = seq[b, :, ti, :].T
                h = F.relu(self.conv1(xf, edge_index))
                h = F.relu(self.conv2(h, edge_index))
                frame_h.append(h.reshape(1, -1, 1))
            h_seq = torch.cat(frame_h, dim=2)
            h_seq = F.relu(self.temporal(h_seq))
            out.append(self.fc(h_seq.view(1, -1)))
        return torch.cat(out, dim=0)


def main() -> None:
    pack = np.load(DATA)
    x, y = pack["x"], pack["y"]
    x = x[:, :, ::2, :]  # T 100 -> 50 (szybszy trening PyG)
    rs = np.random.RandomState(42)
    idx = rs.permutation(len(x))
    n_train = min(90, int(0.8 * len(x)))
    tr, te = idx[:n_train], idx[n_train : n_train + 30]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    edge_index = toy_edge_index().to(device)
    t_len = x.shape[2]
    model = SeqModelPyG(t=t_len).to(device)
    opt = optim.Adam(model.parameters(), lr=1e-3)
    crit = nn.CrossEntropyLoss()
    tr_x = torch.tensor(x[tr], dtype=torch.float32, device=device)
    te_x = torch.tensor(x[te], dtype=torch.float32, device=device)
    tr_y = torch.tensor(y[tr], dtype=torch.long, device=device)
    te_y = torch.tensor(y[te], dtype=torch.long, device=device)

    for epoch in range(25):
        model.train()
        opt.zero_grad()
        loss = crit(model(tr_x, edge_index), tr_y)
        loss.backward()
        opt.step()
        if epoch % 10 == 0:
            model.eval()
            with torch.no_grad():
                acc = (model(te_x, edge_index).argmax(1) == te_y).float().mean().item()
            print(f"epoch {epoch} loss={loss.item():.4f} test_acc={acc:.3f}")

    out_log = Path(__file__).resolve().parent / "results" / "pyg_toy_log.txt"
    out_log.parent.mkdir(exist_ok=True)
    model.eval()
    with torch.no_grad():
        acc = (model(te_x, edge_index).argmax(1) == te_y).float().mean().item()
    out_log.write_text(f"test_accuracy={acc:.4f}\n", encoding="utf-8")
    print(f"Zapisano {out_log}, acc={acc:.4f}")


if __name__ == "__main__":
    main()