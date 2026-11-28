#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import GroupKFold
from torch.utils.data import DataLoader, Dataset

from graph import get_adjacency
from stgcn import STGCN, SkeletonGRU

SCRIPT_DIR = Path(__file__).resolve().parent
DATA_DIR = SCRIPT_DIR / "data"


class SkeletonDataset(Dataset):
    def __init__(self, x: np.ndarray, y: np.ndarray, augment: bool = False, features: str = "xy"):
        self.x = x.astype(np.float32)
        self.y = y.astype(np.int64)
        self.augment = augment
        self.features = features

    def __len__(self) -> int:
        return len(self.y)

    def _add_velocity(self, seq: np.ndarray) -> np.ndarray:
        vel = np.zeros_like(seq)
        vel[:, :, 1:] = seq[:, :, 1:] - seq[:, :, :-1]
        return np.concatenate([seq, vel], axis=0)

    def _aug(self, seq: np.ndarray) -> np.ndarray:
        out = seq.copy()
        angle = np.deg2rad(np.random.uniform(-15, 15))
        c, t, v = out.shape
        xy = out.transpose(1, 2, 0)
        rot = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]], dtype=np.float32)
        xy = xy @ rot.T
        scale = np.random.uniform(0.9, 1.1)
        xy *= scale
        xy += np.random.randn(*xy.shape).astype(np.float32) * 0.01
        shift = np.random.randint(-3, 4)
        if shift != 0:
            xy = np.roll(xy, shift, axis=0)
        return xy.transpose(2, 0, 1)

    def __getitem__(self, i: int):
        seq = self.x[i]
        if self.augment:
            seq = self._aug(seq)
        if self.features == "xy+vel":
            seq = self._add_velocity(seq)
        return torch.tensor(seq, dtype=torch.float32), torch.tensor(self.y[i], dtype=torch.long)


def class_weights(y: np.ndarray) -> torch.Tensor:
    counts = np.bincount(y, minlength=int(y.max()) + 1).astype(np.float64)
    counts[counts == 0] = 1.0
    w = counts.sum() / (len(counts) * counts)
    return torch.tensor(w, dtype=torch.float32)


def train_one(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    epochs: int,
    lr: float,
    weights: torch.Tensor | None,
) -> tuple[list[float], list[float], dict]:
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    crit = nn.CrossEntropyLoss(weight=weights)
    tr_losses, va_losses = [], []
    best = {"acc": 0.0, "state": None}

    for _ep in range(epochs):
        model.train()
        run = 0.0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            loss = crit(model(xb), yb)
            loss.backward()
            opt.step()
            run += loss.item() * len(yb)
        sched.step()
        tr_losses.append(run / len(train_loader.dataset))

        model.eval()
        vl, preds, tgts = 0.0, [], []
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                logits = model(xb)
                vl += crit(logits, yb).item() * len(yb)
                preds.extend(logits.argmax(1).cpu().tolist())
                tgts.extend(yb.cpu().tolist())
        va_losses.append(vl / len(val_loader.dataset))
        acc = accuracy_score(tgts, preds)
        if acc >= best["acc"]:
            best["acc"] = acc
            best["state"] = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            best["preds"] = preds
            best["tgts"] = tgts

    if best["state"]:
        model.load_state_dict(best["state"])
    metrics = {
        "accuracy": float(accuracy_score(best["tgts"], best["preds"])),
        "macro_f1": float(f1_score(best["tgts"], best["preds"], average="macro", zero_division=0)),
        "report": classification_report(best["tgts"], best["preds"], zero_division=0),
        "confusion": confusion_matrix(best["tgts"], best["preds"]).tolist(),
    }
    return tr_losses, va_losses, metrics


def build_model(name: str, layout: str, num_classes: int, in_ch: int, device: torch.device) -> nn.Module:
    if name == "stgcn":
        a, num_v = get_adjacency(layout)
        m = STGCN(torch.tensor(a, device=device), num_classes, in_channels=in_ch)
    elif name == "gru":
        _, num_v = get_adjacency(layout)
        m = SkeletonGRU(num_v, in_ch, num_classes)
    else:
        raise ValueError(name)
    return m.to(device)


def run_toy(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tr = np.load(DATA_DIR / "toy_train.npz")
    te = np.load(DATA_DIR / "toy_test.npz")
    x = np.concatenate([tr["x"], te["x"]])
    y = np.concatenate([tr["y"], te["y"]])
    rs = np.random.RandomState(0)
    idx = rs.permutation(len(x))
    n_val = max(20, len(x) // 5)
    va, tr_idx = idx[:n_val], idx[n_val:]
    in_ch = 3 if args.features == "xy+vel" else 2
    layout = "toy7"

    train_ds = SkeletonDataset(x[tr_idx], y[tr_idx], augment=True, features=args.features)
    val_ds = SkeletonDataset(x[va], y[va], augment=False, features=args.features)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size)

    out = SCRIPT_DIR / "results" / f"toy_{args.model}"
    out.mkdir(parents=True, exist_ok=True)
    w = class_weights(y[tr_idx]).to(device)
    model = build_model(args.model, layout, 3, in_ch, device)
    tr_l, va_l, metrics = train_one(model, train_loader, val_loader, device, args.epochs, args.lr, w)
    torch.save(model.state_dict(), out / "best.pt")
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    plt.figure()
    plt.plot(tr_l, label="train")
    plt.plot(va_l, label="val")
    plt.legend()
    plt.xlabel("epoka")
    plt.ylabel("loss")
    plt.savefig(out / "learning_curve.png", dpi=150)
    plt.close()
    print(metrics["report"])


def run_yolo(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pack = np.load(DATA_DIR / "yolo_segments.npz")
    x, y, person = pack["x"], pack["y"], pack["person"]
    num_classes = int(pack["num_classes"])
    in_ch = 3 if args.features == "xy+vel" else 2
    layout = "coco17"
    out = SCRIPT_DIR / "results" / f"yolo_{args.model}"
    out.mkdir(parents=True, exist_ok=True)

    gkf = GroupKFold(n_splits=5)
    fold_scores = []
    for fold, (tr_idx, va_idx) in enumerate(gkf.split(x, y, groups=person)):
        train_ds = SkeletonDataset(x[tr_idx], y[tr_idx], augment=True, features=args.features)
        val_ds = SkeletonDataset(x[va_idx], y[va_idx], augment=False, features=args.features)
        train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
        val_loader = DataLoader(val_ds, batch_size=args.batch_size)
        w = class_weights(y[tr_idx]).to(device)
        model = build_model(args.model, layout, num_classes, in_ch, device)
        _, _, metrics = train_one(
            model, train_loader, val_loader, device, args.epochs, args.lr, w
        )
        fold_scores.append(metrics["accuracy"])
        print(f"fold {fold} acc={metrics['accuracy']:.3f} macro_f1={metrics['macro_f1']:.3f}")
        if fold == 0:
            torch.save(model.state_dict(), SCRIPT_DIR / "models" / f"yolo_{args.model}_fold0.pt")
            (out / "metrics_fold0.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
            cm = np.array(metrics["confusion"])
            plt.figure(figsize=(8, 8))
            plt.imshow(cm, cmap="Blues")
            plt.colorbar()
            plt.title("Macierz pomyłek (fold 0)")
            plt.savefig(out / "confusion_fold0.png", dpi=150)
            plt.close()

    summary = {"fold_acc": fold_scores, "mean_acc": float(np.mean(fold_scores)), "std_acc": float(np.std(fold_scores))}
    (out / "cv_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(summary)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["toy", "yolo"], required=True)
    parser.add_argument("--model", choices=["stgcn", "gru"], default="stgcn")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--features", choices=["xy", "xy+vel"], default="xy")
    args = parser.parse_args()
    (SCRIPT_DIR / "models").mkdir(exist_ok=True)
    if args.dataset == "toy":
        run_toy(args)
    else:
        run_yolo(args)


if __name__ == "__main__":
    main()