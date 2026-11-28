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

from stgcn_baseline import STGCN, coco_adjacency
from stsanet import STSAConfig, STSANet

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
        xy = out.transpose(1, 2, 0)
        rot = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]], dtype=np.float32)
        xy = xy @ rot.T
        xy *= np.random.uniform(0.9, 1.1)
        xy += np.random.randn(*xy.shape).astype(np.float32) * 0.01
        shift = np.random.randint(-3, 4)
        if shift:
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
    return torch.tensor(counts.sum() / (len(counts) * counts), dtype=torch.float32)


def train_one(model, train_loader, val_loader, device, epochs, lr, weights):
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    crit = nn.CrossEntropyLoss(weight=weights)
    tr_l, va_l = [], []
    best = {"acc": -1.0, "state": None, "preds": [], "tgts": []}

    for _ in range(epochs):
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
        tr_l.append(run / len(train_loader.dataset))

        model.eval()
        vl, preds, tgts = 0.0, [], []
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                logits = model(xb)
                vl += crit(logits, yb).item() * len(yb)
                preds.extend(logits.argmax(1).cpu().tolist())
                tgts.extend(yb.cpu().tolist())
        va_l.append(vl / len(val_loader.dataset))
        acc = accuracy_score(tgts, preds)
        if acc >= best["acc"]:
            best.update(acc=acc, state={k: v.cpu().clone() for k, v in model.state_dict().items()}, preds=preds, tgts=tgts)

    if best["state"]:
        model.load_state_dict(best["state"])
    metrics = {
        "accuracy": float(accuracy_score(best["tgts"], best["preds"])),
        "macro_f1": float(f1_score(best["tgts"], best["preds"], average="macro", zero_division=0)),
        "report": classification_report(best["tgts"], best["preds"], zero_division=0),
        "confusion": confusion_matrix(best["tgts"], best["preds"]).tolist(),
    }
    return tr_l, va_l, metrics


def build_model(name: str, num_classes: int, in_ch: int, device: torch.device, t: int = 64) -> nn.Module:
    if name == "stsanet":
        cfg = STSAConfig(t=t, d=in_ch, num_classes=num_classes)
        return STSANet(cfg).to(device)
    if name == "stgcn":
        return STGCN(coco_adjacency().to(device), num_classes, in_channels=in_ch).to(device)
    raise ValueError(name)


def save_attn_figure(model: STSANet, sample: torch.Tensor, path: Path) -> None:
    model.eval()
    with torch.no_grad():
        _, weights = model.forward_with_attn(sample)
    ws = weights[0][0]
    if ws is None:
        return
    w = ws[0].cpu().numpy()
    if w.ndim == 1:
        w = w.reshape(1, -1)
    plt.figure(figsize=(6, 4))
    plt.imshow(w, cmap="viridis", aspect="auto")
    plt.colorbar()
    plt.title("Spatial attention (batch 0, frame 0)")
    plt.savefig(path, dpi=150)
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["stsanet", "stgcn"], default="stsanet")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=48)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--features", choices=["xy", "xy+vel"], default="xy")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pack = np.load(DATA_DIR / "yolo_segments.npz")
    x, y, person = pack["x"], pack["y"], pack["person"]
    num_classes = int(pack["num_classes"])
    in_ch = 4 if args.features == "xy+vel" else 2
    t = x.shape[2]

    out = SCRIPT_DIR / "results" / args.model
    out.mkdir(parents=True, exist_ok=True)
    (SCRIPT_DIR / "models").mkdir(exist_ok=True)

    gkf = GroupKFold(n_splits=5)
    fold_scores = []
    for fold, (tr_idx, va_idx) in enumerate(gkf.split(x, y, groups=person)):
        train_ds = SkeletonDataset(x[tr_idx], y[tr_idx], augment=True, features=args.features)
        val_ds = SkeletonDataset(x[va_idx], y[va_idx], augment=False, features=args.features)
        train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
        val_loader = DataLoader(val_ds, batch_size=args.batch_size)
        w = class_weights(y[tr_idx]).to(device)
        model = build_model(args.model, num_classes, in_ch, device, t=t)
        tr_l, va_l, metrics = train_one(model, train_loader, val_loader, device, args.epochs, args.lr, w)
        fold_scores.append(metrics["accuracy"])
        print(f"fold {fold} acc={metrics['accuracy']:.3f} f1={metrics['macro_f1']:.3f}")
        if fold == 0:
            ckpt = SCRIPT_DIR / "models" / f"{args.model}_fold0.pt"
            torch.save(model.state_dict(), ckpt)
            (out / "metrics_fold0.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
            cm = np.array(metrics["confusion"])
            plt.figure(figsize=(8, 8))
            plt.imshow(cm, cmap="Blues")
            plt.colorbar()
            plt.title(f"Confusion matrix ({args.model}, fold 0)")
            plt.savefig(out / "confusion_fold0.png", dpi=150)
            plt.close()
            plt.figure()
            plt.plot(tr_l, label="train")
            plt.plot(va_l, label="val")
            plt.legend()
            plt.savefig(out / "learning_curve.png", dpi=150)
            plt.close()
            if args.model == "stsanet":
                xb, _ = next(iter(val_loader))
                save_attn_figure(model, xb[:1].to(device), out / "spatial_attn_sample.png")

    summary = {"fold_acc": fold_scores, "mean_acc": float(np.mean(fold_scores)), "std_acc": float(np.std(fold_scores))}
    (out / "cv_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    main()