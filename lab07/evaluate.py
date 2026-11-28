#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score

from mask_dataloader import get_person_splits
from mask_dataset import CachedMaskWindowDataset
from models import build_model

SCRIPT_DIR = Path(__file__).resolve().parent
STUB = SCRIPT_DIR / "data" / "masks_stub"
NUM_CLASSES = 17


def load_model(name: str, ckpt: Path, device) -> torch.nn.Module:
    m = build_model(name).to(device)
    m.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
    m.eval()
    return m


def frame_predictions(model, folder: str, device, window: int = 11) -> tuple[np.ndarray, np.ndarray]:
    cache = SCRIPT_DIR / "data" / "cache"
    masks = np.load(cache / f"{folder}_masks.npy")
    labels = np.load(cache / f"{folder}_labels.npy")
    t = masks.shape[0]
    acc_probs = np.zeros((t, NUM_CLASSES), dtype=np.float64)
    counts = np.zeros(t, dtype=np.int32)
    with torch.no_grad():
        for start in range(0, t - window + 1, 1):
            clip = masks[start : start + window].astype(np.float32)
            xb = torch.tensor(clip, dtype=torch.float32, device=device).unsqueeze(0).unsqueeze(0)
            prob = torch.softmax(model(xb), dim=1)[0].cpu().numpy()
            for i in range(window):
                acc_probs[start + i] += prob
                counts[start + i] += 1
    counts[counts == 0] = 1
    probs = acc_probs / counts[:, None]
    pred = probs.argmax(1)
    return pred, labels


def segment_accuracy(gt: np.ndarray, pred: np.ndarray) -> float:
    segs = []
    i = 0
    while i < len(gt):
        c = gt[i]
        j = i
        while j < len(gt) and gt[j] == c:
            j += 1
        if c > 0:
            vote = np.bincount(pred[i:j], minlength=NUM_CLASSES).argmax()
            segs.append(vote == c)
        i = j
    return float(np.mean(segs)) if segs else 0.0


def make_video(folder: str, pred: np.ndarray, out: Path) -> None:
    masks = np.load(SCRIPT_DIR / "data" / "cache" / f"{folder}_masks.npy")
    labels = np.load(SCRIPT_DIR / "data" / "cache" / f"{folder}_labels.npy")
    h, w = 256, 256
    writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), 15.0, (w, h))
    for i in range(min(len(pred), masks.shape[0], 800)):
        frame = cv2.resize((masks[i] * 255).astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
        frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
        txt = f"GT:{labels[i]} PR:{pred[i]}"
        cv2.putText(frame, txt, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        writer.write(frame)
    writer.release()


def evaluate_model(name: str, device, window: int) -> dict:
    ckpt = SCRIPT_DIR / "models" / f"{name}_best.pt"
    if not ckpt.exists():
        return {}
    model = load_model(name, ckpt, device)
    import check_dataloader

    check_dataloader.build_stub_meta()
    _, test_p = get_person_splits(str(STUB), test_ratio=0.2, seed=42)
    test_ds = CachedMaskWindowDataset(person_ids=test_p, window_size=window, overlap=0.5)
    loader = torch.utils.data.DataLoader(test_ds, batch_size=64, shuffle=False)
    preds, tgts = [], []
    with torch.no_grad():
        for xb, yb in loader:
            preds.extend(model(xb.to(device)).argmax(1).cpu().tolist())
            tgts.extend(yb.tolist())
    m = {
        "model": name,
        "window_acc": float(accuracy_score(tgts, preds)),
        "window_macro_f1": float(f1_score(tgts, preds, average="macro", zero_division=0)),
        "window_macro_f1_no_bg": float(
            f1_score([p for t, p in zip(tgts, preds) if t > 0], [t for t, p in zip(tgts, preds) if t > 0], average="macro", zero_division=0)
        ),
    }
    folders = sorted({s[0] for s in test_ds.samples})
    frame_accs, seg_accs = [], []
    eval_dir = SCRIPT_DIR / "results" / "eval"
    eval_dir.mkdir(parents=True, exist_ok=True)
    for folder in folders:
        fpred, flbl = frame_predictions(model, folder, device, window)
        frame_accs.append(accuracy_score(flbl, fpred))
        seg_accs.append(segment_accuracy(flbl, fpred))
        fig, ax = plt.subplots(2, 1, figsize=(12, 3), sharex=True)
        ax[0].plot(flbl, lw=0.6)
        ax[0].set_ylabel("GT")
        ax[1].plot(fpred, lw=0.6, color="C1")
        ax[1].set_ylabel("pred")
        ax[1].set_xlabel("klatka")
        fig.tight_layout()
        fig.savefig(eval_dir / f"timeline_{folder}.png", dpi=120)
        plt.close()
        if folder == "007_wf30trd1":
            vid = SCRIPT_DIR / "results" / "videos"
            vid.mkdir(parents=True, exist_ok=True)
            make_video(folder, fpred, vid / f"{folder}_pred.mp4")
    m["frame_acc_mean"] = float(np.mean(frame_accs))
    m["segment_acc_mean"] = float(np.mean(seg_accs))
    return m


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--window", type=int, default=11)
    args = p.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    summary = []
    for name in ["c3d", "cnnlstm", "cnntransformer"]:
        m = evaluate_model(name, device, args.window)
        if m:
            summary.append(m)
            print(name, m)
    (SCRIPT_DIR / "results" / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()