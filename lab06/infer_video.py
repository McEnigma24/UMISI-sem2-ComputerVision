#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import io
import zipfile
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch

from pose_data import RB_ZIP, normalize_skeleton, parse_yolo_pose_csv
from stsanet import STSAConfig, STSANet

SCRIPT_DIR = Path(__file__).resolve().parent
COCO_EDGES = [
    (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
    (5, 11), (6, 12), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
]


def load_stsa(ckpt: Path, device: torch.device, t: int = 64) -> STSANet:
    m = STSANet(STSAConfig(t=t)).to(device)
    m.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
    m.eval()
    return m


def sliding_predict(model: STSANet, seq: np.ndarray, device, win=64, step=8):
    c, t, v = seq.shape
    starts, preds, confs = [], [], []
    for s in range(0, max(1, t - win + 1), step):
        clip = seq[:, s : s + win, :]
        if clip.shape[1] < win:
            clip = np.pad(clip, ((0, 0), (0, win - clip.shape[1]), (0, 0)), mode="edge")
        xb = torch.tensor(clip, dtype=torch.float32, device=device).unsqueeze(0)
        with torch.no_grad():
            prob = torch.softmax(model(xb), dim=1)[0]
        starts.append(s)
        preds.append(int(prob.argmax()))
        confs.append(float(prob.max()))
    return np.array(starts), np.array(preds), np.array(confs)


def draw_skeleton(frame: np.ndarray, kpts_norm: np.ndarray) -> None:
    h, w = frame.shape[:2]
    pts = [(int(kpts_norm[i, 0] * w), int(kpts_norm[i, 1] * h)) for i in range(17)]
    for x, y in pts:
        cv2.circle(frame, (x, y), 3, (0, 255, 0), -1)
    for i, j in COCO_EDGES:
        cv2.line(frame, pts[i], pts[j], (0, 255, 0), 2)


def plot_timeline(gt: np.ndarray, starts, preds, out_png: Path, num_classes: int = 16):
    t = len(gt)
    pred_curve = np.full(t, -1, dtype=np.int32)
    for s, p in zip(starts, preds):
        pred_curve[s : min(t, s + 64)] = p
    fig, ax = plt.subplots(2, 1, figsize=(14, 4), sharex=True)
    g = gt.copy()
    g[g < 0] = num_classes
    ax[0].plot(g, lw=0.8)
    ax[0].set_ylabel("GT")
    ax[1].plot(pred_curve, lw=0.8, color="C1")
    ax[1].set_ylabel("STSA")
    ax[1].set_xlabel("klatka")
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close()


def find_recording_index(stem: str = "007_wf30trd1") -> int:
    meta = np.load(SCRIPT_DIR / "data" / "yolo_full" / "meta.npy", allow_pickle=True)
    for row in meta:
        if len(row) > 3 and row[3] == stem:
            return int(row[0])
    raise KeyError(stem)


def run_timeline(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_stsa(args.checkpoint, device)
    idx = find_recording_index(args.stem)
    fx = np.load(SCRIPT_DIR / "data" / "yolo_full" / f"{idx:03d}_x.npy")
    fy = np.load(SCRIPT_DIR / "data" / "yolo_full" / f"{idx:03d}_y.npy")
    starts, preds, confs = sliding_predict(model, fx, device, args.window, args.step)
    out = SCRIPT_DIR / "results" / "infer"
    out.mkdir(parents=True, exist_ok=True)
    plot_timeline(fy, starts, preds, out / f"timeline_{args.stem}.png")
    np.savez(out / f"timeline_{args.stem}.npz", starts=starts, preds=preds, confs=confs, gt=fy)
    print(f"timeline -> {out / f'timeline_{args.stem}.png'}")


def run_avi_demo(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_stsa(args.checkpoint, device)
    stem = args.stem
    pose = parse_yolo_pose_csv(
        zipfile.ZipFile(RB_ZIP)
        .read(f"RB_students_CV_2026/label_yolo_csv/yolo_pose_csv/{stem}.csv")
        .decode("utf-8", errors="replace")
    )
    avi_bytes = zipfile.ZipFile(RB_ZIP).read(f"RB_students_CV_2026/yolo/{stem}.avi")
    tmp = SCRIPT_DIR / "data" / "_tmp_demo.avi"
    tmp.write_bytes(avi_bytes)

    cap = cv2.VideoCapture(str(tmp))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    out_path = SCRIPT_DIR / "results" / "videos" / f"{stem}_stsanet_demo.mp4"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

    buf: list[np.ndarray] = []
    win = args.window
    fi = 0
    pred_txt = "—"
    while True:
        ok, frame = cap.read()
        if not ok or fi >= pose.shape[0]:
            break
        kn = normalize_skeleton(pose[fi : fi + 1, :, :2])[0]
        draw_skeleton(frame, pose[fi, :, :2])
        buf.append(kn)
        if len(buf) >= win:
            clip = np.stack(buf[-win:], axis=0).transpose(2, 0, 1)
            xb = torch.tensor(clip, dtype=torch.float32, device=device).unsqueeze(0)
            with torch.no_grad():
                prob = torch.softmax(model(xb), dim=1)[0]
            p = int(prob.argmax())
            pred_txt = f"akcja_{p+1:02d} ({prob.max():.2f})"
        cv2.putText(frame, pred_txt, (16, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 200, 255), 2)
        writer.write(frame)
        fi += 1
        if args.max_frames and fi >= args.max_frames:
            break

    cap.release()
    writer.release()
    tmp.unlink(missing_ok=True)
    print(f"demo AVI: {out_path}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["timeline", "avi_demo"], required=True)
    p.add_argument("--checkpoint", type=Path, default=SCRIPT_DIR / "models" / "stsanet_fold0.pt")
    p.add_argument("--stem", default="007_wf30trd1")
    p.add_argument("--window", type=int, default=64)
    p.add_argument("--step", type=int, default=8)
    p.add_argument("--max-frames", type=int, default=0)
    args = p.parse_args()
    if args.mode == "timeline":
        run_timeline(args)
    else:
        run_avi_demo(args)


if __name__ == "__main__":
    main()