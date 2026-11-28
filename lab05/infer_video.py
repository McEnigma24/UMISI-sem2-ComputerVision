#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Rozpoznawanie akcji: okno przesuwne na CSV lub wideo + MediaPipe."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch

from graph import get_adjacency
from pose_data import normalize_skeleton, parse_yolo_pose_csv
from stgcn import STGCN

SCRIPT_DIR = Path(__file__).resolve().parent
sys_path = SCRIPT_DIR.parent / "lab03"
import sys

sys.path.insert(0, str(sys_path))
from pose_common import blaze33_to_coco17  # noqa: E402
COCO_EDGES = [
    (0, 1), (0, 2), (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
    (5, 11), (6, 12), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
]


def csv_to_tensor(csv_path: Path) -> np.ndarray:
    pose = parse_yolo_pose_csv(csv_path.read_text(encoding="utf-8", errors="replace"))
    xy = normalize_skeleton(pose, "coco17")
    return xy.transpose(2, 0, 1)  # C,T,V


def sliding_predict(
    model: STGCN,
    seq: np.ndarray,
    device: torch.device,
    win: int = 64,
    step: int = 8,
) -> tuple[np.ndarray, np.ndarray]:
    c, t, v = seq.shape
    starts, preds, confs = [], [], []
    for s in range(0, max(1, t - win + 1), step):
        clip = seq[:, s : s + win, :]
        if clip.shape[1] < win:
            pad = win - clip.shape[1]
            clip = np.pad(clip, ((0, 0), (0, pad), (0, 0)), mode="edge")
        xb = torch.tensor(clip, dtype=torch.float32, device=device).unsqueeze(0)
        with torch.no_grad():
            logits = model(xb)
            prob = torch.softmax(logits, dim=1)[0]
        preds.append(int(prob.argmax().item()))
        confs.append(float(prob.max().item()))
        starts.append(s)
    return np.array(starts), np.array(preds), np.array(confs)


def draw_skeleton(frame: np.ndarray, kpts: np.ndarray, color=(0, 255, 0)) -> None:
    h, w = frame.shape[:2]
    pts = []
    for i in range(kpts.shape[0]):
        x, y = int(kpts[i, 0] * w), int(kpts[i, 1] * h)
        pts.append((x, y))
        cv2.circle(frame, (x, y), 3, color, -1)
    for i, j in COCO_EDGES:
        if i < len(pts) and j < len(pts):
            cv2.line(frame, pts[i], pts[j], color, 2)


def overlay_video(
    video: Path,
    csv_coco: Path,
    starts: np.ndarray,
    preds: np.ndarray,
    confs: np.ndarray,
    out_path: Path,
    class_names: list[str],
) -> None:
    pose = parse_yolo_pose_csv(csv_coco.read_text(encoding="utf-8", errors="replace"))
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 15.0
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    out = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    ptr = 0
    fi = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        fi += 1
        if fi - 1 < pose.shape[0]:
            draw_skeleton(frame, pose[fi - 1, :, :2])
        while ptr + 1 < len(starts) and starts[ptr + 1] <= fi - 1:
            ptr += 1
        if len(starts):
            lab = preds[ptr]
            txt = f"{class_names[lab]} ({confs[ptr]:.2f})"
            cv2.putText(frame, txt, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 200, 255), 2)
        out.write(frame)
    cap.release()
    out.release()
    print(f"Wideo: {out_path}")


def plot_timeline(
    frame_labels: np.ndarray,
    starts: np.ndarray,
    preds: np.ndarray,
    out_png: Path,
    num_classes: int,
) -> None:
    t = len(frame_labels)
    pred_curve = np.full(t, -1, dtype=np.int32)
    for s, p in zip(starts, preds):
        end = min(t, s + 64)
        pred_curve[s:end] = p
    fig, ax = plt.subplots(2, 1, figsize=(14, 4), sharex=True)
    gt = frame_labels.copy()
    gt[gt < 0] = num_classes
    ax[0].plot(gt, linewidth=0.8)
    ax[0].set_ylabel("etykieta GT")
    ax[0].set_ylim(-0.5, num_classes + 0.5)
    ax[1].plot(pred_curve, linewidth=0.8, color="C1")
    ax[1].set_ylabel("predykcja")
    ax[1].set_xlabel("klatka")
    ax[1].set_ylim(-0.5, num_classes - 0.5)
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)
    print(f"Oś czasu: {out_png}")


def load_model(ckpt: Path, num_classes: int, device: torch.device) -> STGCN:
    a, _ = get_adjacency("coco17")
    model = STGCN(torch.tensor(a, device=device), num_classes, in_channels=2)
    model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
    model.eval()
    return model.to(device)


def run_yolo_eval(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    num_classes = 16
    names = [f"akcja_{i+1:02d}" for i in range(num_classes)]
    model = load_model(args.checkpoint, num_classes, device)
    full_dir = SCRIPT_DIR / "data" / "yolo_full"
    meta = np.load(full_dir / "meta.npy")
    # test: ostatnie 4 osoby (najwyższe pid)
    pids = sorted(set(meta[:, 1].tolist()))
    test_pid = pids[-1]
    idx = int(meta[np.where(meta[:, 1] == test_pid)[0][0], 0])
    fx = np.load(full_dir / f"{idx:03d}_x.npy")
    fy = np.load(full_dir / f"{idx:03d}_y.npy")
    starts, preds, confs = sliding_predict(model, fx, device, args.window, args.step)
    out = SCRIPT_DIR / "results" / "infer"
    out.mkdir(parents=True, exist_ok=True)
    plot_timeline(fy, starts, preds, out / f"timeline_pid{test_pid}.png", num_classes)
    np.savez(out / f"timeline_pid{test_pid}.npz", starts=starts, preds=preds, confs=confs, gt=fy)


def run_mediapipe_demo(args: argparse.Namespace) -> None:
    from extract_mediapipe import make_detector  # noqa: WPS433

    import mediapipe as mp

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    num_classes = 16
    names = [f"akcja_{i+1:02d}" for i in range(num_classes)]
    model = load_model(args.checkpoint, num_classes, device)

    cap = cv2.VideoCapture(str(args.video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 15.0
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    det = make_detector("heavy")
    win = args.window
    buf: list[np.ndarray] = []
    fi = 0
    out_path = SCRIPT_DIR / "results" / "videos" / f"{args.video.stem}_stgcn.mp4"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    cur_pred, cur_conf = 0, 0.0

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        fi += 1
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = det.detect_for_video(
            mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), int((fi / fps) * 1000)
        )
        if res.pose_landmarks:
            lm = res.pose_landmarks[0]
            k33 = np.zeros((33, 3), dtype=np.float32)
            for i, p in enumerate(lm):
                k33[i] = [p.x, p.y, float(p.visibility)]
            k17n = blaze33_to_coco17(np.column_stack([k33[:, 0], k33[:, 1], k33[:, 2]]))[:, :2]
            seq = normalize_skeleton(k17n.reshape(1, 17, 2), "coco17")
            buf.append(seq[0])
            draw_skeleton(frame, k17n)
            if len(buf) >= win:
                clip = np.stack(buf[-win:], axis=0)
                clip = normalize_skeleton(clip, "coco17").transpose(2, 0, 1)
                xb = torch.tensor(clip, dtype=torch.float32, device=device).unsqueeze(0)
                with torch.no_grad():
                    prob = torch.softmax(model(xb), dim=1)[0]
                cur_pred = int(prob.argmax())
                cur_conf = float(prob.max())
        cv2.putText(
            frame,
            f"{names[cur_pred]} ({cur_conf:.2f})",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (0, 200, 255),
            2,
        )
        writer.write(frame)
        if args.max_frames and fi >= args.max_frames:
            break

    cap.release()
    det.close()
    writer.release()
    print(f"Demo MediaPipe: {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["yolo_timeline", "mediapipe_demo"], required=True)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=SCRIPT_DIR / "models" / "yolo_stgcn_fold0.pt",
    )
    parser.add_argument("--video", type=Path, help="dla mediapipe_demo")
    parser.add_argument("--window", type=int, default=64)
    parser.add_argument("--step", type=int, default=8)
    parser.add_argument("--max-frames", type=int, default=400)
    args = parser.parse_args()
    if args.mode == "yolo_timeline":
        run_yolo_eval(args)
    else:
        if not args.video:
            raise SystemExit("Podaj --video")
        run_mediapipe_demo(args)


if __name__ == "__main__":
    main()