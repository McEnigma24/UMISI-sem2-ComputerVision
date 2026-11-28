#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Ekstrakcja szkieletu MediaPipe do CSV (COCO-17 i Blaze 33)."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

SCRIPT_DIR = Path(__file__).resolve().parent
sys_path = SCRIPT_DIR.parent / "lab03"
import sys

sys.path.insert(0, str(sys_path))
from pose_common import BLAZE33_NAMES, COCO17_NAMES, blaze33_to_coco17  # noqa: E402

LANDMARK_CSV_UPPER = [n.upper() for n in COCO17_NAMES]


def make_detector(variant: str) -> vision.PoseLandmarker:
    model_path = SCRIPT_DIR / "models" / "mediapipe" / f"pose_landmarker_{variant}.task"
    opts = vision.PoseLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=str(model_path)),
        running_mode=vision.RunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=0.4,
        min_pose_presence_confidence=0.4,
        min_tracking_confidence=0.4,
    )
    return vision.PoseLandmarker.create_from_options(opts)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("video", type=Path)
    parser.add_argument("--out-dir", type=Path, default=SCRIPT_DIR / "data" / "mediapipe_csv")
    parser.add_argument("--variant", default="heavy")
    parser.add_argument("--max-frames", type=int, default=0)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    stem = args.video.stem
    out_coco = args.out_dir / f"{stem}_coco17.csv"
    out_blaze = args.out_dir / f"{stem}_blaze33.csv"

    cap = cv2.VideoCapture(str(args.video))
    if not cap.isOpened():
        raise SystemExit(f"Nie można otworzyć {args.video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 15.0
    det = make_detector(args.variant)

    coco_rows: list[dict] = []
    blaze_rows: list[dict] = []
    fi = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        fi += 1
        if args.max_frames and fi > args.max_frames:
            break
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        ts = int((fi / fps) * 1000)
        res = det.detect_for_video(mp_img, ts)
        if not res.pose_landmarks:
            continue
        lm_list = res.pose_landmarks[0]
        h, w = frame.shape[:2]
        k33 = np.zeros((33, 3), dtype=np.float32)
        for i, lm in enumerate(lm_list):
            k33[i, 0] = lm.x
            k33[i, 1] = lm.y
            k33[i, 2] = float(lm.visibility)
        k17_px = blaze33_to_coco17(
            np.column_stack([k33[:, 0] * w, k33[:, 1] * h, k33[:, 2]])
        )
        for j, name in enumerate(LANDMARK_CSV_UPPER):
            coco_rows.append(
                {
                    "frame_number": fi,
                    "landmark": name,
                    "x": f"{k17_px[j, 0] / w:.4f}",
                    "y": f"{k17_px[j, 1] / h:.4f}",
                    "z": "0.0",
                }
            )
        for j, name in enumerate(BLAZE33_NAMES):
            blaze_rows.append(
                {
                    "frame_number": fi,
                    "landmark": name.upper(),
                    "x": f"{k33[j, 0]:.4f}",
                    "y": f"{k33[j, 1]:.4f}",
                    "z": "0.0",
                }
            )
        if fi % 300 == 0:
            print(f"klatek {fi}")

    cap.release()
    det.close()
    for path, rows, n_j in [
        (out_coco, coco_rows, 17),
        (out_blaze, blaze_rows, 33),
    ]:
        with path.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["frame_number", "landmark", "x", "y", "z"])
            w.writeheader()
            w.writerows(rows)
        print(f"Zapisano {path} ({len(rows)//n_j if n_j else 0} klatek z ciałem)")


if __name__ == "__main__":
    main()