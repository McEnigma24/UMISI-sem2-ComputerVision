#!/usr/bin/env python3
"""Panorama cylindryczna i widok undistort dla EVK4 fisheye."""
from __future__ import annotations

import argparse
import glob
import os

import cv2
import numpy as np

from fisheye_common import IMAGE_HEIGHT, IMAGE_WIDTH


def load_calib(path: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    k = np.load(os.path.join(path, "K_calibrated.npy"))
    d = np.load(os.path.join(path, "D_calibrated.npy"))
    map_x = np.load(os.path.join(path, "map_pan_x.npy"))
    map_y = np.load(os.path.join(path, "map_pan_y.npy"))
    return k, d, map_x, map_y


def save_triplet(
    frame: np.ndarray,
    idx: int,
    k: np.ndarray,
    d: np.ndarray,
    map_x: np.ndarray,
    map_y: np.ndarray,
    out_dir: str,
) -> None:
    os.makedirs(out_dir, exist_ok=True)
    pan = cv2.remap(frame, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    new_k = cv2.fisheye.estimateNewCameraMatrixForUndistortRectify(
        k, d, (IMAGE_WIDTH, IMAGE_HEIGHT), np.eye(3), balance=0.0
    )
    map1, map2 = cv2.fisheye.initUndistortRectifyMap(
        k, d, np.eye(3), new_k, (IMAGE_WIDTH, IMAGE_HEIGHT), cv2.CV_32FC1
    )
    und = cv2.remap(frame, map1, map2, cv2.INTER_LINEAR)
    base = f"frame_{idx:05d}"
    cv2.imwrite(os.path.join(out_dir, f"{base}_raw.jpg"), frame)
    cv2.imwrite(os.path.join(out_dir, f"{base}_panorama.jpg"), pan)
    cv2.imwrite(os.path.join(out_dir, f"{base}_undist.jpg"), und)
    stack = np.hstack(
        [
            cv2.resize(frame, (480, 270)),
            cv2.resize(pan, (480, 270)),
            cv2.resize(und, (480, 270)),
        ]
    )
    cv2.imwrite(os.path.join(out_dir, f"{base}_compare.jpg"), stack)


def panorama_video(
    video: str,
    calib_dir: str,
    out_video: str,
    map_x: np.ndarray,
    map_y: np.ndarray,
) -> None:
    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        return
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(out_video, fourcc, cap.get(cv2.CAP_PROP_FPS), (IMAGE_WIDTH, IMAGE_HEIGHT))
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        pan = cv2.remap(frame, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        out.write(pan)
    cap.release()
    out.release()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--calib", default="results/lab_video")
    parser.add_argument("--imgs", default="imgs")
    parser.add_argument("--video", default="output_sequence.mp4")
    parser.add_argument("--out", default="figures/panorama")
    parser.add_argument("--make-video", action="store_true")
    args = parser.parse_args()
    k, d, map_x, map_y = load_calib(args.calib)

    for path in sorted(glob.glob(os.path.join(args.imgs, "*.jpg")))[:8]:
        frame = cv2.imread(path)
        if frame is None:
            continue
        base = os.path.splitext(os.path.basename(path))[0]
        idx = int(base.split("_")[-1])
        save_triplet(frame, idx, k, d, map_x, map_y, args.out)

    if args.make_video and os.path.exists(args.video):
        os.makedirs("results/videos", exist_ok=True)
        panorama_video(args.video, args.calib, "results/videos/panorama_sequence.mp4", map_x, map_y)
        print("Zapisano results/videos/panorama_sequence.mp4")
    print(f"Wyniki -> {args.out}")


if __name__ == "__main__":
    main()
