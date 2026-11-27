#!/usr/bin/env python3
"""Wybór reprezentatywnych klatek z output_sequence.mp4 pod kalibrację."""
from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass

import cv2
import numpy as np

VIDEO_DEFAULT = "output_sequence.mp4"
OUT_IMGS = "imgs"
OUT_META = "results/selection.json"
OUT_SHEET = "figures/selected_frames.png"


@dataclass
class FrameScore:
    index: int
    sharpness: float
    density: float
    cx: float
    cy: float
    area: float
    angle_deg: float


def mask_overlay(gray: np.ndarray) -> np.ndarray:
    g = gray.copy()
    g[:72, :480] = 0
    return g


def frame_metrics(frame_bgr: np.ndarray) -> tuple[float, float, float, float, float, float]:
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    g = mask_overlay(gray)
    sharp = float(cv2.Laplacian(g, cv2.CV_64F).var())
    density = float(np.count_nonzero(g > 25)) / g.size
    blur = cv2.GaussianBlur(g, (5, 5), 0)
    _, bw = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    bw = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    bw = cv2.morphologyEx(bw, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(bw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    h, w = gray.shape
    cx, cy, area, angle = w / 2, h / 2, 0.0, 0.0
    if contours:
        c = max(contours, key=cv2.contourArea)
        if cv2.contourArea(c) > 800:
            rect = cv2.minAreaRect(c)
            (cx, cy), (rw, rh), angle = rect
            area = float(rw * rh)
    return sharp, density, float(cx), float(cy), area, float(angle)


def farthest_point_select(candidates: list[FrameScore], k: int) -> list[FrameScore]:
    if len(candidates) <= k:
        return candidates
  # normalize features
    feats = np.array(
        [[c.cx, c.cy, np.sqrt(c.area), c.angle_deg, c.sharpness, c.density] for c in candidates],
        dtype=np.float64,
    )
    mean = feats.mean(axis=0)
    std = feats.std(axis=0)
    std[std < 1e-6] = 1.0
    feats = (feats - mean) / std
    # start: highest composite quality
    quality = np.array([c.sharpness * (0.5 + c.density) for c in candidates])
    selected = [int(np.argmax(quality))]
    while len(selected) < k:
        dists = []
        for i in range(len(candidates)):
            if i in selected:
                dists.append(-1.0)
                continue
            d = min(np.linalg.norm(feats[i] - feats[j]) for j in selected)
            dists.append(d * (0.5 + quality[i] / (quality.max() + 1e-6)))
        nxt = int(np.argmax(dists))
        selected.append(nxt)
    return [candidates[i] for i in sorted(selected)]


def build_contact_sheet(frames: list[tuple[int, np.ndarray]], out_path: str) -> None:
    thumbs = []
    for idx, fr in frames:
        t = cv2.resize(fr, (320, 180))
        cv2.putText(t, str(idx), (5, 170), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        thumbs.append(t)
    cols = 5
    while len(thumbs) % cols:
        thumbs.append(np.zeros_like(thumbs[0]))
    rows = [np.hstack(thumbs[i : i + cols]) for i in range(0, len(thumbs), cols)]
    sheet = np.vstack(rows)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    cv2.imwrite(out_path, sheet)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", default=VIDEO_DEFAULT)
    parser.add_argument("--count", type=int, default=18)
    parser.add_argument("--min-sharp", type=float, default=15.0)
    parser.add_argument("--min-density", type=float, default=0.02)
    args = parser.parse_args()

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise FileNotFoundError(args.video)

    all_frames: list[np.ndarray] = []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        all_frames.append(fr)
    cap.release()

    scored: list[FrameScore] = []
    for i, fr in enumerate(all_frames):
        sharp, density, cx, cy, area, angle = frame_metrics(fr)
        if sharp < args.min_sharp or density < args.min_density or area < 5000:
            continue
        if density > 0.94 and area > 300000:
            continue
        scored.append(FrameScore(i, sharp, density, cx, cy, area, angle))

    if len(scored) < 5:
        raise RuntimeError(f"Za mało klatek po filtrze ({len(scored)}). Obniż progi.")

    picked = farthest_point_select(scored, args.count)
    os.makedirs(OUT_IMGS, exist_ok=True)
    os.makedirs("figures", exist_ok=True)
    os.makedirs("results", exist_ok=True)

    saved = []
    thumbs = []
    for fs in picked:
        name = f"frame_{fs.index:05d}.jpg"
        path = os.path.join(OUT_IMGS, name)
        cv2.imwrite(path, all_frames[fs.index], [int(cv2.IMWRITE_JPEG_QUALITY), 95])
        saved.append(
            {
                "index": fs.index,
                "file": name,
                "sharpness": fs.sharpness,
                "density": fs.density,
                "cx": fs.cx,
                "cy": fs.cy,
                "area": fs.area,
                "angle_deg": fs.angle_deg,
            }
        )
        thumbs.append((fs.index, all_frames[fs.index]))

    with open(OUT_META, "w", encoding="utf-8") as f:
        json.dump({"video": args.video, "selected": saved}, f, indent=2)
    build_contact_sheet(thumbs, OUT_SHEET)
    print(f"Wybrano {len(picked)} klatek -> {OUT_IMGS}/, meta: {OUT_META}")


if __name__ == "__main__":
    main()
