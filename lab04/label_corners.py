#!/usr/bin/env python3
"""Półautomatyczne etykietowanie rogów szachownicy (obrazy zdarzeniowe)."""
from __future__ import annotations

import argparse
import glob
import json
import os

import cv2
import numpy as np

from fisheye_common import (
    PATTERN_7X7,
    grid_from_outer_quad,
    grid_quality,
    pick_board_quad,
    refine_grid_lines,
)

IMGS_DIR = "imgs"
CSV_DIR = "csv"
FIG_DIR = "figures/labels"
META_PATH = "seeds.json"


def save_overlay(path: str, bgr: np.ndarray, quad: np.ndarray, pts: np.ndarray) -> None:
    vis = bgr.copy()
    for pt in pts:
        cv2.circle(vis, (int(pt[0]), int(pt[1])), 4, (0, 0, 255), -1)
        cv2.circle(vis, (int(pt[0]), int(pt[1])), 6, (0, 255, 255), 1)
    cv2.polylines(vis, [quad.astype(int)], True, (0, 255, 0), 2)
    cv2.imwrite(path, vis)


def label_image(
    path: str,
    pattern: tuple[int, int],
    csv_dir: str = CSV_DIR,
    fig_dir: str = FIG_DIR,
) -> dict | None:
    bgr = cv2.imread(path)
    if bgr is None:
        return None
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    quad = pick_board_quad(gray, pattern)
    if quad is None:
        return None
    grid0 = grid_from_outer_quad(quad, pattern)
    pts = refine_grid_lines(gray, grid0, pattern=pattern)
    gq = grid_quality(gray, pts.reshape(pattern[1], pattern[0], 2), pattern)
    if pts.shape[0] != pattern[0] * pattern[1] or gq < 0.0:
        return None
    base = os.path.splitext(os.path.basename(path))[0].replace(".png", "")
    os.makedirs(csv_dir, exist_ok=True)
    os.makedirs(fig_dir, exist_ok=True)
    csv_path = os.path.join(csv_dir, f"{base}.csv")
    np.savetxt(csv_path, pts, fmt="%.4f", delimiter=",")
    save_overlay(os.path.join(fig_dir, f"{base}.jpg"), bgr, quad, pts)
    return {
        "file": os.path.basename(path),
        "csv": csv_path,
        "quad": quad.tolist(),
        "points": pts.tolist(),
        "quality": gq,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--imgs", default=IMGS_DIR)
    parser.add_argument("--pattern", default="7x7")
    parser.add_argument("--csv-dir", default=CSV_DIR)
    parser.add_argument("--fig-dir", default=FIG_DIR)
    args = parser.parse_args()
    if args.pattern.lower() == "7x7":
        pattern = PATTERN_7X7
    elif args.pattern.lower() == "8x6":
        pattern = (8, 6)
    else:
        raise ValueError(args.pattern)

    paths = sorted(glob.glob(os.path.join(args.imgs, "*.jpg")) + glob.glob(os.path.join(args.imgs, "*.png")))
    if not paths:
        raise FileNotFoundError(f"Brak obrazów w {args.imgs}")

    meta = []
    failed = []
    for p in paths:
        r = label_image(p, pattern, args.csv_dir, args.fig_dir)
        if r is None:
            failed.append(os.path.basename(p))
        else:
            meta.append(r)

    with open(META_PATH, "w", encoding="utf-8") as f:
        json.dump({"pattern": pattern, "labeled": meta, "failed": failed}, f, indent=2)
    print(f"Etykiet: {len(meta)} OK, {len(failed)} pominięte. CSV -> {args.csv_dir}/")
    if failed:
        print("Pominięte:", ", ".join(failed))


if __name__ == "__main__":
    main()
