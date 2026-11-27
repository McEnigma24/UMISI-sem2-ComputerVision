#!/usr/bin/env python3
"""Automatyczne rogi (findChessboardCornersSB) dla gęstszych klatek EVK4."""
from __future__ import annotations

import argparse
import glob
import os

import cv2
import numpy as np


def detect_image(path: str, pattern: tuple[int, int], out_csv: str) -> bool:
    img = cv2.imread(path)
    if img is None:
        return False
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    flags = cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY
    ok, corners = cv2.findChessboardCornersSB(gray, pattern, flags)
    if not ok:
        blur = cv2.GaussianBlur(gray, (0, 0), 1.5)
        ok, corners = cv2.findChessboardCornersSB(blur, pattern, flags)
    if not ok:
        return False
    corners = cv2.cornerSubPix(
        gray,
        corners,
        (5, 5),
        (-1, -1),
        (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 0.01),
    )
    pts = corners.reshape(-1, 2)
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    np.savetxt(out_csv, pts, fmt="%.4f", delimiter=",")
    return True


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", nargs="+", required=True)
    parser.add_argument("--pattern", default="7x7")
    parser.add_argument("--out-dir", default="csv_auto")
    args = parser.parse_args()
    pat = (7, 7) if args.pattern == "7x7" else (8, 6)
    os.makedirs(args.out_dir, exist_ok=True)
    n = 0
    for pattern in args.inputs:
        for path in sorted(glob.glob(pattern)):
            base = os.path.splitext(os.path.basename(path))[0]
            out = os.path.join(args.out_dir, f"{base}.csv")
            if detect_image(path, pat, out):
                n += 1
                print("OK", path, "->", out)
    print(f"Zapisano {n} plików w {args.out_dir}")


if __name__ == "__main__":
    main()
