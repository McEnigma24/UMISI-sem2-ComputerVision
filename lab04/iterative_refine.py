#!/usr/bin/env python3
"""Doprecyzowanie rogów względem bieżącej kalibracji fisheye."""
from __future__ import annotations

import argparse
import glob
import os

import cv2
import numpy as np

from fisheye_common import object_points
from calibrate_fisheye import calibrate, load_csv_points


def refine_csv_dir(csv_dir: str, pattern: tuple[int, int], square: float, k: np.ndarray, d: np.ndarray) -> int:
    total = pattern[0] * pattern[1]
    objp = object_points(pattern, square)
    changed = 0
    for path in glob.glob(os.path.join(csv_dir, "*.csv")):
        pts = np.loadtxt(path, delimiter=",", dtype=np.float64).reshape(-1, 1, 2)
        if pts.shape[0] != total:
            continue
        ok, rvec, tvec = cv2.fisheye.solvePnP(
            objp[0],
            pts.astype(np.float32),
            k.astype(np.float64),
            d.astype(np.float64),
            flags=cv2.SOLVEPNP_ITERATIVE,
        )
        if not ok:
            continue
        proj, _ = cv2.fisheye.projectPoints(objp, rvec, tvec, k, d)
        delta = (pts - proj).reshape(-1, 2)
        if float(np.linalg.norm(delta, axis=1).mean()) < 0.5:
            continue
        new_pts = proj.reshape(-1, 2)
        # lekki krok w stronę projekcji (stabilizacja)
        blend = 0.65 * new_pts + 0.35 * pts.reshape(-1, 2)
        np.savetxt(path, blend, fmt="%.4f", delimiter=",")
        changed += 1
    return changed


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv-dir", default="csv")
    parser.add_argument("--out", default="results/lab_video")
    parser.add_argument("--pattern", default="7x7")
    parser.add_argument("--iterations", type=int, default=4)
    args = parser.parse_args()
    pat = (7, 7) if args.pattern == "7x7" else (8, 6)
    for it in range(args.iterations):
        rep = calibrate(args.csv_dir, args.out, pat, 0.04)
        k = np.array(rep["K"])
        d = np.array(rep["D"]).reshape(4, 1)
        n = refine_csv_dir(args.csv_dir, pat, 0.04, k, d)
        print(f"iter {it+1}: RMS={rep['rms_px']:.4f}px, zaktualizowano {n} CSV")
        if n == 0:
            break


if __name__ == "__main__":
    main()
