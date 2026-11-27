#!/usr/bin/env python3
"""Kalibracja fisheye (KB4) z plików CSV."""
from __future__ import annotations

import argparse
import glob
import json
import os

import cv2
import numpy as np
from scipy.optimize import least_squares

from fisheye_common import (
    IMAGE_HEIGHT,
    IMAGE_WIDTH,
    LENS_FOCAL_LENGTH_MM,
    PANORAMA_FOV_H_DEG,
    PANORAMA_FOV_V_DEG,
    SENSOR_PIXEL_SIZE_MM,
    SQUARE_SIZE_METERS,
    build_panoramic_lut,
    nominal_k,
    object_points,
    save_json,
)

DEFAULT_PATTERN = (7, 7)


def load_csv_points(csv_dir: str, pattern: tuple[int, int]) -> tuple[list, list, list[str]]:
    total = pattern[0] * pattern[1]
    objp = object_points(pattern, 1.0)  # square scaling applied separately via object scale
    files = sorted(glob.glob(os.path.join(csv_dir, "*.csv")))
    objpoints: list = []
    imgpoints: list = []
    names: list[str] = []
    for path in files:
        pts = np.loadtxt(path, delimiter=",", dtype=np.float64)
        if pts.shape != (total, 2):
            print(f"[POMIŃ] {path}: kształt {pts.shape}")
            continue
        imgpoints.append(pts.astype(np.float32).reshape(-1, 1, 2))
        objpoints.append(objp)
        names.append(os.path.basename(path))
    return objpoints, imgpoints, names


def per_view_errors(
    objpoints: list,
    imgpoints: list,
    rvecs: list,
    tvecs: list,
    k: np.ndarray,
    d: np.ndarray,
) -> list[float]:
    errs = []
    for objp, imgp, r, t in zip(objpoints, imgpoints, rvecs, tvecs, strict=True):
        proj, _ = cv2.fisheye.projectPoints(objp, r, t, k, d)
        diff = proj - imgp
        errs.append(float(np.sqrt((diff**2).sum(axis=2)).mean()))
    return errs


def prune_views(
    objpoints: list,
    imgpoints: list,
    names: list[str],
    rvecs: list,
    tvecs: list,
    k: np.ndarray,
    d: np.ndarray,
    max_mult: float = 2.0,
    min_keep: int = 5,
) -> tuple[list, list, list[str], list, list, list[float]]:
    errs = per_view_errors(objpoints, imgpoints, rvecs, tvecs, k, d)
    med = float(np.median(errs))
    keep = [i for i, e in enumerate(errs) if e <= max_mult * med or len(errs) <= min_keep]
    if len(keep) < min_keep:
        keep = list(range(len(errs)))
    obj2 = [objpoints[i] for i in keep]
    img2 = [imgpoints[i] for i in keep]
    names2 = [names[i] for i in keep]
    return obj2, img2, names2, errs, keep, [errs[i] for i in keep]


def scipy_refine_fisheye(
    objpoints: list,
    imgpoints: list,
    k: np.ndarray,
    d: np.ndarray,
    rvecs: list,
    tvecs: list,
) -> tuple[np.ndarray, np.ndarray, list, list, float]:
    """Lokalna optymalizacja K, D i pozyc planarnych tablic."""

    def project(
        fx: float,
        fy: float,
        cx: float,
        cy: float,
        dist: np.ndarray,
        rv: np.ndarray,
        tv: np.ndarray,
        objp: np.ndarray,
    ) -> np.ndarray:
        kk = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float64)
        dd = dist.reshape(4, 1)
        pts, _ = cv2.fisheye.projectPoints(objp, rv, tv, kk, dd)
        return pts.reshape(-1, 2)

    base_k = k.astype(np.float64)
    base_d = d.astype(np.float64).reshape(4)
    x0 = np.array(
        [base_k[0, 0], base_k[1, 1], base_k[0, 2], base_k[1, 2], *base_d.tolist()],
        dtype=np.float64,
    )
    for rv, tv in zip(rvecs, tvecs, strict=True):
        x0 = np.concatenate([x0, rv.reshape(3), tv.reshape(3)])

    n_views = len(objpoints)
    chunks = [(objpoints[i], imgpoints[i].reshape(-1, 2)) for i in range(n_views)]

    def residuals(x: np.ndarray) -> np.ndarray:
        fx, fy, cx, cy = x[0], x[1], x[2], x[3]
        dist = x[4:8]
        off = 8
        res = []
        for i, (objp, obs) in enumerate(chunks):
            rv = x[off + i * 6 : off + i * 6 + 3]
            tv = x[off + i * 6 + 3 : off + i * 6 + 6]
            pred = project(fx, fy, cx, cy, dist, rv, tv, objp)
            res.append((pred - obs).reshape(-1))
        return np.concatenate(res)

    lower = np.full_like(x0, -np.inf)
    upper = np.full_like(x0, np.inf)
    lower[0:4] = [50, 50, 0, 0]
    upper[0:4] = [2000, 2000, IMAGE_WIDTH, IMAGE_HEIGHT]
    result = least_squares(residuals, x0, bounds=(lower, upper), loss="soft_l1", f_scale=1.5, max_nfev=200)
    x = result.x
    k_opt = np.array([[x[0], 0, x[2]], [0, x[1], x[3]], [0, 0, 1]], dtype=np.float64)
    d_opt = x[4:8].reshape(4, 1)
    rv_opt, tv_opt = [], []
    off = 8
    for i in range(n_views):
        rv_opt.append(x[off + i * 6 : off + i * 6 + 3].reshape(3, 1).astype(np.float64))
        tv_opt.append(x[off + i * 6 + 3 : off + i * 6 + 6].reshape(3, 1).astype(np.float64))
    rms = float(np.sqrt(np.mean(residuals(x) ** 2)))
    return k_opt, d_opt, rv_opt, tv_opt, rms


def calibrate(
    csv_dir: str,
    out_dir: str,
    pattern: tuple[int, int],
    square: float,
) -> dict:
    os.makedirs(out_dir, exist_ok=True)
    objpoints, imgpoints, names = load_csv_points(csv_dir, pattern)
    if len(objpoints) < 3:
        raise RuntimeError("Za mało plików CSV do kalibracji.")

    total = pattern[0] * pattern[1]
    objp_scaled = object_points(pattern, square)
    objpoints = [objp_scaled for _ in objpoints]

    f_nom = LENS_FOCAL_LENGTH_MM / SENSOR_PIXEL_SIZE_MM
    k_init = np.array(
        [[f_nom, 0.0, IMAGE_WIDTH / 2.0], [0.0, f_nom, IMAGE_HEIGHT / 2.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    d_init = np.zeros((4, 1), dtype=np.float64)
    flags = (
        cv2.fisheye.CALIB_USE_INTRINSIC_GUESS
        + cv2.fisheye.CALIB_FIX_SKEW
        + cv2.fisheye.CALIB_RECOMPUTE_EXTRINSIC
    )

    rms, k, d, rvecs, tvecs = cv2.fisheye.calibrate(
        objpoints,
        imgpoints,
        (IMAGE_WIDTH, IMAGE_HEIGHT),
        k_init,
        d_init,
        flags=flags,
        criteria=(cv2.TERM_CRITERIA_COUNT + cv2.TERM_CRITERIA_EPS, 300, 1e-7),
    )

    obj2, img2, names2, _, keep_idx, _ = prune_views(
        objpoints, imgpoints, names, rvecs, tvecs, k, d
    )
    dropped = [names[i] for i in range(len(names)) if i not in keep_idx]
    if len(obj2) < len(objpoints):
        rms, k, d, rvecs, tvecs = cv2.fisheye.calibrate(
            obj2,
            img2,
            (IMAGE_WIDTH, IMAGE_HEIGHT),
            k,
            d,
            flags=flags,
            criteria=(cv2.TERM_CRITERIA_COUNT + cv2.TERM_CRITERIA_EPS, 300, 1e-7),
        )
        objpoints, imgpoints, names = obj2, img2, names2
    errs_keep = per_view_errors(objpoints, imgpoints, rvecs, tvecs, k, d)

    if rms > 0.5:
        try:
            k_ref, d_ref, r_ref, t_ref, rms_ref = scipy_refine_fisheye(
                objpoints, imgpoints, k, d, rvecs, tvecs
            )
            if rms_ref < rms:
                k, d, rvecs, tvecs, rms = k_ref, d_ref, r_ref, t_ref, rms_ref
                errs_keep = per_view_errors(objpoints, imgpoints, rvecs, tvecs, k, d)
        except Exception as exc:
            print(f"[OSTRZEŻENIE] scipy refine: {exc}")

    map_x, map_y = build_panoramic_lut(k, d)
    np.save(os.path.join(out_dir, "K_calibrated.npy"), k)
    np.save(os.path.join(out_dir, "D_calibrated.npy"), d)
    np.save(os.path.join(out_dir, "map_pan_x.npy"), map_x)
    np.save(os.path.join(out_dir, "map_pan_y.npy"), map_y)

    report = {
        "pattern": pattern,
        "square_m": square,
        "rms_px": float(rms),
        "K": k.tolist(),
        "D": d.flatten().tolist(),
        "views": [
            {"file": n, "per_view_rms_px": float(e)} for n, e in zip(names, errs_keep, strict=True)
        ],
        "dropped_files": dropped,
        "nominal_K": nominal_k().tolist(),
        "panorama_fov_deg": [PANORAMA_FOV_H_DEG, PANORAMA_FOV_V_DEG],
    }
    save_json(os.path.join(out_dir, "calib.json"), report)
    print(f"RMS={rms:.4f} px, widoki={len(names2)}, wynik -> {out_dir}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv-dir", default="csv")
    parser.add_argument("--out", default="results/lab_video")
    parser.add_argument("--pattern", default="7x7")
    parser.add_argument("--square", type=float, default=SQUARE_SIZE_METERS)
    args = parser.parse_args()
    pat = DEFAULT_PATTERN if args.pattern == "7x7" else (8, 6)
    calibrate(args.csv_dir, args.out, pat, args.square)


if __name__ == "__main__":
    main()
