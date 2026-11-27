#!/usr/bin/env python3
"""Porównanie kalibracji: wideo z zajęć, archiwum 26.10 (8x6), EVK4/D435."""
from __future__ import annotations

import argparse
import glob
import json
import os

import cv2
import matplotlib.pyplot as plt
import numpy as np

from auto_corners import detect_image
from calibrate_fisheye import calibrate
from fisheye_common import (
    LENS_FOCAL_LENGTH_MM,
    SENSOR_PIXEL_SIZE_MM,
    nominal_k,
    save_json,
)
from label_corners import label_image

PATTERN_LAB = (7, 7)
PATTERN_ARCH = (8, 6)


def plot_r_theta(out_path: str, entries: list[dict]) -> None:
    theta = np.linspace(0, np.pi * 0.49, 200)
    f_nom = LENS_FOCAL_LENGTH_MM / SENSOR_PIXEL_SIZE_MM
    plt.figure(figsize=(8, 4.5))
    plt.plot(theta, f_nom * theta, "k--", label="F-Theta idealne (f·θ)")
    for item in entries:
        k = np.array(item["K"])
        d = np.array(item["D"]).reshape(4)
        r = f_nom * theta
        theta_d = theta * (
            1 + d[0] * theta**2 + d[1] * theta**4 + d[2] * theta**6 + d[3] * theta**8
        )
        plt.plot(theta, k[0, 0] * theta_d, label=item["name"])
    plt.xlabel("θ [rad]")
    plt.ylabel("r [px]")
    plt.title("Profil radialny r(θ)")
    plt.legend(fontsize=8)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=140)
    plt.close()


def plot_err_hist(out_path: str, errs: list[float], title: str) -> None:
    plt.figure(figsize=(6, 3.5))
    plt.hist(errs, bins=20, color="#3c78d8", edgecolor="white")
    plt.title(title)
    plt.xlabel("Błąd reprojekcji [px]")
    plt.ylabel("Liczba punktów")
    plt.tight_layout()
    plt.savefig(out_path, dpi=140)
    plt.close()


def prepare_archive_labels() -> str:
    out = "csv_compare/archive_2610"
    fig = "figures/labels_archive_cmp"
    os.makedirs(out, exist_ok=True)
    for path in sorted(glob.glob("data/_calib/*/*.png")):
        label_image(path, PATTERN_ARCH, out, fig)
    return out


def prepare_monitor_auto() -> str:
    out = "csv_compare/monitor_auto"
    os.makedirs(out, exist_ok=True)
    for path in [
        "data/calib_evk4_d435/01/im_00015.png",
        "data/calib_evk4_d435/02/im_00008.png",
        "data/calib_evk4_d435/04/im_00027.png",
    ]:
        base = os.path.splitext(os.path.basename(path))[0]
        detect_image(path, PATTERN_LAB, os.path.join(out, f"{base}.csv"))
    return out


def pinhole_d435() -> dict | None:
    imgs: list[np.ndarray] = []
    objpoints: list[np.ndarray] = []
    pattern = PATTERN_LAB
    obj = np.zeros((pattern[0] * pattern[1], 3), np.float32)
    obj[:, :2] = np.mgrid[0 : pattern[0], 0 : pattern[1]].T.reshape(-1, 2) * 0.04
    for path in sorted(glob.glob("data/calib_evk4_d435/*/*.png")):
        gray = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if gray is None:
            continue
        ok, corners = cv2.findChessboardCornersSB(
            gray, pattern, cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY
        )
        if not ok:
            continue
        sz = os.path.getsize(path)
        if sz < 400000:  # małe klatki to EVK4, pomijamy do D435
            continue
        corners = cv2.cornerSubPix(
            gray,
            corners,
            (5, 5),
            (-1, -1),
            (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 0.01),
        )
        imgs.append(corners.reshape(-1, 1, 2))
        objpoints.append(obj.reshape(-1, 1, 3))
    if len(imgs) < 3:
        return None
    rms, k, dist, _, _ = cv2.calibrateCamera(
        objpoints, imgs, (1280, 720), None, None, flags=cv2.CALIB_FIX_K3
    )
    return {
        "name": "D435 (pinhole)",
        "rms_px": float(rms),
        "K": k.tolist(),
        "D": dist.flatten().tolist(),
        "views": len(imgs),
    }


def collect_pointwise_err(csv_dir: str, pattern: tuple[int, int], calib_dir: str) -> list[float]:
    k = np.load(os.path.join(calib_dir, "K_calibrated.npy"))
    d = np.load(os.path.join(calib_dir, "D_calibrated.npy"))
    errs: list[float] = []
    total = pattern[0] * pattern[1]
    obj = np.zeros((1, total, 3), np.float32)
    obj[0, :, :2] = np.mgrid[0 : pattern[0], 0 : pattern[1]].T.reshape(-1, 2) * 0.04
    for path in glob.glob(os.path.join(csv_dir, "*.csv")):
        pts = np.loadtxt(path, delimiter=",").astype(np.float32).reshape(-1, 1, 2)
        ok, r, t = cv2.fisheye.solvePnP(obj[0], pts, k, d, flags=cv2.SOLVEPNP_ITERATIVE)
        if not ok:
            continue
        pr, _ = cv2.fisheye.projectPoints(obj, r, t, k, d)
        e = np.linalg.norm(pr - pts, axis=2).reshape(-1)
        errs.extend(e.tolist())
    return errs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--lab-csv", default="csv")
    args = parser.parse_args()
    os.makedirs("figures/compare", exist_ok=True)
    os.makedirs("results/compare", exist_ok=True)

    results: list[dict] = []

    # 1) główna kalibracja z zajęć
    lab = calibrate(args.lab_csv, "results/compare/lab_video", PATTERN_LAB, 0.04)
    lab["name"] = "EVK4 – wideo z zajęć (7×7)"
    results.append(lab)
    plot_err_hist(
        "figures/compare/lab_video_err_hist.png",
        collect_pointwise_err(args.lab_csv, PATTERN_LAB, "results/compare/lab_video"),
        "Błędy reprojekcji – wideo zajęć",
    )

    # 2) archiwum 26.10 (8x6)
    arch_csv = prepare_archive_labels()
    if len(glob.glob(f"{arch_csv}/*.csv")) >= 5:
        try:
            arch = calibrate(arch_csv, "results/compare/archive_2610", PATTERN_ARCH, 0.04)
            arch["name"] = "EVK4 – archiwum 26.10 (8×6)"
            results.append(arch)
            plot_err_hist(
                "figures/compare/archive_err_hist.png",
                collect_pointwise_err(arch_csv, PATTERN_ARCH, "results/compare/archive_2610"),
                "Błędy reprojekcji – archiwum 26.10",
            )
        except Exception as exc:
            print("Pominięto archive_2610:", exc)

    # 3) monitor auto 7x7
    mon_csv = prepare_monitor_auto()
    if len(glob.glob(f"{mon_csv}/*.csv")) >= 3:
        try:
            mon = calibrate(mon_csv, "results/compare/monitor_auto", PATTERN_LAB, 0.04)
            mon["name"] = "EVK4 – tablica na monitorze (SB 7×7)"
            results.append(mon)
        except Exception as exc:
            print("Pominięto monitor_auto:", exc)

    pin = pinhole_d435()
    if pin:
        results.append(pin)

    plot_r_theta("figures/compare/r_theta.png", [r for r in results if "K" in r and "D" in r and len(r["D"]) == 4])

    # tabela
    md_lines = [
        "| Zestaw | Wzór | Widoki | RMS [px] | fx | fy | k1…k4 |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for item in results:
        if "K" in item and len(item.get("D", [])) == 4:
            k = np.array(item["K"])
            d = item["D"]
            md_lines.append(
                f"| {item['name']} | {item.get('pattern', ('pinhole',))} | "
                f"{len(item.get('views', [])) if isinstance(item.get('views'), list) else item.get('views', '?')} | "
                f"{item['rms_px']:.3f} | {k[0,0]:.1f} | {k[1,1]:.1f} | "
                f"{', '.join(f'{x:.3f}' for x in d[:4])} |"
            )
    Path = __import__("pathlib").Path
    Path("results/compare/summary_table.md").write_text("\n".join(md_lines), encoding="utf-8")
    save_json("results/compare/summary.json", {"results": results, "nominal_K": nominal_k().tolist()})
    print("Porównanie -> results/compare/ i figures/compare/")


if __name__ == "__main__":
    main()
