# -*- coding: utf-8 -*-

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from pose_common import COCO17_NAMES, SCRIPT_DIR, VIDEO_FILES, VideoReader

RESULTS = SCRIPT_DIR / "results"
FACE_IDX = [0, 1, 2, 3, 4]
SHOULDER_IDX = [5, 6]
HIP_IDX = [11, 12]


def load_keypoints_csv(path: Path) -> dict[int, list[dict]]:
    by_frame: dict[int, list[dict]] = defaultdict(list)
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            fr = int(row["frame"])
            by_frame[fr].append(row)
    return by_frame


def visible_kpts(row: dict, names: list[str], thr: float = 0.35) -> list[tuple[float, float]]:
    pts = []
    for nm in names:
        c = float(row.get(f"{nm}_c", 0))
        if c >= thr:
            pts.append((float(row[f"{nm}_x"]), float(row[f"{nm}_y"])))
    return pts


def head_ellipse(row: dict, video_key: str) -> tuple | None:
    """Zwraca (cx, cy, ax, ay, angle_deg, rule) lub None."""
    names = COCO17_NAMES
    face = visible_kpts(row, [names[i] for i in FACE_IDX])
    shoulders = visible_kpts(row, [names[i] for i in SHOULDER_IDX])
    hips = visible_kpts(row, [names[i] for i in HIP_IDX])

    if len(face) >= 1:
        cx = float(np.mean([p[0] for p in face]))
        cy = float(np.mean([p[1] for p in face]))
        if len(face) >= 2:
            dists = [
                np.hypot(face[i][0] - face[j][0], face[i][1] - face[j][1])
                for i in range(len(face))
                for j in range(i + 1, len(face))
            ]
            r = max(20.0, float(np.max(dists)) * 0.9)
        elif len(shoulders) == 2:
            sw = np.hypot(shoulders[0][0] - shoulders[1][0], shoulders[0][1] - shoulders[1][1])
            r = max(25.0, sw * 0.35)
        elif shoulders:
            r = 35.0
        else:
            r = 35.0
        ang = 0.0
        if len(shoulders) == 2:
            ang = np.degrees(
                np.arctan2(shoulders[1][1] - shoulders[0][1], shoulders[1][0] - shoulders[0][0])
            )
        return (cx, cy, r * 1.2, r, ang, "face_kpts")

    if len(shoulders) == 2:
        cx = float(np.mean([p[0] for p in shoulders]))
        cy = float(np.mean([p[1] for p in shoulders]))
        sw = np.hypot(shoulders[0][0] - shoulders[1][0], shoulders[0][1] - shoulders[1][1])
        r = max(30.0, sw * 0.45)
        if len(hips) == 2:
            hx = float(np.mean([p[0] for p in hips]))
            hy = float(np.mean([p[1] for p in hips]))
            dx, dy = cx - hx, cy - hy
            norm = np.hypot(dx, dy) + 1e-6
            cx += dx / norm * r * 0.8
            cy += dy / norm * r * 0.8
            ang = np.degrees(np.arctan2(dy, dx))
        else:
            ang = np.degrees(
                np.arctan2(shoulders[1][1] - shoulders[0][1], shoulders[1][0] - shoulders[0][0])
            )
        return (cx, cy, r, r * 0.9, ang, "shoulders")

    x1, y1, x2, y2 = float(row["x1"]), float(row["y1"]), float(row["x2"]), float(row["y2"])
    if x2 <= x1 or y2 <= y1:
        return None
    h = y2 - y1
    cx = (x1 + x2) / 2
    cy = y1 + 0.12 * h
    r = max(22.0, (x2 - x1) * 0.22)
    ang = 0.0
    if video_key == "cam1":
        # orientacja promieniowa względem środka kadru
        ang = np.degrees(np.arctan2(cy - 760, cx - 1014)) + 90
    return (cx, cy, r, r * 0.85, ang, "bbox")


def apply_ellipse_blur(bgr: np.ndarray, ell: tuple, method: str = "blur"):
    cx, cy, ax, ay, ang, _ = ell
    h, w = bgr.shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.ellipse(
        mask,
        (int(cx), int(cy)),
        (int(ax), int(ay)),
        ang,
        0,
        360,
        255,
        -1,
    )
    if method == "pixel":
        ys, xs = np.where(mask > 0)
        if len(xs) == 0:
            return bgr
        x1, x2 = xs.min(), xs.max()
        y1, y2 = ys.min(), ys.max()
        roi = bgr[y1 : y2 + 1, x1 : x2 + 1]
        small = cv2.resize(roi, (max(1, (x2 - x1) // 12), max(1, (y2 - y1) // 12)))
        pix = cv2.resize(small, (x2 - x1 + 1, y2 - y1 + 1), interpolation=cv2.INTER_NEAREST)
        out = bgr.copy()
        out[y1 : y2 + 1, x1 : x2 + 1] = pix
        return out
    blurred = cv2.GaussianBlur(bgr, (0, 0), sigmaX=25, sigmaY=25)
    out = bgr.copy()
    out[mask > 0] = blurred[mask > 0]
    return out


def run_video(
    video_key: str,
    kp_path: Path,
    method: str = "blur",
    hold_frames: int = 8,
    max_frames: int | None = None,
):
    kps = load_keypoints_csv(kp_path)
    reader = VideoReader(SCRIPT_DIR / VIDEO_FILES[video_key])
    out_path = RESULTS / "videos" / f"{video_key}_anon_{kp_path.stem}.mp4"
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_path), fourcc, reader.fps, (reader.w, reader.h))

    last_mask: dict[int, tuple] = {}
    last_seen: dict[int, int] = {}
    rule_counts = defaultdict(int)
    total_persons = 0

    for frame_idx, frame in reader.iter_frames(max_frames=max_frames):
        out = frame.copy()
        rows = kps.get(frame_idx, [])
        for row in rows:
            tid = int(row["track_id"])
            ell = head_ellipse(row, video_key)
            if ell is not None:
                last_mask[tid] = ell
                last_seen[tid] = frame_idx
                rule_counts[ell[5]] += 1
                total_persons += 1
                out = apply_ellipse_blur(out, ell, method=method)
            elif tid in last_mask and frame_idx - last_seen[tid] <= hold_frames:
                out = apply_ellipse_blur(out, last_mask[tid], method=method)
        writer.write(out)

    reader.release()
    writer.release()

    stats = {
        "video": video_key,
        "keypoints": str(kp_path.name),
        "person_instances": total_persons,
        "rules": dict(rule_counts),
        "output": str(out_path.name),
    }
    sp = RESULTS / "stats" / f"anon_{video_key}_{kp_path.stem}.json"
    with open(sp, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)
    print(f"Anon {video_key}: {stats}")
    return stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", choices=["cam0", "cam1", "panorama", "all"], default="all")
    ap.add_argument("--method", choices=["blur", "pixel"], default="blur")
    ap.add_argument("--max-frames", type=int, default=None)
    args = ap.parse_args()
    videos = ["cam0", "cam1", "panorama"] if args.video == "all" else [args.video]
    for vk in videos:
        for backend in ("yolo", "mediapipe"):
            kp = RESULTS / "keypoints" / f"{vk}_{backend}_proc.csv"
            if kp.exists():
                run_video(vk, kp, method=args.method, max_frames=args.max_frames)


if __name__ == "__main__":
    main()
