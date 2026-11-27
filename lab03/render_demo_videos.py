# -*- coding: utf-8 -*-
"""Renderuje wideo z zapisanych keypoints (bez ponownej inferencji)."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from pose_common import (
    COCO17_NAMES,
    Person,
    SCRIPT_DIR,
    VIDEO_FILES,
    VideoReader,
    display_scale,
    draw_persons,
    open_video_writer,
)

RESULTS = SCRIPT_DIR / "results"


def load_frame_persons(csv_path: Path) -> dict[int, list[Person]]:
    by_f: dict[int, list[Person]] = defaultdict(list)
    with open(csv_path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            fr = int(row["frame"])
            k = np.zeros((17, 3), dtype=np.float32)
            for i, nm in enumerate(COCO17_NAMES):
                k[i, 0] = float(row[f"{nm}_x"])
                k[i, 1] = float(row[f"{nm}_y"])
                k[i, 2] = float(row[f"{nm}_c"])
            by_f[fr].append(
                Person(
                    kpts=k,
                    bbox=(
                        float(row["x1"]),
                        float(row["y1"]),
                        float(row["x2"]),
                        float(row["y2"]),
                    ),
                    score=float(row["score"]),
                    track_id=int(row["track_id"]),
                )
            )
    return by_f


def render(video_key: str, tag: str, max_frames: int | None = None):
    csv_path = RESULTS / "keypoints" / f"{tag}.csv"
    if not csv_path.exists():
        print(f"Brak {csv_path}")
        return
    persons = load_frame_persons(csv_path)
    reader = VideoReader(SCRIPT_DIR / VIDEO_FILES[video_key])
    sc = display_scale(video_key, reader.w)
    dw, dh = int(reader.w * sc), int(reader.h * sc)
    out = RESULTS / "videos" / f"{tag}.mp4"
    writer = open_video_writer(out, reader.fps, dw, dh)
    for idx, frame in reader.iter_frames(max_frames=max_frames):
        vis = draw_persons(frame, persons.get(idx, []))
        if sc < 1.0:
            vis = cv2.resize(vis, (dw, dh))
        writer.write(vis)
    reader.release()
    writer.release()
    print(f"Zapisano {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True, help="np. cam0_yolo_proc")
    ap.add_argument("--video", required=True, choices=["cam0", "cam1", "panorama"])
    ap.add_argument("--max-frames", type=int, default=None)
    args = ap.parse_args()
    render(args.video, args.tag, args.max_frames)


if __name__ == "__main__":
    main()
