# -*- coding: utf-8 -*-
"""Pomocniczy skrypt: siatki miniatur co 30. klatki do ręcznej oceny."""

import argparse
from pathlib import Path

import cv2
import numpy as np

from pose_common import SCRIPT_DIR, VIDEO_FILES, VideoReader

OUT = SCRIPT_DIR / "figures" / "manual_grids"


def grid_for_video(video_key: str, step: int = 30, cols: int = 6):
    path = SCRIPT_DIR / VIDEO_FILES[video_key]
    reader = VideoReader(path)
    thumbs = []
    indices = []
    for idx, frame in reader.iter_frames(stride=step):
        h, w = frame.shape[:2]
        scale = 320 / w
        small = cv2.resize(frame, (320, int(h * scale)))
        thumbs.append(small)
        indices.append(idx)
    reader.release()
    if not thumbs:
        return
    rows_n = int(np.ceil(len(thumbs) / cols))
    cell_h = max(t.shape[0] for t in thumbs)
    canvas = np.zeros((rows_n * (cell_h + 24), cols * 320, 3), dtype=np.uint8)
    for i, (fr, img) in enumerate(zip(indices, thumbs)):
        r, c = i // cols, i % cols
        y0 = r * (cell_h + 24)
        x0 = c * 320
        canvas[y0 : y0 + img.shape[0], x0 : x0 + 320] = img
        cv2.putText(
            canvas,
            f"f{fr}",
            (x0 + 4, y0 + img.shape[0] + 18),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (200, 200, 200),
            1,
        )
    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / f"{video_key}_every{step}.jpg"
    cv2.imwrite(str(out), canvas)
    print(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", type=int, default=30)
    args = ap.parse_args()
    for vk in VIDEO_FILES:
        grid_for_video(vk, step=args.step)


if __name__ == "__main__":
    main()
