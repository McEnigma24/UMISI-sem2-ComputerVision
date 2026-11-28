#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from pose_data import load_rb_students_archive

OUT = Path(__file__).resolve().parent / "data"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--target-t", type=int, default=64)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    d = load_rb_students_archive(target_t=args.target_t)
    np.savez_compressed(
        OUT / "yolo_segments.npz",
        x=d["seg_x"],
        y=d["seg_y"],
        person=d["seg_person"],
        num_classes=d["num_classes"],
    )
    print(
        f"segments: N={d['seg_x'].shape[0]} shape={d['seg_x'].shape} "
        f"persons={len(np.unique(d['seg_person']))} classes={d['num_classes']}"
    )

    full_dir = OUT / "yolo_full"
    full_dir.mkdir(exist_ok=True)
    meta = []
    for i, (fx, fy, pid, stem) in enumerate(
        zip(d["full_x_list"], d["full_y_labels_list"], d["full_person"], d["stems"])
    ):
        np.save(full_dir / f"{i:03d}_x.npy", fx.astype(np.float32))
        np.save(full_dir / f"{i:03d}_y.npy", fy.astype(np.int64))
        meta.append((i, int(pid), fx.shape[1], stem))
    np.save(full_dir / "meta.npy", np.array(meta, dtype=object))
    print(f"yolo_full: {len(meta)} nagrań")


if __name__ == "__main__":
    main()