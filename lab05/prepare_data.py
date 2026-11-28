#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Przygotowanie data/*.npz z archiwów w task_info/."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from pose_data import load_toy_split, load_yolo_archive

SCRIPT_DIR = Path(__file__).resolve().parent
OUT = SCRIPT_DIR / "data"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--target-t", type=int, default=64)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    for split in ("train", "test"):
        x, y, _ids = load_toy_split(split)
        np.savez_compressed(OUT / f"toy_{split}.npz", x=x, y=y)
        print(f"toy_{split}: x={x.shape} y={y.shape} classes={np.unique(y)}")

    yolo = load_yolo_archive(target_t=args.target_t)
    seg_x = yolo.pop("seg_x")
    seg_y = yolo.pop("seg_y")
    seg_person = yolo.pop("seg_person")
    full_x_list = yolo.pop("full_x_list")
    full_y_labels_list = yolo.pop("full_y_labels_list")
    full_person = yolo.pop("full_person")
    num_classes = int(yolo.pop("num_classes")[0])

    np.savez_compressed(
        OUT / "yolo_segments.npz",
        x=seg_x,
        y=seg_y,
        person=seg_person,
        num_classes=num_classes,
    )
    print(
        f"yolo_segments: x={seg_x.shape} y={seg_y.shape} "
        f"persons={len(np.unique(seg_person))} classes={num_classes}"
    )

    # pełne sekwencje o zmiennej długości — zapis jako osobne pliki .npy
    full_dir = OUT / "yolo_full"
    full_dir.mkdir(exist_ok=True)
    meta = []
    for i, (fx, fl, pid) in enumerate(zip(full_x_list, full_y_labels_list, full_person)):
        np.save(full_dir / f"{i:03d}_x.npy", fx.astype(np.float32))
        np.save(full_dir / f"{i:03d}_y.npy", fl.astype(np.int64))
        meta.append((i, int(pid), fx.shape[1]))
    np.save(full_dir / "meta.npy", np.array(meta, dtype=np.int64))
    print(f"yolo_full: {len(meta)} nagrań -> {full_dir}")


if __name__ == "__main__":
    main()