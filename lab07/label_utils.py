# -*- coding: utf-8 -*-
"""Wspólne parsowanie etykiet CSV (format RB / lab07)."""

from __future__ import annotations

import csv
import zipfile
from pathlib import Path

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
LABEL_ZIP = SCRIPT_DIR / "label.zip"


def parse_csv_labels(csv_path: str | Path) -> dict[int, int]:
    frame_to_label: dict[int, int] = {}
    with open(csv_path, mode="r", newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        for row in reader:
            if not row or len(row) < 3:
                continue
            frame_str, _, label_str, *_ = row
            frame_str, label_str = frame_str.strip(), label_str.strip()
            if not frame_str.lstrip("-").isdigit():
                continue
            frame_idx = int(frame_str)
            raw = int(label_str)
            frame_to_label[frame_idx] = 0 if raw <= 0 else raw
    return frame_to_label


def load_labels_from_zip() -> dict[str, dict[int, int]]:
    out: dict[str, dict[int, int]] = {}
    with zipfile.ZipFile(LABEL_ZIP) as z:
        for name in z.namelist():
            if not name.endswith(".csv"):
                continue
            stem = Path(name).stem
            text = z.read(name).decode("utf-8", errors="replace")
            frame_to_label: dict[int, int] = {}
            for row in csv.reader(text.splitlines()):
                if not row or len(row) < 3:
                    continue
                fs, _, ls, *_ = row
                if not fs.strip().lstrip("-").isdigit():
                    continue
                fr, raw = int(fs), int(ls)
                frame_to_label[fr] = 0 if raw <= 0 else raw
            out[stem] = frame_to_label
    return out


def labels_array_for_frames(frame_to_label: dict[int, int], frame_nums: list[int]) -> np.ndarray:
    arr = np.zeros(len(frame_nums), dtype=np.int64)
    for i, fn in enumerate(frame_nums):
        arr[i] = frame_to_label.get(fn, 0)
    return arr