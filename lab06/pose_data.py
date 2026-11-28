# -*- coding: utf-8 -*-
"""Parsowanie szkieletów i etykiet z RB_students_CV_2026.zip."""

from __future__ import annotations

import csv
import io
import re
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
RB_ZIP = SCRIPT_DIR / "task_info" / "RB_students_CV_2026.zip"
LABEL_PREFIX = "RB_students_CV_2026/label_yolo_csv/label/"
POSE_PREFIX = "RB_students_CV_2026/label_yolo_csv/yolo_pose_csv/"

COCO17_NAMES = [
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle",
]

YOLO_LANDMARK_TO_IDX = {
    "NOSE": 0, "LEFT_EYE": 1, "RIGHT_EYE": 2, "LEFT_EAR": 3, "RIGHT_EAR": 4,
    "LEFT_SHOULDER": 5, "RIGHT_SHOULDER": 6, "LEFT_ELBOW": 7, "RIGHT_ELBOW": 8,
    "LEFT_WRIST": 9, "RIGHT_WRIST": 10, "LEFT_HIP": 11, "RIGHT_HIP": 12,
    "LEFT_KNEE": 13, "RIGHT_KNEE": 14, "LEFT_ANKLE": 15, "RIGHT_ANKLE": 16,
}


def parse_yolo_pose_csv(text: str) -> np.ndarray:
    per_frame: dict[int, np.ndarray] = defaultdict(lambda: np.zeros((17, 3), dtype=np.float32))
    reader = csv.DictReader(io.StringIO(text))
    for row in reader:
        lm = row["landmark"].strip().upper()
        if lm not in YOLO_LANDMARK_TO_IDX:
            continue
        j = YOLO_LANDMARK_TO_IDX[lm]
        fn = int(row["frame_number"])
        per_frame[fn][j, 0] = float(row["x"])
        per_frame[fn][j, 1] = float(row["y"])
        per_frame[fn][j, 2] = float(row.get("z") or 0.0)
    if not per_frame:
        raise ValueError("Pusty CSV pozy")
    frames = sorted(per_frame.keys())
    out = np.zeros((frames[-1], 17, 3), dtype=np.float32)
    for f in frames:
        out[f - 1] = per_frame[f]
    return out


def parse_yolo_label_csv(text: str) -> list[tuple[int, int, int, str]]:
    segs: list[tuple[int, int, int, str]] = []
    prev_action: str | None = None
    start: int | None = None
    last_frame = 0
    for line in text.splitlines():
        if not line.strip():
            continue
        frame_s, _bg, action = line.split(",")[:3]
        frame = int(frame_s)
        last_frame = frame
        if action == "-001":
            if prev_action and prev_action != "-001" and start is not None:
                segs.append((start, frame - 1, int(prev_action) - 1, prev_action))
            prev_action = None
            start = None
            continue
        if action != prev_action:
            if prev_action and prev_action != "-001" and start is not None:
                segs.append((start, frame - 1, int(prev_action) - 1, prev_action))
            start = frame
            prev_action = action
    if prev_action and prev_action != "-001" and start is not None:
        segs.append((start, last_frame, int(prev_action) - 1, prev_action))
    return segs


def person_id_from_stem(stem: str) -> int:
    m = re.match(r"(\d+)", stem)
    return int(m.group(1)) if m else hash(stem) % 10000


def normalize_skeleton(seq: np.ndarray) -> np.ndarray:
    xy = seq[..., :2].copy()
    center = 0.5 * (xy[:, 11:12, :] + xy[:, 12:13, :])
    shoulder = 0.5 * (xy[:, 5:6, :] + xy[:, 6:7, :])
    scale = np.linalg.norm(shoulder - center, axis=-1, keepdims=True)
    scale = np.maximum(scale, 1e-3)
    return (xy - center) / scale


def resample_sequence(seq: np.ndarray, target_t: int) -> np.ndarray:
    t, v, c = seq.shape
    if t == target_t:
        return seq
    src = np.linspace(0, t - 1, t)
    dst = np.linspace(0, t - 1, target_t)
    out = np.zeros((target_t, v, c), dtype=np.float32)
    for j in range(v):
        for ch in range(c):
            out[:, j, ch] = np.interp(dst, src, seq[:, j, ch])
    return out


def load_rb_students_archive(target_t: int = 64) -> dict:
    z = zipfile.ZipFile(RB_ZIP)
    pose_names = sorted(
        n for n in z.namelist() if n.startswith(POSE_PREFIX) and n.endswith(".csv")
    )
    seg_x, seg_y, seg_person = [], [], []
    full_x, full_y, full_person, stems = [], [], [], []

    for pose_path in pose_names:
        stem = Path(pose_path).name.replace(".csv", "")
        label_path = f"{LABEL_PREFIX}{stem}.csv"
        if label_path not in z.namelist():
            continue
        pid = person_id_from_stem(stem)
        label_text = z.read(label_path).decode("utf-8", errors="replace")
        pose = parse_yolo_pose_csv(z.read(pose_path).decode("utf-8", errors="replace"))
        xy = normalize_skeleton(pose)
        full_x.append(xy.transpose(2, 0, 1))
        frame_lbl = np.full(pose.shape[0], -1, dtype=np.int64)
        for start, end, cls, _ in parse_yolo_label_csv(label_text):
            frame_lbl[start - 1 : end] = cls
        full_y.append(frame_lbl)
        full_person.append(pid)
        stems.append(stem)

        for start, end, cls, _ in parse_yolo_label_csv(label_text):
            if end < start:
                continue
            clip = pose[start - 1 : end, :, :2]
            if clip.shape[0] < 2:
                continue
            clip = normalize_skeleton(clip)
            clip = resample_sequence(clip, target_t)
            seg_x.append(clip.transpose(2, 0, 1))
            seg_y.append(cls)
            seg_person.append(pid)

    return {
        "seg_x": np.stack(seg_x).astype(np.float32),
        "seg_y": np.array(seg_y, dtype=np.int64),
        "seg_person": np.array(seg_person, dtype=np.int64),
        "full_x_list": full_x,
        "full_y_labels_list": full_y,
        "full_person": np.array(full_person, dtype=np.int64),
        "stems": stems,
        "num_classes": 16,
    }


def read_pose_csv_from_zip(stem: str) -> np.ndarray:
    with zipfile.ZipFile(RB_ZIP) as z:
        path = f"{POSE_PREFIX}{stem}.csv"
        return parse_yolo_pose_csv(z.read(path).decode("utf-8", errors="replace"))