# -*- coding: utf-8 -*-
"""Wspólne stałe i parsowanie szkieletów (toy, YOLO/MediaPipe CSV)."""

from __future__ import annotations

import csv
import io
import re
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
TASK_INFO = SCRIPT_DIR / "task_info"

TOY_JOINTS = [
    "pelvis",
    "left_shoulder",
    "left_elbow",
    "left_wrist",
    "right_shoulder",
    "right_elbow",
    "right_wrist",
]

COCO17_NAMES = [
    "nose",
    "left_eye",
    "right_eye",
    "left_ear",
    "right_ear",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
]

# Klucze w plikach YOLO (wielkie litery, podkreślenia).
YOLO_LANDMARK_TO_IDX = {n.upper().replace("-", "_"): i for i, n in enumerate(COCO17_NAMES)}
YOLO_LANDMARK_TO_IDX.update(
    {
        "NOSE": 0,
        "LEFT_EYE": 1,
        "RIGHT_EYE": 2,
        "LEFT_EAR": 3,
        "RIGHT_EAR": 4,
        "LEFT_SHOULDER": 5,
        "RIGHT_SHOULDER": 6,
        "LEFT_ELBOW": 7,
        "RIGHT_ELBOW": 8,
        "LEFT_WRIST": 9,
        "RIGHT_WRIST": 10,
        "LEFT_HIP": 11,
        "RIGHT_HIP": 12,
        "LEFT_KNEE": 13,
        "RIGHT_KNEE": 14,
        "LEFT_ANKLE": 15,
        "RIGHT_ANKLE": 16,
    }
)


def concat_split_zip(prefix: str, folder: Path | None = None) -> bytes:
    folder = folder or TASK_INFO
    parts = sorted(folder.glob(f"{prefix}.zip.*"))
    if not parts:
        raise FileNotFoundError(f"Brak części archiwum {prefix} w {folder}")
    return b"".join(p.read_bytes() for p in parts)


def open_concat_zip(prefix: str, folder: Path | None = None) -> zipfile.ZipFile:
    return zipfile.ZipFile(io.BytesIO(concat_split_zip(prefix, folder)))


def parse_toy_skeleton_csv(text: str) -> np.ndarray:
    """Zwraca [T, V, 2] dla 7 stawów."""
    rows = []
    for line in text.splitlines():
        if not line.strip() or line.startswith("x,y") or ",,," in line[:20]:
            continue
        vals = [float(v) for v in line.split(",") if v.strip()]
        if len(vals) < 14:
            continue
        pts = np.array(vals[:14], dtype=np.float32).reshape(7, 2)
        rows.append(pts)
    if not rows:
        raise ValueError("Pusty plik szkieletu toy")
    return np.stack(rows, axis=0)


def load_toy_split(split: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """split: 'train' | 'test'. Zwraca data [N,C,T,V], labels [N], person_ids [N] (indeks sekwencji)."""
    z = open_concat_zip(split)
    act_to_label = {"act_01": 0, "act_02": 1, "act_03": 2}
    seqs: list[np.ndarray] = []
    labels: list[int] = []
    ids: list[int] = []
    sid = 0
    for name in sorted(z.namelist()):
        if not name.endswith(".csv") or "/skeleton/" not in name:
            continue
        act = name.split("/")[2]
        if act not in act_to_label:
            continue
        sk = parse_toy_skeleton_csv(z.read(name).decode("utf-8", errors="replace"))
        seqs.append(sk)
        labels.append(act_to_label[act])
        ids.append(sid)
        sid += 1
    data = np.stack([s.transpose(2, 0, 1) for s in seqs], axis=0)  # N,C,T,V
    return data.astype(np.float32), np.array(labels, dtype=np.int64), np.array(ids, dtype=np.int64)


def parse_yolo_pose_csv(text: str) -> np.ndarray:
    """Zwraca [T, 17, 3] (x,y,z); brakujące klatki wypełniane interpolacją."""
    per_frame: dict[int, np.ndarray] = defaultdict(lambda: np.zeros((17, 3), dtype=np.float32))
    reader = csv.DictReader(io.StringIO(text))
    for row in reader:
        fn = int(row["frame_number"])
        lm = row["landmark"].strip().upper()
        if lm not in YOLO_LANDMARK_TO_IDX:
            continue
        j = YOLO_LANDMARK_TO_IDX[lm]
        per_frame[fn][j, 0] = float(row["x"])
        per_frame[fn][j, 1] = float(row["y"])
        per_frame[fn][j, 2] = float(row.get("z") or 0.0)
    if not per_frame:
        raise ValueError("Pusty CSV pozy YOLO")
    frames = sorted(per_frame.keys())
    T = frames[-1]
    out = np.zeros((T, 17, 3), dtype=np.float32)
    for f in frames:
        out[f - 1] = per_frame[f]
    return out


def parse_yolo_label_csv(text: str) -> list[tuple[int, int, int, str]]:
    """
    Segmenty (start_frame, end_frame, class_id, action_code).
    Ramki 1-based w pliku; end włącznie.
    """
    segs: list[tuple[int, int, int, str]] = []
    prev_action: str | None = None
    start: int | None = None
    for line in text.splitlines():
        if not line.strip():
            continue
        frame_s, _bg, action = line.split(",")[:3]
        frame = int(frame_s)
        if action == "-001":
            if prev_action is not None and prev_action != "-001" and start is not None:
                cls = int(prev_action) - 1
                segs.append((start, frame - 1, cls, prev_action))
            prev_action = None
            start = None
            continue
        if action != prev_action:
            if prev_action is not None and prev_action != "-001" and start is not None:
                cls = int(prev_action) - 1
                segs.append((start, frame - 1, cls, prev_action))
            start = frame
            prev_action = action
    if prev_action is not None and prev_action != "-001" and start is not None:
        cls = int(prev_action) - 1
        segs.append((start, int(frame_s), cls, prev_action))
    return segs


def person_id_from_stem(stem: str) -> int:
    m = re.match(r"(\d+)", stem)
    return int(m.group(1)) if m else hash(stem) % 10000


def normalize_skeleton(seq: np.ndarray, layout: str = "coco17") -> np.ndarray:
    """seq: [T,V,2] lub [T,V,3]. Centrum w środku bioder, skala = dystans bark–biodro."""
    xy = seq[..., :2].copy()
    if layout == "coco17":
        lhip, rhip = 11, 12
        lsho, rsho = 5, 6
    elif layout == "toy7":
        center = xy[:, 0:1, :]
        shoulder = 0.5 * (xy[:, 1:2, :] + xy[:, 4:5, :])
        scale = np.linalg.norm(shoulder - center, axis=-1, keepdims=True)
        scale = np.maximum(scale, 1e-3)
        xy = (xy - center) / scale
        return xy
    else:
        raise ValueError(layout)
    center = 0.5 * (xy[:, lhip : lhip + 1, :] + xy[:, rhip : rhip + 1, :])
    shoulder = 0.5 * (xy[:, lsho : lsho + 1, :] + xy[:, rsho : rsho + 1, :])
    scale = np.linalg.norm(shoulder - center, axis=-1, keepdims=True)
    scale = np.maximum(scale, 1e-3)
    xy = (xy - center) / scale
    return xy


def resample_sequence(seq: np.ndarray, target_t: int) -> np.ndarray:
    """seq [T,V,C] -> [target_t,V,C] liniowo w czasie."""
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


def load_yolo_archive(target_t: int = 64) -> dict[str, np.ndarray]:
    z = zipfile.ZipFile(TASK_INFO / "yolo_data_csv.zip")
    seg_data: list[np.ndarray] = []
    seg_labels: list[int] = []
    seg_person: list[int] = []
    full_data: list[np.ndarray] = []
    full_frame_labels: list[np.ndarray] = []
    full_person: list[int] = []

    pose_names = [n for n in z.namelist() if n.startswith("yolo_pose_csv/") and n.endswith(".csv")]
    for pose_path in sorted(pose_names):
        stem = Path(pose_path).stem
        pid = person_id_from_stem(stem)
        label_path = f"label/{stem}.csv"
        if label_path not in z.namelist():
            continue
        pose = parse_yolo_pose_csv(z.read(pose_path).decode("utf-8", errors="replace"))
        xy = normalize_skeleton(pose, "coco17")
        full = xy.transpose(2, 0, 1)  # C,T,V
        full_data.append(full)

        frame_lbl = np.full(pose.shape[0], -1, dtype=np.int64)
        for start, end, cls, _code in parse_yolo_label_csv(
            z.read(label_path).decode("utf-8", errors="replace")
        ):
            frame_lbl[start - 1 : end] = cls
        full_frame_labels.append(frame_lbl)
        full_person.append(pid)

        for start, end, cls, _code in parse_yolo_label_csv(
            z.read(label_path).decode("utf-8", errors="replace")
        ):
            if end < start:
                continue
            clip = pose[start - 1 : end, :, :2]
            if clip.shape[0] < 2:
                continue
            clip = normalize_skeleton(clip, "coco17")
            clip = resample_sequence(clip, target_t)
            seg_data.append(clip.transpose(2, 0, 1))
            seg_labels.append(cls)
            seg_person.append(pid)

    return {
        "seg_x": np.stack(seg_data).astype(np.float32),
        "seg_y": np.array(seg_labels, dtype=np.int64),
        "seg_person": np.array(seg_person, dtype=np.int64),
        "full_x_list": full_data,
        "full_y_labels_list": full_frame_labels,
        "full_person": np.array(full_person, dtype=np.int64),
        "num_classes": np.array([16], dtype=np.int64),
    }