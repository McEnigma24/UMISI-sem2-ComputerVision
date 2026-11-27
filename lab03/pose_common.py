# -*- coding: utf-8 -*-

from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator, Literal

import cv2
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent

VIDEO_FILES = {
    "cam0": "cam0_short.avi",
    "cam1": "cam1_short.avi",
    "panorama": "panorama_short.avi",
}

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

COCO_SKELETON = [
    (0, 1),
    (0, 2),
    (1, 3),
    (2, 4),
    (5, 6),
    (5, 7),
    (7, 9),
    (6, 8),
    (8, 10),
    (5, 11),
    (6, 12),
    (11, 12),
    (11, 13),
    (13, 15),
    (12, 14),
    (14, 16),
]

BLAZE33_NAMES = [
    "nose",
    "left_eye_inner",
    "left_eye",
    "left_eye_outer",
    "right_eye_inner",
    "right_eye",
    "right_eye_outer",
    "left_ear",
    "right_ear",
    "mouth_left",
    "mouth_right",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_pinky",
    "right_pinky",
    "left_index",
    "right_index",
    "left_thumb",
    "right_thumb",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
    "left_heel",
    "right_heel",
    "left_foot_index",
    "right_foot_index",
]

# COCO17 index -> BlazePose33 index (or list for average)
BLAZE_TO_COCO = {
    0: [0],
    1: [2],
    2: [5],
    3: [7],
    4: [8],
    5: [11],
    6: [12],
    7: [13],
    8: [14],
    9: [15],
    10: [16],
    11: [23],
    12: [24],
    13: [25],
    14: [26],
    15: [27],
    16: [28],
}


@dataclass
class Person:
    kpts: np.ndarray  # Nx3 x,y,conf
    bbox: tuple[float, float, float, float]
    score: float
    track_id: int = -1
    layout: str = "coco17"


def blaze33_to_coco17(kpts33: np.ndarray) -> np.ndarray:
    out = np.zeros((17, 3), dtype=np.float32)
    for ci, bi_list in BLAZE_TO_COCO.items():
        pts = kpts33[bi_list]
        out[ci, 0] = np.mean(pts[:, 0])
        out[ci, 1] = np.mean(pts[:, 1])
        out[ci, 2] = np.mean(pts[:, 2])
    return out


def bbox_from_kpts(kpts: np.ndarray, margin: float = 0.05) -> tuple[float, float, float, float]:
    vis = kpts[kpts[:, 2] > 0.1]
    if len(vis) == 0:
        return (0.0, 0.0, 0.0, 0.0)
    xs, ys = vis[:, 0], vis[:, 1]
    x1, x2 = float(xs.min()), float(xs.max())
    y1, y2 = float(ys.min()), float(ys.max())
    w, h = x2 - x1, y2 - y1
    x1 -= margin * w
    x2 += margin * w
    y1 -= margin * h
    y2 += margin * h
    return (x1, y1, x2, y2)


def iou_box(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    return inter / (area_a + area_b - inter + 1e-6)


def nms_persons(persons: list[Person], iou_thr: float = 0.45) -> list[Person]:
    if not persons:
        return []
    persons = sorted(persons, key=lambda p: p.score, reverse=True)
    kept: list[Person] = []
    for p in persons:
        dup = False
        for k in kept:
            if iou_box(p.bbox, k.bbox) >= iou_thr:
                n_p = int(np.sum(p.kpts[:, 2] >= 0.5))
                n_k = int(np.sum(k.kpts[:, 2] >= 0.5))
                if n_p > n_k:
                    k.kpts, k.bbox, k.score = p.kpts, p.bbox, p.score
                dup = True
                break
        if not dup:
            kept.append(p)
    return kept


@dataclass
class TrackState:
    track_id: int
    bbox: tuple[float, float, float, float]
    kpts: np.ndarray
    age: int = 0


class SimpleTracker:
    def __init__(self, max_age: int = 15, iou_thr: float = 0.25):
        self.max_age = max_age
        self.iou_thr = iou_thr
        self._tracks: list[TrackState] = []
        self._next_id = 1

    def update(self, persons: list[Person]) -> list[Person]:
        for t in self._tracks:
            t.age += 1
        matched_t = set()
        matched_p = set()
        pairs: list[tuple[float, int, int]] = []
        for ti, tr in enumerate(self._tracks):
            tcx = (tr.bbox[0] + tr.bbox[2]) / 2
            tcy = (tr.bbox[1] + tr.bbox[3]) / 2
            for pi, p in enumerate(persons):
                iou = iou_box(tr.bbox, p.bbox)
                pcx = (p.bbox[0] + p.bbox[2]) / 2
                pcy = (p.bbox[1] + p.bbox[3]) / 2
                dist = math.hypot(tcx - pcx, tcy - pcy)
                score = iou - dist * 0.001
                if iou >= self.iou_thr or (iou > 0.1 and dist < 80):
                    pairs.append((score, ti, pi))
        pairs.sort(reverse=True)
        for _, ti, pi in pairs:
            if ti in matched_t or pi in matched_p:
                continue
            matched_t.add(ti)
            matched_p.add(pi)
            tr = self._tracks[ti]
            p = persons[pi]
            tr.bbox = p.bbox
            tr.kpts = p.kpts
            tr.age = 0
            p.track_id = tr.track_id
        for pi, p in enumerate(persons):
            if pi not in matched_p:
                tid = self._next_id
                self._next_id += 1
                p.track_id = tid
                self._tracks.append(
                    TrackState(track_id=tid, bbox=p.bbox, kpts=p.kpts.copy(), age=0)
                )
        self._tracks = [t for t in self._tracks if t.age <= self.max_age]
        for p in persons:
            if p.track_id < 0:
                p.track_id = 0
        return persons


class VideoReader:
    def __init__(self, path: Path):
        self.path = path
        self.cap = cv2.VideoCapture(str(path))
        if not self.cap.isOpened():
            raise RuntimeError(f"Nie można otworzyć {path}")
        self.fps = float(self.cap.get(cv2.CAP_PROP_FPS) or 15.0)
        self.w = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.h = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.n_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))

    def iter_frames(
        self, stride: int = 1, max_frames: int | None = None
    ) -> Iterator[tuple[int, np.ndarray]]:
        idx = 0
        out = 0
        while True:
            ok, frame = self.cap.read()
            if not ok:
                break
            if idx % stride == 0:
                yield idx, frame
                out += 1
                if max_frames is not None and out >= max_frames:
                    break
            idx += 1

    def release(self):
        self.cap.release()


def display_scale(video_key: str, w: int) -> float:
    if video_key == "panorama":
        target = 2028
    else:
        target = 1280
    return min(1.0, target / w)


def open_video_writer(path: Path, fps: float, w: int, h: int) -> cv2.VideoWriter:
    path.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    return cv2.VideoWriter(str(path), fourcc, fps, (w, h))


class YoloPose:
    def __init__(self, size: str = "m", conf: float = 0.25, imgsz: int = 640):
        from ultralytics import YOLO

        model_path = SCRIPT_DIR / "models" / "yolo" / f"yolo26{size}-pose.pt"
        self.model = YOLO(str(model_path))
        self.conf = conf
        self.imgsz = imgsz

    def detect(self, bgr: np.ndarray) -> list[Person]:
        res = self.model.predict(
            bgr, conf=self.conf, imgsz=self.imgsz, verbose=False, device=0
        )[0]
        persons: list[Person] = []
        if res.keypoints is None or res.boxes is None:
            return persons
        kpts_all = res.keypoints.data.cpu().numpy()
        boxes = res.boxes.xyxy.cpu().numpy()
        confs = res.boxes.conf.cpu().numpy()
        for i in range(len(boxes)):
            k = kpts_all[i][:, :3].astype(np.float32)
            x1, y1, x2, y2 = boxes[i]
            persons.append(
                Person(
                    kpts=k,
                    bbox=(float(x1), float(y1), float(x2), float(y2)),
                    score=float(confs[i]),
                    layout="coco17",
                )
            )
        return persons


class MediaPipePose:
    def __init__(self, variant: str = "heavy", num_poses: int = 6):
        import mediapipe as mp
        from mediapipe.tasks import python
        from mediapipe.tasks.python import vision

        name = f"pose_landmarker_{variant}.task"
        model_path = SCRIPT_DIR / "models" / "mediapipe" / name
        opts = vision.PoseLandmarkerOptions(
            base_options=python.BaseOptions(model_asset_path=str(model_path)),
            running_mode=vision.RunningMode.IMAGE,
            num_poses=num_poses,
            min_pose_detection_confidence=0.4,
            min_pose_presence_confidence=0.4,
            min_tracking_confidence=0.4,
        )
        self._detector = vision.PoseLandmarker.create_from_options(opts)
        self._mp_image = mp.Image
        self._format = mp.ImageFormat.SRGB
        self.variant = variant

    def detect(self, bgr: np.ndarray, layout: str = "coco17") -> list[Person]:
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        h, w = bgr.shape[:2]
        mp_img = self._mp_image(image_format=self._format, data=rgb)
        result = self._detector.detect(mp_img)
        persons: list[Person] = []
        if not result.pose_landmarks:
            return persons
        for lm_list in result.pose_landmarks:
            k33 = np.zeros((33, 3), dtype=np.float32)
            for i, lm in enumerate(lm_list):
                k33[i, 0] = lm.x * w
                k33[i, 1] = lm.y * h
                k33[i, 2] = float(lm.visibility)
            if layout == "blaze33":
                k = k33
                lay = "blaze33"
            else:
                k = blaze33_to_coco17(k33)
                lay = "coco17"
            bbox = bbox_from_kpts(k)
            sc = float(np.mean(k[k[:, 2] > 0.2, 2])) if np.any(k[:, 2] > 0.2) else 0.0
            persons.append(Person(kpts=k, bbox=bbox, score=sc, layout=lay))
        return persons


def estimate_fisheye_circle(bgr: np.ndarray) -> tuple[tuple[float, float], float]:
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    mask = gray > 25
    ys, xs = np.where(mask)
    if len(xs) < 100:
        h, w = bgr.shape[:2]
        return ((w / 2, h / 2), min(w, h) * 0.22)
    cx = float(np.median(xs))
    cy = float(np.median(ys))
    dist = np.sqrt((xs - cx) ** 2 + (ys - cy) ** 2)
    r = float(np.percentile(dist, 92))
    return ((cx, cy), r)


def point_in_sector(
    x: float, y: float, center: tuple[float, float], sector_idx: int, n_sectors: int = 8
) -> bool:
    cx, cy = center
    ang = math.degrees(math.atan2(y - cy, x - cx))
    if ang < 0:
        ang += 360.0
    sector = int((ang + 360.0 / n_sectors / 2) % 360 // (360.0 / n_sectors))
    return sector == sector_idx


def transform_kpts_affine(kpts: np.ndarray, M: np.ndarray) -> np.ndarray:
    out = kpts.copy()
    for i in range(len(out)):
        x, y = out[i, 0], out[i, 1]
        nx = M[0, 0] * x + M[0, 1] * y + M[0, 2]
        ny = M[1, 0] * x + M[1, 1] * y + M[1, 2]
        out[i, 0], out[i, 1] = nx, ny
    return out


def transform_bbox_affine(bbox, M: np.ndarray) -> tuple[float, float, float, float]:
    x1, y1, x2, y2 = bbox
    corners = [(x1, y1), (x2, y1), (x2, y2), (x1, y2)]
    xs, ys = [], []
    for x, y in corners:
        nx = M[0, 0] * x + M[0, 1] * y + M[0, 2]
        ny = M[1, 0] * x + M[1, 1] * y + M[1, 2]
        xs.append(nx)
        ys.append(ny)
    return (min(xs), min(ys), max(xs), max(ys))


class FisheyeSectors:
    def __init__(self, center: tuple[float, float], radius: float, n_sectors: int = 8):
        self.center = center
        self.radius = radius
        self.n_sectors = n_sectors

    @classmethod
    def from_frame(cls, bgr: np.ndarray) -> FisheyeSectors:
        c, r = estimate_fisheye_circle(bgr)
        return cls(c, r)

    def detect(self, bgr: np.ndarray, detector) -> list[Person]:
        h, w = bgr.shape[:2]
        cx, cy = self.center
        all_p: list[Person] = []
        for sector in range(self.n_sectors):
            angle = sector * (360.0 / self.n_sectors)
            M = cv2.getRotationMatrix2D(self.center, angle, 1.0)
            rot = cv2.warpAffine(bgr, M, (w, h))
            x1 = int(max(0, cx - self.radius))
            y1 = int(cy)
            x2 = int(min(w, cx + self.radius))
            y2 = int(min(h, cy + self.radius))
            patch = rot[y1:y2, x1:x2]
            if patch.size == 0:
                continue
            Minv = cv2.invertAffineTransform(M)
            for p in detector.detect(patch):
                px = (p.bbox[0] + p.bbox[2]) / 2 + x1
                py = (p.bbox[1] + p.bbox[3]) / 2 + y1
                ox = Minv[0, 0] * px + Minv[0, 1] * py + Minv[0, 2]
                oy = Minv[1, 0] * px + Minv[1, 1] * py + Minv[1, 2]
                if not point_in_sector(ox, oy, self.center, sector, self.n_sectors):
                    continue
                kpts = p.kpts.copy()
                kpts[:, 0] += x1
                kpts[:, 1] += y1
                kpts = transform_kpts_affine(kpts, Minv)
                bbox = transform_bbox_affine(
                    (
                        p.bbox[0] + x1,
                        p.bbox[1] + y1,
                        p.bbox[2] + x1,
                        p.bbox[3] + y1,
                    ),
                    Minv,
                )
                all_p.append(Person(kpts=kpts, bbox=bbox, score=p.score, layout=p.layout))
        return nms_persons(all_p)


def wrap_panorama(bgr: np.ndarray, frac: float = 0.1) -> tuple[np.ndarray, int]:
    h, w = bgr.shape[:2]
    pad = int(w * frac)
    left = bgr[:, -pad:]
    right = bgr[:, :pad]
    return np.hstack([left, bgr, right]), pad


def unwrap_x(x: float, pad: int, w: int) -> float:
    x = x - pad
    while x < 0:
        x += w
    while x >= w:
        x -= w
    return x


class PanoramaTiles:
    def __init__(self, tile_w: int = 1400, overlap: float = 0.25):
        self.tile_w = tile_w
        self.overlap = overlap

    def detect(self, bgr: np.ndarray, detector) -> list[Person]:
        wrapped, pad = wrap_panorama(bgr)
        h, w_wrap = wrapped.shape[:2]
        w_orig = bgr.shape[1]
        step = int(self.tile_w * (1.0 - self.overlap))
        xs = list(range(0, max(1, w_wrap - self.tile_w), step))
        if not xs or xs[-1] + self.tile_w < w_wrap:
            xs.append(max(0, w_wrap - self.tile_w))
        all_p: list[Person] = []
        for x0 in xs:
            patch = wrapped[:, x0 : x0 + self.tile_w]
            for p in detector.detect(patch):
                k = p.kpts.copy()
                k[:, 0] = [unwrap_x(v, pad, w_orig) for v in k[:, 0] + x0]
                k[:, 1] = k[:, 1]
                bx1, by1, bx2, by2 = p.bbox
                bx1 = unwrap_x(bx1 + x0, pad, w_orig)
                bx2 = unwrap_x(bx2 + x0, pad, w_orig)
                if bx2 < bx1:
                    bx1, bx2 = bx2, bx1
                all_p.append(
                    Person(
                        kpts=k,
                        bbox=(bx1, by1, bx2, by2),
                        score=p.score,
                        layout=p.layout,
                    )
                )
        return nms_persons(all_p, iou_thr=0.35)


def detect_frame(
    bgr: np.ndarray,
    video_key: str,
    mode: Literal["raw", "proc"],
    detector,
    fisheye: FisheyeSectors | None = None,
    panorama: PanoramaTiles | None = None,
) -> list[Person]:
    if mode == "raw":
        return detector.detect(bgr)
    if video_key == "cam1":
        if fisheye is None:
            fisheye = FisheyeSectors.from_frame(bgr)
        return fisheye.detect(bgr, detector)
    if video_key == "panorama":
        if panorama is None:
            panorama = PanoramaTiles()
        return panorama.detect(bgr, detector)
    return detector.detect(bgr)


def kpt_names_for_layout(layout: str) -> list[str]:
    return BLAZE33_NAMES if layout == "blaze33" else COCO17_NAMES


def save_csv(path: Path, rows: list[dict], fieldnames: list[str]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def build_csv_rows(
    frame_idx: int,
    time_s: float,
    persons: list[Person],
) -> tuple[list[dict], list[str]]:
    rows: list[dict] = []
    for p in persons:
        names = kpt_names_for_layout(p.layout)
        row = {
            "frame": frame_idx,
            "time_s": round(time_s, 4),
            "track_id": p.track_id,
            "score": round(p.score, 4),
            "x1": round(p.bbox[0], 2),
            "y1": round(p.bbox[1], 2),
            "x2": round(p.bbox[2], 2),
            "y2": round(p.bbox[3], 2),
            "layout": p.layout,
        }
        for i, nm in enumerate(names):
            row[f"{nm}_x"] = round(float(p.kpts[i, 0]), 2)
            row[f"{nm}_y"] = round(float(p.kpts[i, 1]), 2)
            row[f"{nm}_c"] = round(float(p.kpts[i, 2]), 4)
        rows.append(row)
    if not rows:
        return rows, []
    return rows, list(rows[0].keys())


def save_keypoints_csv(path: Path, all_rows: list[dict]):
    if not all_rows:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("frame,time_s,track_id,score\n", encoding="utf-8")
        return
    fields = list(all_rows[0].keys())
    save_csv(path, all_rows, fields)


def export_json_from_csv(
    csv_path: Path,
    json_path: Path,
    video_key: str,
    model_name: str,
    mode: str,
    fps: float,
    image_size: tuple[int, int],
    layout: str = "coco17",
):
    w, h = image_size
    names = kpt_names_for_layout(layout)
    n_kpt = len(names)
    frames_data: list[dict] = []
    by_frame: dict[int, list[dict]] = defaultdict(list)
    with open(csv_path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            fr = int(row["frame"])
            pose = []
            scores = []
            for nm in names:
                pose.extend([float(row[f"{nm}_x"]) / w, float(row[f"{nm}_y"]) / h])
                scores.append(float(row.get(f"{nm}_c", 0)))
            by_frame[fr].append(
                {
                    "track_id": int(row["track_id"]),
                    "pose": pose,
                    "score": scores,
                }
            )
    for fr in sorted(by_frame.keys()):
        frames_data.append({"frame_index": fr, "skeleton": by_frame[fr]})
    save_keypoints_json(
        json_path, video_key, model_name, mode, fps, image_size, layout, frames_data
    )


def save_keypoints_json(
    path: Path,
    video_key: str,
    model_name: str,
    mode: str,
    fps: float,
    image_size: tuple[int, int],
    layout: str,
    frames_data: list[dict],
):
    w, h = image_size
    payload = {
        "video": video_key,
        "model": model_name,
        "mode": mode,
        "fps": fps,
        "image_size": [w, h],
        "layout": layout,
        "data": frames_data,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def persons_to_json_frame(
    frame_idx: int, persons: list[Person], w: int, h: int
) -> dict:
    skels = []
    for p in persons:
        pose = []
        scores = []
        for i in range(p.kpts.shape[0]):
            pose.extend([float(p.kpts[i, 0] / w), float(p.kpts[i, 1] / h)])
            scores.append(float(p.kpts[i, 2]))
        skels.append({"track_id": p.track_id, "pose": pose, "score": scores})
    return {"frame_index": frame_idx, "skeleton": skels}


def draw_persons(
    bgr: np.ndarray,
    persons: list[Person],
    colors: dict[int, tuple[int, int, int]] | None = None,
) -> np.ndarray:
    out = bgr.copy()
    if colors is None:
        colors = {}
    skel = COCO_SKELETON
    for p in persons:
        tid = p.track_id
        if tid not in colors:
            colors[tid] = (
                int(37 * (tid * 3) % 255),
                int(97 * (tid * 5) % 255),
                int(173 * (tid * 7) % 255),
            )
        col = colors[tid]
        k = p.kpts
        if p.layout == "blaze33":
            # uproszczone połączenia barki-łokcie-nadgarstki-biodra
            pairs = [
                (11, 13),
                (13, 15),
                (12, 14),
                (14, 16),
                (11, 12),
                (11, 23),
                (12, 24),
                (23, 24),
                (23, 25),
                (25, 27),
                (24, 26),
                (26, 28),
            ]
        else:
            pairs = skel
        for a, b in pairs:
            if a >= len(k) or b >= len(k):
                continue
            if k[a, 2] < 0.3 or k[b, 2] < 0.3:
                continue
            cv2.line(
                out,
                (int(k[a, 0]), int(k[a, 1])),
                (int(k[b, 0]), int(k[b, 1])),
                col,
                2,
                cv2.LINE_AA,
            )
        for i in range(len(k)):
            if k[i, 2] < 0.3:
                continue
            cv2.circle(out, (int(k[i, 0]), int(k[i, 1])), 3, col, -1, cv2.LINE_AA)
        x1, y1, x2, y2 = map(int, p.bbox)
        cv2.rectangle(out, (x1, y1), (x2, y2), col, 1)
        cv2.putText(
            out,
            f"id{tid}",
            (x1, max(0, y1 - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            col,
            1,
            cv2.LINE_AA,
        )
    return out


def make_detector(
    backend: str,
    yolo_size: str = "m",
    mp_variant: str = "heavy",
    imgsz: int = 640,
    mp_layout: str = "coco17",
):
    if backend == "yolo":
        return YoloPose(size=yolo_size, imgsz=imgsz)
    if backend == "mediapipe":
        det = MediaPipePose(variant=mp_variant)
        det._layout = mp_layout

        class Wrapper:
            def detect(self, bgr):
                return det.detect(bgr, layout=mp_layout)

        return Wrapper()
    raise ValueError(backend)


def imgsz_for_run(video_key: str, mode: str, backend: str) -> int:
    if backend == "mediapipe":
        return 640
    if video_key == "panorama":
        return 1280 if mode == "proc" else 960
    if mode == "proc":
        return 1280
    return 640
