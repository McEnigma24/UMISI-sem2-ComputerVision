# -*- coding: utf-8 -*-

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np

from pose_common import (
    FisheyeSectors,
    PanoramaTiles,
    Person,
    SimpleTracker,
    VIDEO_FILES,
    blaze33_to_coco17,
    build_csv_rows,
    detect_frame,
    display_scale,
    draw_persons,
    iou_box,
    open_video_writer,
    persons_to_json_frame,
    export_json_from_csv,
    save_keypoints_csv,
    save_keypoints_json,
    imgsz_for_run,
    YoloPose,
    MediaPipePose,
    SCRIPT_DIR,
    VideoReader,
)

RESULTS = SCRIPT_DIR / "results"


def run_one(
    video_key: str,
    backend: str,
    mode: str,
    yolo_size: str,
    mp_variant: str,
    mp_layout: str,
    stride: int,
    max_frames: int | None,
    write_video: bool,
):
    video_path = SCRIPT_DIR / VIDEO_FILES[video_key]
    tag = f"{video_key}_{backend}_{mode}"
    stats_path = RESULTS / "stats" / f"{tag}.json"
    if stats_path.exists() and backend != "mediapipe":
        print(f"Pomijam (gotowe): {tag}")
        with open(stats_path, encoding="utf-8") as f:
            return json.load(f)
    if stats_path.exists() and backend == "mediapipe":
        bp = RESULTS / "keypoints" / f"{tag}_blaze33.json"
        if bp.exists() and bp.stat().st_size > 10000:
            print(f"Pomijam (gotowe): {tag}")
            with open(stats_path, encoding="utf-8") as f:
                return json.load(f)
    imgsz = imgsz_for_run(video_key, mode, backend)
    if backend == "yolo":
        detector = YoloPose(size=yolo_size, imgsz=imgsz)
        model_name = f"yolo26{yolo_size}-pose"
    else:
        mp_det = MediaPipePose(variant=mp_variant)
        model_name = f"mediapipe_{mp_variant}"

        class _Wrap:
            def detect(self, bgr):
                return mp_det.detect(bgr, layout="blaze33")

        detector = _Wrap()

    reader = VideoReader(video_path)
    fps = reader.fps
    img_w, img_h = reader.w, reader.h
    tracker = SimpleTracker()
    fisheye = None
    panorama = None
    if mode == "proc" and video_key == "cam1":
        _, first = next(reader.iter_frames(stride=1, max_frames=1))
        fisheye = FisheyeSectors.from_frame(first)
        reader.release()
        reader = VideoReader(video_path)
    if mode == "proc" and video_key == "panorama":
        panorama = PanoramaTiles()

    writer = None
    dw, dh = img_w, img_h
    sc = display_scale(video_key, img_w)
    if write_video and sc < 1.0:
        dw, dh = int(reader.w * sc), int(reader.h * sc)
    if write_video:
        vpath = RESULTS / "videos" / f"{tag}.mp4"
        writer = open_video_writer(vpath, fps / stride, dw, dh)

    all_rows: list[dict] = []
    bp_jsonl = None
    if backend == "mediapipe":
        bp_path = RESULTS / "keypoints" / f"{tag}_blaze33.jsonl"
        bp_path.parent.mkdir(parents=True, exist_ok=True)
        bp_jsonl = open(bp_path, "w", encoding="utf-8")
    n_frames_done = 0
    n_people: list[int] = []
    confs: list[float] = []
    times: list[float] = []
    layout = "coco17"

    for frame_idx, frame in reader.iter_frames(stride=stride, max_frames=max_frames):
        t0 = time.perf_counter()
        if backend == "mediapipe":
            raw_p = detect_frame(frame, video_key, mode, detector, fisheye, panorama)
            persons = []
            for p in raw_p:
                k17 = blaze33_to_coco17(p.kpts)
                persons.append(
                    Person(
                        kpts=k17,
                        bbox=p.bbox,
                        score=p.score,
                        layout="coco17",
                    )
                )
            persons = tracker.update(persons)
            bp_frame = []
            for p in raw_p:
                tid = 0
                best = 0.0
                pcx = (p.bbox[0] + p.bbox[2]) / 2
                pcy = (p.bbox[1] + p.bbox[3]) / 2
                for q in persons:
                    iou = iou_box(p.bbox, q.bbox)
                    if iou > best:
                        best = iou
                        tid = q.track_id
                p.track_id = tid
                bp_frame.append(
                    {
                        "track_id": tid,
                        "pose": [
                            v
                            for i in range(p.kpts.shape[0])
                            for v in (
                                float(p.kpts[i, 0] / img_w),
                                float(p.kpts[i, 1] / img_h),
                            )
                        ],
                        "score": [float(p.kpts[i, 2]) for i in range(int(p.kpts.shape[0]))],
                    }
                )
            if bp_jsonl is not None:
                bp_jsonl.write(
                    json.dumps({"frame_index": frame_idx, "skeleton": bp_frame}) + "\n"
                )
        else:
            persons = detect_frame(frame, video_key, mode, detector, fisheye, panorama)
            persons = tracker.update(persons)
        dt = time.perf_counter() - t0
        times.append(dt)
        n_people.append(len(persons))
        if persons:
            confs.append(float(np.mean([np.mean(p.kpts[:, 2]) for p in persons])))
        time_s = frame_idx / fps
        rows, _ = build_csv_rows(frame_idx, time_s, persons)
        all_rows.extend(rows)
        n_frames_done += 1

        if writer is not None:
            vis = draw_persons(frame, persons)
            if sc < 1.0:
                vis = cv2.resize(vis, (dw, dh))
            writer.write(vis)
        if frame_idx % 100 == 0:
            print(f"  {tag}: klatka {frame_idx}", flush=True)

    reader.release()
    if writer is not None:
        writer.release()
    if bp_jsonl is not None:
        bp_jsonl.close()

    csv_path = RESULTS / "keypoints" / f"{tag}.csv"
    save_keypoints_csv(csv_path, all_rows)
    export_json_from_csv(
        csv_path,
        RESULTS / "keypoints" / f"{tag}.json",
        video_key,
        model_name,
        mode,
        fps,
        (img_w, img_h),
        layout,
    )
    if backend == "mediapipe":
        bp_jsonl_path = RESULTS / "keypoints" / f"{tag}_blaze33.jsonl"
        if bp_jsonl_path.exists():
            frames_bp = []
            with open(bp_jsonl_path, encoding="utf-8") as f:
                for line in f:
                    frames_bp.append(json.loads(line))
            save_keypoints_json(
                RESULTS / "keypoints" / f"{tag}_blaze33.json",
                video_key,
                model_name + "_blaze33",
                mode,
                fps,
                (img_w, img_h),
                "blaze33",
                frames_bp,
            )

    stats = {
        "video": video_key,
        "backend": backend,
        "mode": mode,
        "model": model_name,
        "layout": layout,
        "frames": n_frames_done,
        "mean_people": float(np.mean(n_people)) if n_people else 0.0,
        "mean_kpt_conf": float(np.mean(confs)) if confs else 0.0,
        "mean_time_s": float(np.mean(times)) if times else 0.0,
        "fps_infer": float(1.0 / np.mean(times)) if times else 0.0,
        "unique_tracks": len({r["track_id"] for r in all_rows}) if all_rows else 0,
    }
    sp = RESULTS / "stats" / f"{tag}.json"
    sp.parent.mkdir(parents=True, exist_ok=True)
    with open(sp, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)
    print(f"{tag}: {stats['frames']} klatek, śr. osób {stats['mean_people']:.2f}, FPS {stats['fps_infer']:.1f}")
    return stats


def benchmark_models(video_keys: list[str], stride: int = 10):
    """Szybki test rozmiarów na co 10. klatce."""
    picks = {"yolo": "m", "mediapipe": "heavy"}
    for vk in video_keys:
        path = SCRIPT_DIR / VIDEO_FILES[vk]
        reader = VideoReader(path)
        frames = [fr for _, fr in reader.iter_frames(stride=stride, max_frames=12)]
        reader.release()
        best_yolo = ("n", 0.0)
        for sz in ("n", "s", "m"):
            det = YoloPose(size=sz, imgsz=imgsz_for_run(vk, "proc", "yolo"))
            t0 = time.perf_counter()
            cnt = 0
            for fr in frames:
                cnt += len(det.detect(fr))
            fps = len(frames) / (time.perf_counter() - t0)
            if cnt > best_yolo[1]:
                best_yolo = (sz, cnt)
            print(f"  benchmark {vk} yolo{sz}: osoby={cnt}, fps={fps:.1f}")
        picks["yolo"] = best_yolo[0]
        best_mp = ("lite", 0.0)
        for var in ("lite", "heavy"):
            det = MediaPipePose(variant=var)
            t0 = time.perf_counter()
            cnt = 0
            for fr in frames:
                cnt += len(det.detect(fr, layout="coco17"))
            fps = len(frames) / (time.perf_counter() - t0)
            if cnt >= best_mp[1]:
                best_mp = (var, cnt)
            print(f"  benchmark {vk} mp-{var}: osoby={cnt}, fps={fps:.1f}")
        picks["mediapipe"] = best_mp[0]
    return picks


def cam1_compare_video(yolo_size: str, mp_variant: str, stride: int = 2, max_frames: int = 200):
    """Raw vs proc obok siebie dla cam1."""
    path = SCRIPT_DIR / VIDEO_FILES["cam1"]
    reader = VideoReader(path)
    yolo = YoloPose(size=yolo_size, imgsz=1280)
    fisheye = None
    sc = display_scale("cam1", reader.w)
    dw = int(reader.w * sc)
    dh = int(reader.h * sc)
    out_path = RESULTS / "videos" / "cam1_yolo_raw_vs_proc.mp4"
    writer = open_video_writer(out_path, reader.fps / stride, dw * 2, dh)
    for frame_idx, frame in reader.iter_frames(stride=stride, max_frames=max_frames):
        if fisheye is None:
            fisheye = FisheyeSectors.from_frame(frame)
        raw = draw_persons(frame, yolo.detect(frame))
        proc = draw_persons(frame, fisheye.detect(frame, yolo))
        if sc < 1.0:
            raw = cv2.resize(raw, (dw, dh))
            proc = cv2.resize(proc, (dw, dh))
        both = np.hstack([raw, proc])
        cv2.putText(both, "raw", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.putText(both, "proc", (dw + 10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        writer.write(both)
    reader.release()
    writer.release()
    print(f"Zapisano {out_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", choices=["cam0", "cam1", "panorama", "all"], default="all")
    ap.add_argument("--backend", choices=["yolo", "mediapipe", "all"], default="all")
    ap.add_argument("--mode", choices=["raw", "proc", "all"], default="all")
    ap.add_argument("--yolo-size", choices=["n", "s", "m"], default="m")
    ap.add_argument("--mp-model", choices=["heavy", "lite"], default="heavy")
    ap.add_argument("--mp-layout", choices=["coco17", "blaze33"], default="coco17")
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--no-video", action="store_true")
    ap.add_argument("--benchmark-only", action="store_true")
    ap.add_argument("--compare-cam1", action="store_true")
    args = ap.parse_args()

    videos = ["cam0", "cam1", "panorama"] if args.video == "all" else [args.video]
    backends = ["yolo", "mediapipe"] if args.backend == "all" else [args.backend]
    modes = ["raw", "proc"] if args.mode == "all" else [args.mode]

    if args.benchmark_only:
        benchmark_models(videos, stride=10)
        return

    if args.compare_cam1:
        cam1_compare_video(args.yolo_size, args.mp_model, stride=2, max_frames=150)
        return

    write_video = not args.no_video

    for vk in videos:
        for be in backends:
            for mo in modes:
                wv = write_video and (
                    mo == "proc" or (vk == "cam1" and mo == "raw" and be == "yolo")
                )
                run_one(
                    vk,
                    be,
                    mo,
                    args.yolo_size,
                    args.mp_model,
                    args.mp_layout,
                    args.stride,
                    args.max_frames,
                    wv,
                )

    if write_video and "cam1" in videos and "yolo" in backends:
        cam1_compare_video(args.yolo_size, args.mp_model, stride=3, max_frames=120)


if __name__ == "__main__":
    main()
