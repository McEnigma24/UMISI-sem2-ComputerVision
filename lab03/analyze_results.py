# -*- coding: utf-8 -*-

import csv
import json
from collections import defaultdict
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from pose_common import (
    COCO17_NAMES,
    SCRIPT_DIR,
    VIDEO_FILES,
    VideoReader,
    draw_persons,
)

RESULTS = SCRIPT_DIR / "results"
FIG = SCRIPT_DIR / "figures"


def load_stats() -> list[dict]:
    rows = []
    for p in sorted((RESULTS / "stats").glob("*.json")):
        if p.name.startswith("anon_"):
            continue
        with open(p, encoding="utf-8") as f:
            d = json.load(f)
            d["_file"] = p.name
            rows.append(d)
    return rows


def load_manual() -> dict[tuple[str, int], dict]:
    path = RESULTS / "manual_counts.csv"
    out = {}
    if not path.exists():
        return out
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            key = (row["video"], int(row["frame"]))
            out[key] = {
                "n_people": int(row["n_people"]),
                "faces_visible": int(row["faces_visible"]),
            }
    return out


def people_per_frame_from_csv(csv_path: Path) -> dict[int, int]:
    counts = defaultdict(int)
    with open(csv_path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            counts[int(row["frame"])] += 1
    return counts


def mean_joint_conf(csv_path: Path) -> dict[str, float]:
    sums = {n: 0.0 for n in COCO17_NAMES}
    cnts = {n: 0 for n in COCO17_NAMES}
    with open(csv_path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            for n in COCO17_NAMES:
                c = float(row.get(f"{n}_c", 0))
                if c > 0:
                    sums[n] += c
                    cnts[n] += 1
    return {n: (sums[n] / cnts[n] if cnts[n] else 0.0) for n in COCO17_NAMES}


def plot_people_over_time(stats_rows: list[dict]):
    FIG.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(3, 1, figsize=(11, 9), sharex=False)
    for ax, vk in zip(axes, ["cam0", "cam1", "panorama"]):
        for st in stats_rows:
            if st["video"] != vk:
                continue
            tag = f"{st['backend']}_{st['mode']}"
            csv_p = RESULTS / "keypoints" / f"{vk}_{st['backend']}_{st['mode']}.csv"
            if not csv_p.exists():
                continue
            pf = people_per_frame_from_csv(csv_p)
            xs = sorted(pf.keys())
            ys = [pf[x] for x in xs]
            ax.plot(xs, ys, label=tag, alpha=0.8)
        ax.set_title(f"{vk}: liczba osób na klatkę")
        ax.set_ylabel("osoby")
        ax.legend(fontsize=7, ncol=2)
    axes[-1].set_xlabel("klatka")
    fig.tight_layout()
    fig.savefig(FIG / "people_over_time.png", dpi=140)
    plt.close(fig)


def plot_joint_conf(stats_rows: list[dict]):
    fig, ax = plt.subplots(figsize=(10, 4))
    labels = []
    vals = []
    for st in sorted(stats_rows, key=lambda x: (x["video"], x["backend"], x["mode"])):
        if st["mode"] != "proc":
            continue
        csv_p = RESULTS / "keypoints" / f"{st['video']}_{st['backend']}_{st['mode']}.csv"
        if not csv_p.exists():
            continue
        mc = mean_joint_conf(csv_p)
        labels.append(f"{st['video']}_{st['backend']}")
        vals.append(np.mean(list(mc.values())))
    ax.bar(range(len(labels)), vals, color="steelblue")
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_ylabel("śr. pewność stawów")
    ax.set_title("Pewność keypoints (tryb proc)")
    fig.tight_layout()
    fig.savefig(FIG / "joint_conf_proc.png", dpi=140)
    plt.close(fig)


def plot_fps_compare(stats_rows: list[dict]):
    fig, ax = plt.subplots(figsize=(10, 4))
    labels = []
    fps = []
    for st in stats_rows:
        labels.append(f"{st['video']}_{st['backend']}_{st['mode']}")
        fps.append(st.get("fps_infer", 0))
    ax.bar(range(len(labels)), fps, color="coral")
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=60, ha="right", fontsize=7)
    ax.set_ylabel("FPS inferencji")
    ax.set_title("Czas przetwarzania")
    fig.tight_layout()
    fig.savefig(FIG / "fps_compare.png", dpi=140)
    plt.close(fig)


def plot_raw_vs_proc(stats_rows: list[dict]):
    fig, ax = plt.subplots(figsize=(6, 4))
    videos = ["cam0", "cam1", "panorama"]
    backends = ["yolo", "mediapipe"]
    x = np.arange(len(videos))
    w = 0.18
    for bi, be in enumerate(backends):
        raw = []
        proc = []
        for vk in videos:
            r = next((s for s in stats_rows if s["video"] == vk and s["backend"] == be and s["mode"] == "raw"), None)
            p = next((s for s in stats_rows if s["video"] == vk and s["backend"] == be and s["mode"] == "proc"), None)
            raw.append(r["mean_people"] if r else 0)
            proc.append(p["mean_people"] if p else 0)
        ax.bar(x + (bi - 0.5) * w, raw, width=w / 2, label=f"{be} raw")
        ax.bar(x + (bi - 0.5) * w + w / 2, proc, width=w / 2, label=f"{be} proc")
    ax.set_xticks(x)
    ax.set_xticklabels(videos)
    ax.set_ylabel("śr. liczba osób")
    ax.legend(fontsize=7)
    ax.set_title("Raw vs proc")
    fig.tight_layout()
    fig.savefig(FIG / "raw_vs_proc.png", dpi=140)
    plt.close(fig)


def manual_eval(stats_rows: list[dict], manual: dict):
    rows_out = []
    for st in stats_rows:
        if st["mode"] != "proc":
            continue
        vk = st["video"]
        csv_p = RESULTS / "keypoints" / f"{vk}_{st['backend']}_{st['mode']}.csv"
        if not csv_p.exists():
            continue
        pf = people_per_frame_from_csv(csv_p)
        errs = []
        for (mv, fr), gt in manual.items():
            if mv != vk:
                continue
            pred = pf.get(fr, 0)
            errs.append(abs(pred - gt["n_people"]))
        if not errs:
            continue
        rows_out.append(
            {
                "video": vk,
                "backend": st["backend"],
                "mean_abs_count_err": float(np.mean(errs)),
                "samples": len(errs),
            }
        )
    return rows_out


def save_summary(stats_rows: list[dict], manual_rows: list[dict]):
    path = RESULTS / "summary.csv"
    with open(path, "w", newline="", encoding="utf-8") as f:
        fields = [
            "video",
            "backend",
            "mode",
            "mean_people",
            "mean_kpt_conf",
            "fps_infer",
            "unique_tracks",
        ]
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for st in stats_rows:
            w.writerow({k: st.get(k, "") for k in fields})
    with open(RESULTS / "summary.json", "w", encoding="utf-8") as f:
        json.dump({"runs": stats_rows, "manual_eval": manual_rows}, f, indent=2)


def example_montage(video_key: str, frame: int, backend: str = "yolo", mode: str = "proc"):
    from pose_common import Person, SimpleTracker
    import csv as csvmod

    kp_path = RESULTS / "keypoints" / f"{video_key}_{backend}_{mode}.csv"
    reader = VideoReader(SCRIPT_DIR / VIDEO_FILES[video_key])
    target = None
    for idx, fr in reader.iter_frames():
        if idx == frame:
            target = fr
            break
    reader.release()
    if target is None:
        return
    persons = []
    with open(kp_path, newline="", encoding="utf-8") as f:
        for row in csvmod.DictReader(f):
            if int(row["frame"]) != frame:
                continue
            k = np.zeros((17, 3), dtype=np.float32)
            for i, nm in enumerate(COCO17_NAMES):
                k[i, 0] = float(row[f"{nm}_x"])
                k[i, 1] = float(row[f"{nm}_y"])
                k[i, 2] = float(row[f"{nm}_c"])
            persons.append(
                Person(
                    kpts=k,
                    bbox=(float(row["x1"]), float(row["y1"]), float(row["x2"]), float(row["y2"])),
                    score=float(row["score"]),
                    track_id=int(row["track_id"]),
                )
            )
    vis = draw_persons(target, persons)
    FIG.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(FIG / f"example_{video_key}_f{frame}_{backend}_{mode}.jpg"), vis)


def main():
    stats_rows = load_stats()
    manual = load_manual()
    if stats_rows:
        plot_people_over_time(stats_rows)
        plot_joint_conf(stats_rows)
        plot_fps_compare(stats_rows)
        plot_raw_vs_proc(stats_rows)
    manual_rows = manual_eval(stats_rows, manual) if manual else []
    save_summary(stats_rows, manual_rows)
    for vk, fr in [("cam0", 600), ("cam1", 600), ("panorama", 600)]:
        example_montage(vk, fr)
    print(f"Zapisano wykresy w {FIG}, summary w {RESULTS / 'summary.csv'}")


if __name__ == "__main__":
    main()
