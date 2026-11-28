#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Budowa cache masek 64x64 z archiwów mask_025*.zip."""

from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from label_utils import LABEL_ZIP, labels_array_for_frames, load_labels_from_zip

SCRIPT_DIR = Path(__file__).resolve().parent
CACHE = SCRIPT_DIR / "data" / "cache"
TARGET = 64
MASK_ZIPS = [SCRIPT_DIR / "mask_025.zip", SCRIPT_DIR / "mask_025_.zip"]


def letterbox_mask(arr: np.ndarray, size: int = TARGET) -> np.ndarray:
    h, w = arr.shape
    scale = min(size / h, size / w)
    nh, nw = max(1, int(round(h * scale))), max(1, int(round(w * scale)))
    img = Image.fromarray((arr > 0).astype(np.uint8) * 255, mode="L")
    img = img.resize((nw, nh), resample=Image.Resampling.NEAREST)
    canvas = np.zeros((size, size), dtype=np.uint8)
    y0 = (size - nh) // 2
    x0 = (size - nw) // 2
    small = np.asarray(img) > 127
    canvas[y0 : y0 + nh, x0 : x0 + nw] = small.astype(np.uint8)
    return canvas


def frame_num_from_name(name: str) -> int:
    base = Path(name).name
    return int(base.split("_")[0])


def iter_recordings():
    labels = load_labels_from_zip()
    for zpath in MASK_ZIPS:
        root = zpath.stem
        with zipfile.ZipFile(zpath) as z:
            folders = sorted({p.split("/")[1] for p in z.namelist() if p.count("/") >= 2 and p.endswith(".png")})
            for folder in folders:
                pngs = sorted(
                    n for n in z.namelist() if n.startswith(f"{root}/{folder}/") and n.endswith("_mask.png")
                )
                if folder not in labels:
                    print(f"[skip] brak etykiet {folder}")
                    continue
                fnums = [frame_num_from_name(n) for n in pngs]
                frames = []
                for n in pngs:
                    with Image.open(io.BytesIO(z.read(n))) as im:
                        arr = np.asarray(im.convert("L"))
                    frames.append(letterbox_mask(arr, TARGET))
                stack = np.stack(frames, axis=0)
                yield folder, stack, labels_array_for_frames(labels[folder], fnums)


def main() -> None:
    CACHE.mkdir(parents=True, exist_ok=True)
    meta = []
    examples: list[tuple[int, np.ndarray]] = []
    for folder, stack, lbl in iter_recordings():
        np.save(CACHE / f"{folder}_masks.npy", stack)
        np.save(CACHE / f"{folder}_labels.npy", lbl)
        meta.append({"folder": folder, "T": int(stack.shape[0]), "shape": list(stack.shape)})
        print(f"{folder}: T={stack.shape[0]}")
        if len(examples) < 8 and stack.shape[0] > 50:
            mid = stack.shape[0] // 2
            examples.append((int(lbl[mid]), stack[mid]))

    (CACHE / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    fig, axes = plt.subplots(2, 4, figsize=(8, 4))
    for ax, (cls, m) in zip(axes.ravel(), examples[:8]):
        ax.imshow(m, cmap="gray", vmin=0, vmax=1)
        ax.set_title(f"klasa {cls}")
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(SCRIPT_DIR / "figures" / "mask_examples.png", dpi=150)
    plt.close(fig)
    print(f"Zapisano {len(meta)} nagrań w {CACHE}")


if __name__ == "__main__":
    main()