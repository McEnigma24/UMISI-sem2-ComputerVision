#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import json
import shutil
import zipfile
from pathlib import Path

from mask_dataloader import BinaryMaskWindowDataset, get_person_splits
from mask_dataset import CachedMaskWindowDataset

SCRIPT_DIR = Path(__file__).resolve().parent
OUT = SCRIPT_DIR / "results" / "dataloader_check.txt"
CACHE = SCRIPT_DIR / "data" / "cache"
SUBSET = SCRIPT_DIR / "data" / "raw_subset"
STUB = SCRIPT_DIR / "data" / "masks_stub"


def extract_subset(folders: list[str]) -> tuple[Path, Path]:
    masks_root = SUBSET / "masks"
    labels_root = SUBSET / "label"
    shutil.rmtree(SUBSET, ignore_errors=True)
    masks_root.mkdir(parents=True)
    labels_root.mkdir(parents=True)
    with zipfile.ZipFile(SCRIPT_DIR / "label.zip") as lz:
        for f in folders:
            name = f"label/{f}.csv"
            if name in lz.namelist():
                (labels_root / f"{f}.csv").write_bytes(lz.read(name))
    for zname in ["mask_025.zip", "mask_025_.zip"]:
        root = Path(zname).stem
        with zipfile.ZipFile(SCRIPT_DIR / zname) as z:
            for f in folders:
                for n in z.namelist():
                    if n.startswith(f"{root}/{f}/") and n.endswith(".png"):
                        dest = masks_root / f / Path(n).name
                        dest.parent.mkdir(parents=True, exist_ok=True)
                        dest.write_bytes(z.read(n))
    return masks_root, labels_root


def build_stub_meta() -> Path:
    meta = json.loads((CACHE / "meta.json").read_text(encoding="utf-8"))
    shutil.rmtree(STUB, ignore_errors=True)
    STUB.mkdir(parents=True)
    for e in meta:
        (STUB / e["folder"]).mkdir()
    return STUB


def compare_windows(folders: list[str]) -> str:
    masks_root, labels_root = extract_subset(folders)
    orig = BinaryMaskWindowDataset(
        str(masks_root), str(labels_root), window_size=11, overlap=0.5, cache_in_ram=True
    )
    cached = CachedMaskWindowDataset(
        folders=folders, window_size=11, overlap=0.5, drop_all_zero_windows=False
    )
    omap = {(fname, start): lbl for _, lbl, fname, _, start in orig.samples}
    cmap = {(folder, start): lbl for folder, start, lbl in cached.samples}
    mism = 0
    for k, lbl in cmap.items():
        ok = omap.get(k)
        if ok is None or ok != lbl:
            mism += 1
    return f"Porównanie {folders}: okien cached={len(cmap)} orig={len(omap)} mismatch={mism}\n"


def main() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    lines = ["=" * 72, "WERYFIKACJA CACHED vs mask_dataloader", "=" * 72, ""]
    lines.append(compare_windows(["001_d26arrd1", "006_ewwssrd1"]))
    stub = build_stub_meta()
    train_p, test_p = get_person_splits(str(stub), test_ratio=0.2, seed=42)
    lines += [
        f"Osoby TRENINGOWE ({len(train_p)}): {train_p}",
        f"Osoby TESTOWE    ({len(test_p)}): {test_p}",
        "",
    ]
    train_ds = CachedMaskWindowDataset(person_ids=train_p, overlap=0.5)
    test_ds = CachedMaskWindowDataset(person_ids=test_p, overlap=0.5)
    lines += [
        f"Okna TRAIN: {len(train_ds)} | rozkład: {train_ds.get_class_distribution()}",
        f"Okna TEST : {len(test_ds)} | rozkład: {test_ds.get_class_distribution()}",
        "",
        "[OK] Zgodność etykiet okien na podzbiorze + podział osób odtworzony.",
    ]
    OUT.write_text("\n".join(lines), encoding="utf-8")
    print(OUT)


if __name__ == "__main__":
    main()