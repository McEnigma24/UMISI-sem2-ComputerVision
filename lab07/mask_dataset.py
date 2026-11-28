# -*- coding: utf-8 -*-

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Literal

import numpy as np
import torch
from torch.utils.data import Dataset

from mask_dataloader import BinaryMaskWindowDataset

SCRIPT_DIR = Path(__file__).resolve().parent
CACHE = SCRIPT_DIR / "data" / "cache"


class CachedMaskWindowDataset(Dataset):
    def __init__(
        self,
        cache_dir: Path | None = None,
        window_size: int = 11,
        overlap: float = 0.5,
        label_mode: Literal["vote", "median"] = "vote",
        person_ids: list[str] | None = None,
        channel_first_3d: bool = True,
        drop_all_zero_windows: bool = False,
        augment: bool = False,
        folders: list[str] | None = None,
    ) -> None:
        self.window_size = window_size
        self.step = max(1, int(window_size * (1.0 - overlap)))
        self.label_mode = label_mode
        self.channel_first_3d = channel_first_3d
        self.drop_all_zero_windows = drop_all_zero_windows
        self.augment = augment
        cache_dir = cache_dir or CACHE

        meta = json.loads((cache_dir / "meta.json").read_text(encoding="utf-8"))
        allowed = {p.zfill(3) if p.isdigit() else p for p in person_ids} if person_ids else None
        self._recordings: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self.samples: list[tuple[str, int, int]] = []

        for entry in meta:
            folder = entry["folder"]
            if folders is not None and folder not in folders:
                continue
            pid = BinaryMaskWindowDataset.extract_person_id(folder)
            if allowed is not None and pid not in allowed:
                continue
            masks = np.load(cache_dir / f"{folder}_masks.npy", mmap_mode="r")
            labels = np.load(cache_dir / f"{folder}_labels.npy")
            self._recordings[folder] = (masks, labels)
            t = masks.shape[0]
            if t < window_size:
                continue
            for start in range(0, t - window_size + 1, self.step):
                w_lbl = labels[start : start + window_size].tolist()
                if drop_all_zero_windows and all(x == 0 for x in w_lbl):
                    continue
                agg = self._aggregate(w_lbl)
                self.samples.append((folder, start, agg))

    @staticmethod
    def _aggregate(w_labels: list[int]) -> int:
        return Counter(w_labels).most_common(1)[0][0]

    def __len__(self) -> int:
        return len(self.samples)

    def _aug_tensor(self, frames: np.ndarray) -> np.ndarray:
        out = frames.copy()
        if np.random.rand() < 0.5:
            dy, dx = np.random.randint(-2, 3, size=2)
            out = np.roll(out, shift=(dy, dx), axis=(1, 2))
        if np.random.rand() < 0.5:
            pad = np.random.randint(0, 3)
            if pad:
                out = out[:, pad:-pad or None, pad:-pad or None]
                out = np.pad(out, ((0, 0), (pad, pad), (pad, pad)), mode="constant")
                out = out[:, : frames.shape[1], : frames.shape[2]]
        return out

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        folder, start, label = self.samples[idx]
        masks, _ = self._recordings[folder]
        clip = np.array(masks[start : start + self.window_size], dtype=np.float32)
        if self.augment:
            clip = self._aug_tensor(clip)
        t = torch.tensor(clip, dtype=torch.float32)
        if self.channel_first_3d:
            t = t.unsqueeze(0)
        else:
            t = t.unsqueeze(1)
        return t, torch.tensor(label, dtype=torch.long)

    def get_class_distribution(self) -> dict[int, int]:
        c = Counter(s[2] for s in self.samples)
        return dict(sorted(c.items()))