#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Analiza braków w task_info/STSANet.py i smoke test po uzupełnieniu."""

from __future__ import annotations

from pathlib import Path

import torch

from stsanet import STSAConfig, STSANet

ORIG = Path(__file__).resolve().parent / "task_info" / "STSANet.py"
OUT = Path(__file__).resolve().parent / "results" / "original_gaps.txt"

GAPS = [
    "Brak importów (torch, nn).",
    "Brak stałych: T, J, D, H, NUM_CLASSES, NUM_HEADS, DROPOUT, FFN_MULT, DEBUG.",
    "Brak klasy nn.Module na poziomie pliku w oryginale — tylko fragmenty klas.",
    "Brak forward pass / main / treningu / ładowania danych.",
    "Brak obsługi wejścia (B,T,J,D) z rzeczywistych CSV.",
    "DEBUG jako globalna zmienna zamiast parametru.",
]


def main() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    text = ORIG.read_text(encoding="utf-8", errors="replace")
    lines = []
    lines.append(f"Plik: {ORIG.name}, {len(text.splitlines())} linii kodu architektury.\n")
    lines.extend(f"- {g}" for g in GAPS)
    cfg = STSAConfig()
    m = STSANet(cfg)
    x = torch.randn(2, cfg.t, cfg.j, cfg.d)
    y = m(x)
    lines.append(f"\nSmoke test STSANet (stsanet.py): in={tuple(x.shape)} out={tuple(y.shape)} OK")
    OUT.write_text("\n".join(lines), encoding="utf-8")
    print(f"Zapisano {OUT}")


if __name__ == "__main__":
    main()