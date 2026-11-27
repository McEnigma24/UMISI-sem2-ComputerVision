#!/usr/bin/env python3
"""Etykietowanie obrazów z dowolnego katalogu (np. archiwum)."""
from __future__ import annotations

import argparse
import glob
import os

from label_corners import label_image

PATTERNS = {"7x7": (7, 7), "8x6": (8, 6)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--imgs", required=True)
    parser.add_argument("--csv-dir", required=True)
    parser.add_argument("--fig-dir", required=True)
    parser.add_argument("--pattern", default="8x6", choices=PATTERNS)
    args = parser.parse_args()
    pat = PATTERNS[args.pattern]
    os.makedirs(args.csv_dir, exist_ok=True)
    os.makedirs(args.fig_dir, exist_ok=True)
    ok = 0
    for path in sorted(glob.glob(os.path.join(args.imgs, "*"))):
        if not path.lower().endswith((".jpg", ".jpeg", ".png")):
            continue
        # reuse label_image with patched output dirs via env override
        import label_corners as lc

        old_csv, old_fig = lc.CSV_DIR, lc.FIG_DIR
        lc.CSV_DIR, lc.FIG_DIR = args.csv_dir, args.fig_dir
        r = label_image(path if path.endswith(".jpg") else path.replace(".png", ".jpg"), pat)
        lc.CSV_DIR, lc.FIG_DIR = old_csv, old_fig
        if r:
            ok += 1
    print(f"OK {ok} w {args.imgs}")


if __name__ == "__main__":
    main()
