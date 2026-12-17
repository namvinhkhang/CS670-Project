#!/usr/bin/env python3
"""How much of each blackout mask CLIP actually sees (audit of task 8 / 8b controls).

Usage:
  /home/jerry/miniconda3/envs/movienet/bin/python -I scripts/blackout/clip_crop_area.py --pairs data/pairs.csv --frames frames \
      --boxes data/boxes --out results/clip_crop_area.csv [--split test]

The CLIP processor resizes the short side to 224 and center-crops 224 x 224, so of a w x h frame (w > h) it sees only the
middle h pixels of the width. DINO resizes the whole frame and Qwen sees the whole frame, so for them the full-frame share is
what matters. The real masker (blackout.Blackout) is applied to a white frame of the movie's size and the black pixels are
counted, so the numbers come from the exact code that made the features. Only altered shots count (a detected person at
score >= 0.5), over every shot of the split used by pairs.csv.
"""
import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

sys.path[:0] = [str(d) for d in Path(__file__).resolve().parents[1].iterdir() if d.is_dir()]  # python -I drops the script dir from sys.path
from blackout import MODES, Blackout  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--frames", required=True, type=Path)
    ap.add_argument("--boxes", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--score", type=float, default=0.5)
    a = ap.parse_args()

    shots: dict[str, set[int]] = defaultdict(set)
    for r in csv.DictReader(open(a.pairs)):
        if r["split"] == a.split:
            for k in ("path_a", "path_b"):
                movie, name = r[k].split("/")
                shots[movie].add(int(name[5:9]))
    maskers = {m: Blackout(a.boxes, m, a.score) for m in MODES}
    share: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for movie in sorted(shots):
        any_shot = min(shots[movie])
        w, h = Image.open(a.frames / movie / f"shot_{any_shot:04d}_img_1.jpg").size
        x0 = (w - min(w, h)) // 2  # CLIP's center crop, in original pixels (resize keeps the aspect ratio)
        white = Image.new("RGB", (w, h), (255, 255, 255))
        for shot in sorted(shots[movie]):
            if not len(maskers["person"].boxes(movie, shot)):
                continue  # unaltered in every mode
            for m, masker in maskers.items():
                black = np.asarray(masker(movie, shot, white))[:, :, 0] == 0
                share[m].append((black.mean(), black[:, x0:x0 + min(w, h)].mean()))
    with open(a.out, "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["mode", "n_shots", "black_full_frame", "black_in_clip_crop"])
        for m in MODES:
            v = np.array(share[m])
            wr.writerow([m, len(v), f"{v[:, 0].mean():.4f}", f"{v[:, 1].mean():.4f}"])
            print(f"{m:14s} n {len(v)}  black full frame {v[:, 0].mean():.3f}  inside CLIP crop {v[:, 1].mean():.3f}")


if __name__ == "__main__":
    main()
