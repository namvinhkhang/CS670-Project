#!/usr/bin/env python3
"""List every scene-labeled shot of the test movies (task 9 retrieval pool), one row per shot.

Usage:
  /home/jerry/miniconda3/envs/movienet/bin/python -I scripts/data/build_retrieval_pool.py --pairs data/pairs.csv \
      --annotations annotation.v1/annotation --out data/retrieval_shots.csv [--split test]

Movies = those of the chosen split in pairs.csv (the 64 scene-labeled test movies). A shot belongs to the scene whose half-open
range [start, end) holds it; `scene` is the list index, the same number as scene_a in pairs.csv. Columns movie, scene, shot,
path_a, path_b: path_a == path_b is the middle keyframe, so extract_features.py (which reads path_a and path_b) can use this
file as its --pairs input and extract the pool without any change.
Task 11 (all train shots for fresh pairs): `--split train --frames frames --drop-dark` applies the filter build_pairs.py used for
pairs.csv (frame must exist, mean brightness >= --dark-thr), so the list holds every train shot a pair could have used.
"""
import argparse
import csv
import json
import os
import sys
from pathlib import Path

sys.path[:0] = [str(d) for d in Path(__file__).resolve().parents[1].iterdir() if d.is_dir()]  # python -I drops the script dir from sys.path
from build_pairs import mean_brightness  # noqa: E402  (the same dark test as pairs.csv)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--annotations", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--frames", help="frames dir, needed for --drop-dark")
    ap.add_argument("--drop-dark", action="store_true", help="drop missing and near-black keyframes, as build_pairs.py --drop-dark")
    ap.add_argument("--dark-thr", type=float, default=12.0)
    a = ap.parse_args()
    assert not a.drop_dark or a.frames, "--drop-dark needs --frames"

    movies = sorted({r["movie"] for r in csv.DictReader(open(a.pairs)) if r["split"] == a.split and r["main"] == "1"})
    rows = []
    for m in movies:
        for i, sc in enumerate(json.load(open(Path(a.annotations) / f"{m}.json"))["scene"]):
            for shot in range(sc["shot"][0], sc["shot"][1]):
                p = f"{m}/shot_{shot:04d}_img_1.jpg"
                if a.drop_dark and not (os.path.exists(fp := os.path.join(a.frames, p)) and mean_brightness(fp) >= a.dark_thr):
                    continue
                rows.append({"movie": m, "scene": i, "shot": shot, "path_a": p, "path_b": p})
    assert rows, f"no {a.split} movies found"
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"{len(movies)} movies, {len(rows)} labeled shots, {len({(r['movie'], r['scene']) for r in rows})} scenes -> {a.out}")


if __name__ == "__main__":
    main()
