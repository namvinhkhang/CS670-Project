#!/usr/bin/env python3
"""List every scene-labeled shot of the test movies (task 9 retrieval pool), one row per shot.

Usage:
  /home/jerry/miniconda3/envs/movienet/bin/python -I scripts/build_retrieval_pool.py --pairs data/pairs.csv \
      --annotations annotation.v1/annotation --out data/retrieval_shots.csv [--split test]

Movies = those of the chosen split in pairs.csv (the 64 scene-labeled test movies). A shot belongs to the scene whose half-open
range [start, end) holds it; `scene` is the list index, the same number as scene_a in pairs.csv. Columns movie, scene, shot,
path_a, path_b: path_a == path_b is the middle keyframe, so extract_features.py (which reads path_a and path_b) can use this
file as its --pairs input and extract the pool without any change.
"""
import argparse
import csv
import json
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--annotations", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--split", default="test")
    a = ap.parse_args()

    movies = sorted({r["movie"] for r in csv.DictReader(open(a.pairs)) if r["split"] == a.split and r["main"] == "1"})
    rows = []
    for m in movies:
        for i, sc in enumerate(json.load(open(Path(a.annotations) / f"{m}.json"))["scene"]):
            for shot in range(sc["shot"][0], sc["shot"][1]):
                p = f"{m}/shot_{shot:04d}_img_1.jpg"
                rows.append({"movie": m, "scene": i, "shot": shot, "path_a": p, "path_b": p})
    assert rows, f"no {a.split} movies found"
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"{len(movies)} movies, {len(rows)} labeled shots, {len({(r['movie'], r['scene']) for r in rows})} scenes -> {a.out}")


if __name__ == "__main__":
    main()
