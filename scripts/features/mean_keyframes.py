#!/usr/bin/env python3
"""Task 11: one feature per shot from all three keyframes, the mean of the three L2-normalized keyframe features.

Usage:
  python3 -I scripts/features/mean_keyframes.py --dirs features_kf0/dino features/dino features_kf2/dino --out features_kf3/dino

Every input dir has <imdb_id>.npy and <imdb_id>.shots.npy for the same shots (extract_features.py --keyframe 0|1|2). The mean is saved
unnormalized like the other caches (the trainer and cosine baselines normalize at use time). Rerunnable: finished movies are skipped.
"""
import argparse
import os
from pathlib import Path

import numpy as np


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dirs", nargs="+", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    movies = sorted(p.name[:-10] for p in a.dirs[0].glob("*.shots.npy"))
    done = 0
    for m in movies:
        if (a.out / f"{m}.npy").exists():
            continue
        shots = [np.load(d / f"{m}.shots.npy") for d in a.dirs]
        assert all(np.array_equal(shots[0], s) for s in shots), f"{m}: keyframe caches cover different shots"
        feats = [np.load(d / f"{m}.npy").astype(np.float32) for d in a.dirs]
        mean = np.mean([f / np.linalg.norm(f, axis=1, keepdims=True) for f in feats], axis=0)
        np.save(a.out / f"{m}.shots.tmp.npy", shots[0])
        np.save(a.out / f"{m}.tmp.npy", mean.astype(np.float32))
        os.replace(a.out / f"{m}.shots.tmp.npy", a.out / f"{m}.shots.npy")
        os.replace(a.out / f"{m}.tmp.npy", a.out / f"{m}.npy")
        done += 1
    print(f"{len(movies)} movies, {done} written to {a.out}")


if __name__ == "__main__":
    main()
