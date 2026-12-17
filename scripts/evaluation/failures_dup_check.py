#!/usr/bin/env python3
"""Floor on label noise among retrieval failures, without a human: how many wrong top-1 shots are near-identical to the anchor by color?

Usage:
  /home/jerry/miniconda3/envs/movienet/bin/python -I scripts/evaluation/failures_dup_check.py --failures results/retrieval_failures/failures.csv \
      --pool data/retrieval_shots.csv --frames frames --out results/retrieval_failures/dup_check.md [--method mlp_dino_clip_fb --seed 0]

For every hit@1 failure of retrieval_failures.py: HSV histogram intersection (same 8x4x4 bins and 64x36 resize as pair_hist.py) between the
anchor and the wrong top-1. Reference: the same number for ONE random far-scene shot of the same movie per anchor (scene distance 2 or more),
so a share can be read against what a typical different-scene shot looks like. The cutoff is a sweep (0.60 to 0.95), never one tuned number.
Color alone: a near-identical hit is a lower bound on frames a person would call the same moment, it misses same-scene frames that differ in color.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path[:0] = [str(d) for d in Path(__file__).resolve().parents[1].iterdir() if d.is_dir()]
from pair_hist import hsv_hist  # noqa: E402

CUTS = [round(0.60 + 0.05 * k, 2) for k in range(8)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--failures", required=True)
    ap.add_argument("--pool", required=True)
    ap.add_argument("--frames", required=True, type=Path)
    ap.add_argument("--out", required=True)
    ap.add_argument("--method", default="mlp_dino_clip_fb")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    f = pd.read_csv(a.failures)
    f = f[f[f"{a.method}__hit1"] == 0].reset_index(drop=True)
    pool = pd.read_csv(a.pool, usecols=["movie", "scene", "shot"])
    by_movie = {m: g for m, g in pool.groupby("movie")}
    rng = np.random.default_rng(a.seed)
    cache: dict[tuple[str, int], np.ndarray] = {}

    def hist(m: str, s: int) -> np.ndarray:
        if (m, s) not in cache:
            cache[(m, s)] = hsv_hist(str(a.frames / m / f"shot_{s:04d}_img_1.jpg"))
        return cache[(m, s)]

    sim_top, sim_rand = [], []
    for r in f.itertuples():
        h = hist(r.movie, r.shot)
        sim_top.append(float(np.minimum(h, hist(r.movie, r.top1_shot)).sum()))
        far = by_movie[r.movie]
        far = far[np.abs(far.scene - r.scene) >= 2]
        s = int(far.shot.iloc[rng.integers(len(far))])
        sim_rand.append(float(np.minimum(h, hist(r.movie, s)).sum()))
    sim_top, sim_rand = np.array(sim_top), np.array(sim_rand)
    adj = (f.top1_dist == 1).to_numpy()

    rows = [f"| {c:.2f} | {(sim_top >= c).mean():.3f} | {(sim_top[adj] >= c).mean():.3f} | {(sim_top[~adj] >= c).mean():.3f} | {(sim_rand >= c).mean():.3f} |" for c in CUTS]
    out = [f"# Near-identical wrong top-1 among retrieval failures (`{a.method}`)", "",
           f"{len(f)} hit@1 failures ({int(adj.sum())} with the wrong top-1 in an adjacent scene, {int((~adj).sum())} in a far scene). Share whose wrong top-1 has HSV histogram "
           "intersection with the anchor at or above the cutoff. `random far shot` = one random far-scene shot of the same movie per anchor (seed "
           f"{a.seed}), the reference for how often a typical different-scene shot reaches the cutoff. Median similarity: wrong top-1 {np.median(sim_top):.3f}, random far shot {np.median(sim_rand):.3f}.", "",
           "| cutoff | wrong top-1, all failures | wrong top-1 in adjacent scene | wrong top-1 in far scene | random far shot |", "|---|---|---|---|---|", *rows, "",
           "Color only: this is a floor on label noise (frames of one moment), not an estimate, and it cannot see same-scene frames that differ in color.", ""]
    Path(a.out).write_text("\n".join(out))
    print("\n".join(out))


if __name__ == "__main__":
    main()
