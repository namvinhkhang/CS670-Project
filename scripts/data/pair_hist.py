#!/usr/bin/env python3
"""HSV color-histogram similarity for every pair in data/pairs.csv, plus near-identical flags over a cutoff sweep.

Usage:
  python3 -I scripts/data/pair_hist.py --pairs data/pairs.csv --frames frames --out data/pair_hist.csv \
      [--cutoffs 0.6 0.65 ... 0.95] [--summary-out results/near_identical_sweep.csv] [--reuse]

Similarity = histogram intersection (sum of bin-wise minima, 1.0 means identical histograms) of 8x4x4 HSV bins computed on
a 64x36 resize of the middle keyframe. The bins are fixed so the numbers are comparable across runs. The cutoff is treated
as a sweep, not one tuned number: the output has one column `ni_<cutoff>` per cutoff, 1 for different-scene pairs
(label 0) whose similarity is above it, 0 otherwise (positives are never flagged). Evaluation reports "with and without
flagged pairs" at every cutoff. --reuse keeps the similarities already in --out and only rewrites the flags.
--summary-out writes the number of flagged main-set negatives per cutoff, split and tier.
Task 14: --keyframes 0 1 2 uses the mean of the histograms of those keyframes (img_<k>) of each shot (default: the middle one only).
Row id `pair_id` is the 0-based row number in pairs.csv.
"""
import argparse
import csv
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image

BINS = (8, 4, 4)  # H, S, V


def hsv_hist(path: str) -> np.ndarray:
    """Normalized 128-bin HSV histogram of one keyframe."""
    px = np.asarray(Image.open(path).convert("HSV").resize((64, 36))).reshape(-1, 3)
    h, _ = np.histogramdd(px, bins=BINS, range=((0, 256),) * 3)
    return (h / h.sum()).ravel()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--frames", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cutoffs", type=float, nargs="+", default=[round(0.60 + 0.05 * k, 2) for k in range(8)],
                    help="similarity cutoffs to flag different-scene pairs at (default 0.60 to 0.95 step 0.05)")
    ap.add_argument("--summary-out", default=None, help="CSV of flagged main-set negatives per cutoff, split, tier")
    ap.add_argument("--reuse", action="store_true", help="reuse similarities from an existing --out")
    ap.add_argument("--keyframes", type=int, nargs="+", default=[1], help="mean histogram over these keyframes of each shot")
    a = ap.parse_args()

    rows = list(csv.DictReader(open(a.pairs)))
    if a.reuse and os.path.exists(a.out):
        sims = [float(r["hist_sim"]) for r in csv.DictReader(open(a.out))]
        assert len(sims) == len(rows), "existing pair_hist.csv does not match pairs.csv"
    else:
        paths = sorted({os.path.join(a.frames, r[k]) for r in rows for k in ("path_a", "path_b")})
        print(f"{len(rows)} pairs, {len(paths)} unique frames")
        assert all(p.endswith("_img_1.jpg") for p in paths), "pairs.csv paths must name the middle keyframe"
        with ThreadPoolExecutor(max_workers=os.cpu_count() or 4) as pool:
            per_kf = [list(pool.map(hsv_hist, [p[:-5] + f"{k}.jpg" for p in paths])) for k in a.keyframes]
        hists = dict(zip(paths, np.mean(per_kf, axis=0)))  # mean of normalized histograms is still normalized
        sims = [float(np.minimum(hists[os.path.join(a.frames, r["path_a"])],
                                 hists[os.path.join(a.frames, r["path_b"])]).sum()) for r in rows]

    cols = ["pair_id", "split", "movie", "label", "tier", "main", "hist_sim"] + [f"ni_{c:.2f}" for c in a.cutoffs]
    with open(a.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for i, (r, s) in enumerate(zip(rows, sims)):
            flags = [int(r["label"] == "0" and s > c) for c in a.cutoffs]  # positives are never flagged
            w.writerow([i, r["split"], r["movie"], r["label"], r["tier"], r["main"], f"{s:.4f}"] + flags)
    print("wrote", a.out)

    if a.summary_out:  # flagged counts over the main set only (other_movie is reference, main=0)
        keys = sorted({(r["split"], r["tier"]) for r in rows if r["main"] == "1" and r["label"] == "0"})
        with open(a.summary_out, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["cutoff", "split", "tier", "n_flagged", "n_negatives", "share"])
            for c in a.cutoffs:
                for sp, tier in keys:
                    sel = [s for r, s in zip(rows, sims) if r["main"] == "1" and r["label"] == "0"
                           and r["split"] == sp and r["tier"] == tier]
                    n = sum(s > c for s in sel)
                    w.writerow([f"{c:.2f}", sp, tier, n, len(sel), f"{n / len(sel):.5f}"])
        print("wrote", a.summary_out)


if __name__ == "__main__":
    main()
