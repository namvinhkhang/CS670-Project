#!/usr/bin/env python3
"""Task 13 D1 frame pass: per shot, HSV histograms of the whole frame, the background (no person box) and the people, plus brightness,
contrast and saturation. Inputs for further_d1.py (background against people color) and further_b2.py (black and white movies).

Usage:
  /home/jerry/miniconda3/envs/movienet/bin/python -I scripts/analysis/further_d1_frames.py --pairs data/pairs.csv --frames frames \
      --boxes data/boxes --out-dir data/shot_stats [--splits val test] [--workers 12]

Shots: every shot of the main pairs of the given splits (img_1). One npz per movie, skipped if present (resumable). Frames are resized to
128x72; person pixels = union of detector boxes with score >= 0.5 (the blackout setting). Histograms use the 8x4x4 HSV bins of
pair_hist.py, normalized; a region with no pixels gets an all-zero histogram and a pixel count of 0.
Per shot: shots, full, bg, person (128-bin histograms), person_px (person pixels of 9,216), v_mean, v_sd (V channel, 0..1), s_mean (S, 0..1).
"""
import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

BINS, W, H, SCORE = (8, 4, 4), 128, 72, 0.5


def hist(px: np.ndarray) -> np.ndarray:
    if len(px) == 0:
        return np.zeros(int(np.prod(BINS)))
    h, _ = np.histogramdd(px, bins=BINS, range=((0, 256),) * 3)
    return (h / h.sum()).ravel()


def person_mask(boxes: np.ndarray) -> np.ndarray:
    """Union of boxes (fractions of the frame) on the W x H grid."""
    m = np.zeros((H, W), dtype=bool)
    for x1, y1, x2, y2 in boxes:
        m[int(np.floor(y1 * H)):int(np.ceil(y2 * H)), int(np.floor(x1 * W)):int(np.ceil(x2 * W))] = True
    return m


def one_movie(args: tuple[str, list[int], str, str, str]) -> str:
    movie, shots, frames, boxes_dir, out_dir = args
    out = Path(out_dir) / f"{movie}.npz"
    if out.exists():
        return f"{movie}: exists"
    z = np.load(Path(boxes_dir) / f"{movie}.npz")
    boxes = {int(s): z["boxes"][z["offsets"][i]:z["offsets"][i + 1]] for i, s in enumerate(z["shots"])}
    rec = {k: [] for k in ("full", "bg", "person", "person_px", "v_mean", "v_sd", "s_mean")}
    for s in shots:
        img = np.asarray(Image.open(Path(frames) / movie / f"shot_{s:04d}_img_1.jpg").convert("HSV").resize((W, H)))
        b = boxes.get(s, np.zeros((0, 5), dtype=np.float32))
        m = person_mask(b[b[:, 4] >= SCORE][:, :4])
        px = img.reshape(-1, 3)
        rec["full"].append(hist(px))
        rec["bg"].append(hist(px[~m.ravel()]))
        rec["person"].append(hist(px[m.ravel()]))
        rec["person_px"].append(int(m.sum()))
        rec["v_mean"].append(img[..., 2].mean() / 255)
        rec["v_sd"].append(img[..., 2].std() / 255)
        rec["s_mean"].append(img[..., 1].mean() / 255)
    tmp = out.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, shots=np.array(shots, dtype=np.int32), **{k: np.array(v, dtype=np.float32) for k, v in rec.items()})
    os.replace(tmp, out)  # atomic, so an interrupted run never leaves a half file that the resume would skip
    return f"{movie}: {len(shots)} shots"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--frames", required=True)
    ap.add_argument("--boxes", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--splits", nargs="+", default=["val", "test"])
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()
    d = pd.read_csv(a.pairs)
    d = d[d.split.isin(a.splits) & (d.main == 1)]
    s = pd.concat([d[["movie", "shot_a"]].set_axis(["m", "s"], axis=1), d[["movie", "shot_b"]].set_axis(["m", "s"], axis=1)]).drop_duplicates()
    jobs = [(m, sorted(g.s.astype(int).tolist()), a.frames, a.boxes, a.out_dir) for m, g in s.groupby("m")]
    Path(a.out_dir).mkdir(parents=True, exist_ok=True)
    print(f"{len(s)} shots in {len(jobs)} movies")
    with ProcessPoolExecutor(a.workers) as pool:
        for i, msg in enumerate(pool.map(one_movie, jobs)):
            if i % 16 == 0:
                print(i, msg, flush=True)
    print("done")


if __name__ == "__main__":
    main()
