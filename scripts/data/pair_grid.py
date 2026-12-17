#!/usr/bin/env python3
"""Draw a grid of random pairs for eyeballing: two keyframes side by side per pair, with ids and the label.

Usage:
  python3 -I scripts/data/pair_grid.py --pairs data/pairs.csv --frames frames --out results/pairs_grid_far.png --tier far [--n 20]
  python3 -I scripts/data/pair_grid.py ... --hist data/pair_hist.csv --band 0.8 0.9 --out band.png   # different-scene pairs by similarity

--tier keeps one tier (same_scene, neighbor, far, other_movie). --hist with --band lo hi keeps different-scene main pairs
whose color similarity is in [lo, hi), used to pick the near_identical cutoff by eye. Fixed seed, so reruns match.
"""
import argparse
import csv
import random

from PIL import Image, ImageDraw

COLS, W, H, LAB = 4, 170, 103, 26


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--frames", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tier", default=None)
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--hist", default=None)
    ap.add_argument("--band", type=float, nargs=2, default=None)
    a = ap.parse_args()

    rows = list(csv.DictReader(open(a.pairs)))
    sim = [None] * len(rows)
    if a.hist:
        sim = [float(r["hist_sim"]) for r in csv.DictReader(open(a.hist))]
    keep = [i for i, r in enumerate(rows)
            if (a.tier is None or r["tier"] == a.tier)
            and (a.band is None or (r["label"] == "0" and r["main"] == "1" and a.band[0] <= sim[i] < a.band[1]))]
    pick = random.Random(a.seed).sample(keep, min(a.n, len(keep)))
    print(f"{len(keep)} candidate pairs, drawing {len(pick)}")

    nrow = -(-len(pick) // COLS)
    cell_w = 2 * W + 6
    im = Image.new("RGB", (COLS * (cell_w + 8) + 8, nrow * (H + LAB + 8) + 8), "white")
    d = ImageDraw.Draw(im)
    for k, i in enumerate(pick):
        r = rows[i]
        x, y = 8 + (k % COLS) * (cell_w + 8), 8 + (k // COLS) * (H + LAB + 8)
        extra = f" sim {sim[i]:.2f}" if a.hist else ""
        d.text((x, y), f"{r['movie']} {r['tier']} L{r['label']}{extra}", fill="black")
        d.text((x, y + 12), f"shots {r['shot_a']} / {r['shot_b']}" + (f" ({r['movie_b']})" if r["movie_b"] != r["movie"] else ""),
               fill="black")
        for j, key in enumerate(("path_a", "path_b")):
            im.paste(Image.open(f"{a.frames}/{r[key]}").convert("RGB").resize((W, H)), (x + j * (W + 6), y + LAB))
    im.save(a.out)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
