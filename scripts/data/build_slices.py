#!/usr/bin/env python3
"""Per-pair facts for the task 7 slices, from the MovieNet annotations. One row per row of pairs.csv.

Usage (add --boxes-dir data/boxes [--box-score 0.5] to take the person boxes from the detector instead, task 8):
  python3 -I scripts/data/build_slices.py --pairs data/pairs.csv --ann-dir annotation.v1/annotation --out data/pair_slices.csv

Columns: pair_id, gap_shots (|shot_a - shot_b|, same movie only), scene_len_a/b (shots in the annotated scene, end - start),
scene_gap (|scene_a - scene_b|), share_a/b (area of the largest person box divided by the frame area, in [0, 1]) and
people_a/b (number of person boxes). share/people are EMPTY when the movie has no boxes or the shot has no cast entry, so
"no box" means unknown, not "no person". MovieNet annotates boxes on all 3 keyframes of a shot (not one, as first assumed), so
only the img_1 boxes are used: they describe the exact frame the models see. Boxes carry their own frame resolution, which is
used for the area share.
"""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def load_movie(ann_dir: Path, movie: str) -> tuple[list[int], dict[int, tuple[float, int]], int]:
    """(scene lengths, {shot: (largest img_1 box share, n img_1 boxes)}, shots with boxes on any keyframe)."""
    ann = json.loads((ann_dir / f"{movie}.json").read_text())
    lens = [sc["shot"][1] - sc["shot"][0] for sc in ann["scene"]]
    per_shot: dict[int, list[float]] = defaultdict(list)  # shot -> box shares on img_1
    any_box: set[int] = set()
    for c in ann.get("cast") or []:
        body = c.get("body") or {}
        if not body.get("bbox") or not c.get("resolution"):
            continue
        w, h = c["resolution"]
        x1, y1, x2, y2 = body["bbox"]
        x1, x2, y1, y2 = max(0, min(x1, w)), max(0, min(x2, w)), max(0, min(y1, h)), max(0, min(y2, h))
        any_box.add(c["shot_idx"])
        if c["img_idx"] == 1:  # the keyframe the models see
            per_shot[c["shot_idx"]].append((x2 - x1) * (y2 - y1) / (w * h))
    return lens, {s: (max(v), len(v)) for s, v in per_shot.items()}, len(any_box)


def detector_shots(boxes_dir: Path, movie: str, score: float) -> dict[int, tuple[float, int]]:
    """{shot: (largest person box share of the frame, n boxes)} from detect_people.py output, for shots with at least one box
    of score >= `score`. Boxes are already fractions of the frame. A shot with no detection is left out (unknown, as before),
    so the coverage is the share of shots where the detector sees a person."""
    z = np.load(boxes_dir / f"{movie}.npz")
    out = {}
    for i, shot in enumerate(z["shots"]):
        b = z["boxes"][z["offsets"][i]:z["offsets"][i + 1]]
        b = b[b[:, 4] >= score]
        if len(b):
            out[int(shot)] = (float(((b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])).max()), len(b))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--ann-dir", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--boxes-dir", type=Path, default=None, help="task 8: use detector boxes (detect_people.py) instead of MovieNet boxes")
    ap.add_argument("--box-score", type=float, default=0.5, help="detector score cutoff (with --boxes-dir)")
    a = ap.parse_args()

    rows = list(csv.DictReader(open(a.pairs)))
    movies = {r["movie"] for r in rows} | {r["movie_b"] for r in rows}
    info = {m: load_movie(a.ann_dir, m) for m in sorted(movies)}
    if a.boxes_dir:  # keep scene lengths from the annotations, take the person boxes from the detector
        info = {m: (v[0], detector_shots(a.boxes_dir, m, a.box_score), v[2]) for m, v in info.items()}
    print(f"{len(movies)} movies, shots with a box on any keyframe: {sum(v[2] for v in info.values())}, "
          f"on img_1: {sum(len(v[1]) for v in info.values())}")

    out, n_both = [], 0
    for i, r in enumerate(rows):
        sa, sb = int(r["shot_a"]), int(r["shot_b"])
        ia, ib = int(r["scene_a"]), int(r["scene_b"])
        la, ma = info[r["movie"]], r["movie"]
        lb, mb = info[r["movie_b"]], r["movie_b"]
        if r["label"] == "1":  # positives live in one scene of one movie
            assert ma == mb and ia == ib and la[0][ia] == lb[0][ib], f"pair {i}: positive not inside one scene"
        ba, bb = la[1].get(sa), lb[1].get(sb)
        n_both += ba is not None and bb is not None
        out.append([i, abs(sa - sb) if ma == mb else "", la[0][ia], lb[0][ib], abs(ia - ib) if ma == mb else "",
                    f"{ba[0]:.4f}" if ba else "", f"{bb[0]:.4f}" if bb else "", ba[1] if ba else "", bb[1] if bb else ""])
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["pair_id", "gap_shots", "scene_len_a", "scene_len_b", "scene_gap", "share_a", "share_b", "people_a", "people_b"])
        w.writerows(out)
    print(f"{len(out)} rows, pairs with boxes on both shots: {n_both} ({n_both / len(out):.1%}) -> {a.out}")


if __name__ == "__main__":
    main()
