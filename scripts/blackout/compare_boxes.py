#!/usr/bin/env python3
"""Compare detector person boxes (detect_people.py) with MovieNet img_1 boxes on the movies that have both.

Usage:
  python3 -I scripts/blackout/compare_boxes.py --boxes-dir data/boxes --ann-dir annotation.v1/annotation --out results/detector_vs_movienet.csv \
      [--movies tt... ] [--scores 0.3 0.5 0.7]

Only shots with at least one MovieNet img_1 box are compared (no MovieNet box means unknown, not "no person"). For every detector
score cutoff, over those shots, it reports:
  recall      share of MovieNet boxes matched by a detector box with IoU >= 0.5 (does the detector find the annotated people?)
  matched     share of detector boxes matched by a MovieNet box. MovieNet marks only cast members, so extra detector boxes
              (crowd, background people) are expected: this is a LOWER bound on precision, not a precision.
  share_corr  Pearson correlation of the largest-box share of the frame per shot (what the shot-scale slice uses)
  share_mae   mean absolute difference of that share
  count_eq    share of shots with the same number of boxes
  det_none    share of those shots where the detector finds no person at all
Boxes are fractions of the frame, so MovieNet's own resolution per box needs no rescaling.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def movienet_boxes(ann_dir: Path, movie: str) -> dict[int, np.ndarray]:
    """{shot: [k, 4] x1,y1,x2,y2 as frame fractions} from the img_1 cast boxes of one movie."""
    out: dict[int, list[list[float]]] = {}
    for c in json.loads((ann_dir / f"{movie}.json").read_text()).get("cast") or []:
        bb = (c.get("body") or {}).get("bbox")
        if c.get("img_idx") != 1 or not bb or not c.get("resolution"):
            continue
        w, h = c["resolution"]
        x1, y1, x2, y2 = bb
        out.setdefault(c["shot_idx"], []).append([max(0, min(x1, w)) / w, max(0, min(y1, h)) / h,
                                                   max(0, min(x2, w)) / w, max(0, min(y2, h)) / h])
    return {s: np.array(v) for s, v in out.items()}


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU of every box in a [n,4] with every box in b [m,4]."""
    lt, rb = np.maximum(a[:, None, :2], b[None, :, :2]), np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.clip(rb - lt, 0, None).prod(2)
    area = lambda x: (x[:, 2] - x[:, 0]) * (x[:, 3] - x[:, 1])  # noqa: E731
    return inter / (area(a)[:, None] + area(b)[None] - inter + 1e-9)


def load_detector(boxes_dir: Path, movie: str) -> dict[int, np.ndarray]:
    z = np.load(boxes_dir / f"{movie}.npz")
    return {int(s): z["boxes"][z["offsets"][i]:z["offsets"][i + 1]] for i, s in enumerate(z["shots"])}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--boxes-dir", required=True, type=Path)
    ap.add_argument("--ann-dir", required=True, type=Path)
    ap.add_argument("--out", required=True)
    ap.add_argument("--movies", nargs="+", default=None)
    ap.add_argument("--scores", type=float, nargs="+", default=[0.3, 0.5, 0.7])
    a = ap.parse_args()

    movies = a.movies or sorted(p.stem for p in a.boxes_dir.glob("tt*.npz"))
    rows = []
    for sc in a.scores:
        tp = n_ann = m_det = n_det = 0
        share_m, share_d, cnt_eq, none, n_shots = [], [], 0, 0, 0
        for movie in movies:
            ann, det = movienet_boxes(a.ann_dir, movie), load_detector(a.boxes_dir, movie)
            for shot, gt in ann.items():
                if shot not in det:
                    continue
                db = det[shot][det[shot][:, 4] >= sc][:, :4]
                n_shots += 1
                n_ann += len(gt)
                n_det += len(db)
                if len(db):
                    m = iou_matrix(gt, db) >= 0.5
                    tp += int(m.any(1).sum())
                    m_det += int(m.any(0).sum())
                share = lambda b: ((b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])).max() if len(b) else 0.0  # noqa: E731
                share_m.append(share(gt))
                share_d.append(share(db))
                cnt_eq += len(gt) == len(db)
                none += len(db) == 0
        sm, sd = np.array(share_m), np.array(share_d)
        rows.append({"score": sc, "movies": len(movies), "shots": n_shots, "movienet_boxes": n_ann, "detector_boxes": n_det,
                     "recall": tp / n_ann, "matched": m_det / max(n_det, 1), "share_corr": float(np.corrcoef(sm, sd)[0, 1]),
                     "share_mae": float(np.abs(sm - sd).mean()), "count_eq": cnt_eq / n_shots, "det_none": none / n_shots})
    df = pd.DataFrame(rows)
    df.to_csv(a.out, index=False, float_format="%.4f")
    print(df.to_string(index=False, float_format=lambda v: f"{v:.3f}"))


if __name__ == "__main__":
    main()
