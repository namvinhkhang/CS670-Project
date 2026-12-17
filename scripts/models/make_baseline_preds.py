#!/usr/bin/env python3
"""Write the untrained baselines as score files in the same format as train_pair_mlp.py (pair_id, score), so evaluate.py
can compare them with the learned models on identical pairs.

Usage:
  python3 -I scripts/models/make_baseline_preds.py --pairs data/pairs.csv --hist data/pair_hist.csv --features-root features \
      --vlm results/vlm_scores.csv --out-dir results
Writes preds_base_dino_cos.csv (cosine of DINO features), preds_base_hist.csv (HSV histogram intersection) and
preds_base_vlm.csv (zero-shot Qwen3-VL, only the pairs of the VLM subsample, which covers all test pairs).
With --cos-families F1 F2 ... it writes only preds_base_<F>_cos.csv for those feature families (task 11: clip, clip_full).
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = [str(d) for d in Path(__file__).resolve().parents[1].iterdir() if d.is_dir()]  # python -I drops the script dir from sys.path
from baselines import cosine_scores  # noqa: E402


def write(path: Path, score: np.ndarray) -> None:
    ids = np.where(~np.isnan(score))[0]
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["pair_id", "score"])
        w.writerows(zip(ids.tolist(), [f"{score[i]:.5f}" for i in ids]))
    print(f"{path}: {len(ids)} pairs")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--hist", required=True)
    ap.add_argument("--features-root", required=True, type=Path)
    ap.add_argument("--vlm", nargs="+", default=None, help="VLM score file(s); several (task 14: one per keyframe) are averaged per pair")
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--cos-families", nargs="+", default=None, help="only write cosine files for these families")
    ap.add_argument("--vlm-name", default="vlm", help="task 13: preds_base_<name>.csv for another VLM (e.g. vlm4b)")
    ap.add_argument("--only-vlm", action="store_true", help="write only the VLM file")
    a = ap.parse_args()
    rows = list(csv.DictReader(open(a.pairs)))
    a.out_dir.mkdir(parents=True, exist_ok=True)
    if a.cos_families:
        for fam in a.cos_families:
            write(a.out_dir / f"preds_base_{fam}_cos.csv", cosine_scores(rows, a.features_root / fam))
        return
    if not a.only_vlm:
        write(a.out_dir / "preds_base_dino_cos.csv", cosine_scores(rows, a.features_root / "dino"))
        hist = list(csv.DictReader(open(a.hist)))
        assert len(hist) == len(rows)
        write(a.out_dir / "preds_base_hist.csv", np.array([float(h["hist_sim"]) for h in hist]))
    if not a.vlm:
        return
    per_file = []
    for path in a.vlm:
        v = np.full(len(rows), np.nan)
        for r in csv.DictReader(open(path)):
            v[int(r["pair_id"])] = float(r["score"])
        per_file.append(v)
    assert all((np.isnan(v) == np.isnan(per_file[0])).all() for v in per_file), "VLM score files must cover the same pairs"
    write(a.out_dir / f"preds_base_{a.vlm_name}.csv", np.mean(per_file, axis=0))


if __name__ == "__main__":
    main()
