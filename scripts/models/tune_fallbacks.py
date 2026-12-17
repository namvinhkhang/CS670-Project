#!/usr/bin/env python3
"""Task 6 fallbacks: screen (a) pair-feature noise / dropout, (b) fresh train pairs every epoch, (c) per-movie centering, and
every combination of them, on DINO with VAL ROC-AUC only (test is never scored here).

Usage:
  python3 -I scripts/models/tune_fallbacks.py --pairs data/pairs.csv --features-root features --features dino \
      --out results/tuning_fallbacks_dino.csv [--seeds 0 1 --epochs 40]

The MLP stays at the frozen setting (hidden 256, dropout 0.5, lr 1e-4, wd 0.1). Factors: (a) in NONE_A + corruption options,
(b) fresh on/off, (c) center on/off, so 6 x 2 x 2 = 24 configs. Config score = mean over seeds of the best-epoch val AUC.
Resumable: runs already in --out are skipped. Centering uses unlabeled shots of the test movies, so configs with center=1 are a
separate ablation and never the default.
"""
import argparse
import csv
import itertools
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path[:0] = [str(d) for d in Path(__file__).resolve().parents[1].iterdir() if d.is_dir()]  # python -I drops the script dir from sys.path
from train_pair_mlp import fit, prepare  # noqa: E402

FIELDS = ["noise", "in_drop", "fresh", "center", "seed", "best_epoch", "val_auc", "train_auc_at_best", "val_loss_at_best", "seconds"]
CORRUPTION = [(0.0, 0.0), (0.5, 0.0), (1.0, 0.0), (0.0, 0.2), (0.0, 0.5), (0.5, 0.2)]  # (noise std, feature dropout)
HIDDEN, DROPOUT, LR, WD = 256, 0.5, 1e-4, 0.1  # frozen in task 6 step 1


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--features-root", required=True, type=Path)
    ap.add_argument("--features", nargs="+", required=True)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch-size", type=int, default=256)
    a = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    data = {c: prepare(a.pairs, a.features_root, a.features, dev, bool(c)) for c in (0, 1)}  # raw and centered features
    done = set()
    if a.out.exists() and a.out.stat().st_size > 0:
        done = {(float(r["noise"]), float(r["in_drop"]), int(r["fresh"]), int(r["center"]), int(r["seed"])) for r in csv.DictReader(open(a.out))}
    write_header = not (a.out.exists() and a.out.stat().st_size > 0)  # a 0-byte leftover file still needs its header
    with open(a.out, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if write_header:
            w.writeheader()
        for (noise, in_drop), fresh, center in itertools.product(CORRUPTION, (0, 1), (0, 1)):
            for seed in a.seeds:
                if (noise, in_drop, fresh, center, seed) in done:
                    continue
                t0 = time.time()
                _, curves, best = fit(data[center], HIDDEN, DROPOUT, LR, WD, a.epochs, a.batch_size, seed,
                                      eval_splits=("train", "val"), verbose=False, noise=noise, in_drop=in_drop, fresh=bool(fresh))
                at = {c["split"]: c for c in curves if c["epoch"] == best["epoch"]}
                row = {"noise": noise, "in_drop": in_drop, "fresh": fresh, "center": center, "seed": seed, "best_epoch": best["epoch"],
                       "val_auc": f"{best['auc']:.4f}", "train_auc_at_best": f"{at['train']['auc']:.4f}",
                       "val_loss_at_best": f"{at['val']['loss']:.4f}", "seconds": f"{time.time() - t0:.0f}"}
                w.writerow(row)
                f.flush()
                print(row, flush=True)

    rows = list(csv.DictReader(open(a.out)))
    cfg: dict[tuple, list[dict]] = {}
    for r in rows:
        cfg.setdefault((float(r["noise"]), float(r["in_drop"]), int(r["fresh"]), int(r["center"])), []).append(r)
    ranked = sorted(cfg.items(), key=lambda kv: -np.mean([float(r["val_auc"]) for r in kv[1]]))
    print("\nrank noise in_drop fresh center  val_auc  best_epochs  train_auc")
    for i, (k, rs) in enumerate(ranked, 1):
        print(f"{i:4d}  {k[0]:4.1f} {k[1]:6.1f} {k[2]:5d} {k[3]:6d}  {np.mean([float(r['val_auc']) for r in rs]):.4f}  "
              f"{[int(r['best_epoch']) for r in rs]}  {np.mean([float(r['train_auc_at_best']) for r in rs]):.3f}")


if __name__ == "__main__":
    main()
