#!/usr/bin/env python3
"""Task 6 step 1: tune the pair MLP on DINO with VAL ROC-AUC only (test is never scored here).

Usage:
  python3 -I scripts/models/tune_pair_mlp.py --pairs data/pairs.csv --features-root features --features dino \
      --out results/tuning_dino.csv [--seeds 0 1 --epochs 20]

Grid: lr {1e-4, 3e-4} x dropout {0.3, 0.5} x wd {0.01, 0.1} x hidden {64, 256}, plus a logistic regression (hidden 0) per
lr x wd as the least-overfit floor. Each config runs --seeds seeds; the config score is the mean over seeds of the best-epoch
val AUC (epoch picked on val by train_pair_mlp.fit). Resumable: configs already in --out are skipped.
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

FIELDS = ["hidden", "dropout", "lr", "wd", "seed", "best_epoch", "val_auc", "train_auc_at_best", "val_loss_at_best", "seconds"]


def grid() -> list[tuple[int, float, float, float]]:
    mlp = itertools.product((64, 256), (0.3, 0.5), (1e-4, 3e-4), (0.01, 0.1))
    lin = itertools.product((0,), (0.0,), (1e-4, 3e-4), (0.01, 0.1))  # dropout unused by the linear model
    return list(mlp) + list(lin)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--features-root", required=True, type=Path)
    ap.add_argument("--features", nargs="+", required=True)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=256)
    a = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    d = prepare(a.pairs, a.features_root, a.features, dev)
    done = set()
    if a.out.exists():
        done = {(int(r["hidden"]), float(r["dropout"]), float(r["lr"]), float(r["wd"]), int(r["seed"])) for r in csv.DictReader(open(a.out))}
    new_file = not a.out.exists()
    with open(a.out, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new_file:
            w.writeheader()
        for hidden, dropout, lr, wd in grid():
            for seed in a.seeds:
                if (hidden, dropout, lr, wd, seed) in done:
                    continue
                t0 = time.time()
                _, curves, best = fit(d, hidden, dropout, lr, wd, a.epochs, a.batch_size, seed, eval_splits=("train", "val"), verbose=False)
                at = {c["split"]: c for c in curves if c["epoch"] == best["epoch"]}
                row = {"hidden": hidden, "dropout": dropout, "lr": lr, "wd": wd, "seed": seed, "best_epoch": best["epoch"],
                       "val_auc": f"{best['auc']:.4f}", "train_auc_at_best": f"{at['train']['auc']:.4f}",
                       "val_loss_at_best": f"{at['val']['loss']:.4f}", "seconds": f"{time.time() - t0:.0f}"}
                w.writerow(row)
                f.flush()
                print(row, flush=True)

    rows = list(csv.DictReader(open(a.out)))
    cfg: dict[tuple, list[dict]] = {}
    for r in rows:
        cfg.setdefault((int(r["hidden"]), float(r["dropout"]), float(r["lr"]), float(r["wd"])), []).append(r)
    ranked = sorted(cfg.items(), key=lambda kv: -np.mean([float(r["val_auc"]) for r in kv[1]]))
    print("\nrank  hidden dropout lr      wd     val_auc (mean of seeds)  best_epochs  train_auc")
    for i, (k, rs) in enumerate(ranked, 1):
        print(f"{i:4d}  {k[0]:6d} {k[1]:7.1f} {k[2]:.0e} {k[3]:.2f}  {np.mean([float(r['val_auc']) for r in rs]):.4f}  "
              f"{[int(r['best_epoch']) for r in rs]}  {np.mean([float(r['train_auc_at_best']) for r in rs]):.3f}")


if __name__ == "__main__":
    main()
