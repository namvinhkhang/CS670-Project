#!/usr/bin/env python3
"""Untrained baselines: random, and thresholded similarity (cosine of frozen features, or HSV histogram intersection).

Usage:
  python3 -I scripts/baselines.py --pairs data/pairs.csv --hist data/pair_hist.csv --features-root features \
      --out results/baselines.csv [--seed 0]

Rule: predict "same scene" when score >= cutoff. The cutoff is chosen on VAL main-set pairs only (maximizes balanced
accuracy along the ROC curve) and then applied unchanged to test. Scores: cosine of L2-normalized features (dino, clip,
qwen, place) or hist_sim from data/pair_hist.csv. Random = uniform scores, cutoff 0.5.
Rows per (score, subset, split, tier): `all` = every movie, `place` = only movies that have place features, so place
is compared with the other scores on identical pairs. Tiers: `all` (every main pair), `neighbor`, `far` (all positives
against that tier's negatives, so the positive half is the same in each row) and `other_movie` (reference, main=0).
bal_acc = (TPR + TNR) / 2 and equals accuracy on the balanced `all` rows. auc = ROC-AUC. Cutoff is the val one.
"""
import argparse
import csv
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve


def cosine_scores(rows: list[dict], feat_dir: Path) -> np.ndarray:
    """Cosine similarity of the two shots of every pair (NaN where a movie has no features in feat_dir)."""
    cache: dict[str, tuple[np.ndarray, dict[int, int]]] = {}

    def get(movie: str):
        if movie not in cache:
            f_path, s_path = feat_dir / f"{movie}.npy", feat_dir / f"{movie}.shots.npy"
            if not (f_path.exists() and s_path.exists()):
                cache[movie] = None
            else:
                f = np.load(f_path).astype(np.float64)
                f /= np.linalg.norm(f, axis=1, keepdims=True)  # normalize at use time, features are saved raw
                cache[movie] = (f, {int(s): i for i, s in enumerate(np.load(s_path))})
        return cache[movie]

    out = np.full(len(rows), np.nan)
    for i, r in enumerate(rows):
        (ma, na), (mb, nb) = (r[k].split("/") for k in ("path_a", "path_b"))
        ea, eb = get(ma), get(mb)
        if ea is None or eb is None:
            continue
        out[i] = ea[0][ea[1][int(na[5:9])]] @ eb[0][eb[1][int(nb[5:9])]]
    return out


def val_cutoff(score: np.ndarray, label: np.ndarray) -> float:
    """Cutoff maximizing balanced accuracy (TPR + 1 - FPR) / 2 on the given pairs; predict same when score >= cutoff."""
    fpr, tpr, thr = roc_curve(label, score)
    return float(thr[np.argmax(tpr - fpr)])


def metrics(score: np.ndarray, label: np.ndarray, cutoff: float) -> tuple[float, float]:
    pred = score >= cutoff
    bal = (pred[label == 1].mean() + (~pred[label == 0]).mean()) / 2
    return float(bal), float(roc_auc_score(label, score))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--hist", required=True)
    ap.add_argument("--features-root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--features", nargs="+", default=["dino", "clip", "qwen", "place"])
    a = ap.parse_args()

    rows = list(csv.DictReader(open(a.pairs)))
    hist = list(csv.DictReader(open(a.hist)))
    assert len(hist) == len(rows) and all(h["pair_id"] == str(i) for i, h in enumerate(hist)), "pair_hist.csv != pairs.csv"
    label = np.array([int(r["label"]) for r in rows])
    main_set = np.array([r["main"] == "1" for r in rows])
    split = np.array([r["split"] for r in rows])
    tier = np.array([r["tier"] for r in rows])

    scores = {"random": np.random.default_rng(a.seed).random(len(rows)), "hist": np.array([float(h["hist_sim"]) for h in hist])}
    cutoffs_fixed = {"random": 0.5}
    for name in a.features:
        scores[name] = cosine_scores(rows, Path(a.features_root) / name)
    covered = ~np.isnan(scores["place"]) if "place" in scores else np.ones(len(rows), bool)  # place movies only
    print({k: int((~np.isnan(v)).sum()) for k, v in scores.items()}, "pairs scored")

    out_rows = []
    for name, sc in scores.items():
        for subset, in_sub in (("all", np.ones(len(rows), bool)), ("place", covered)):
            if subset == "place" and name in ("random", "place"):  # random has no place variant, place is already place-only
                continue
            in_sub = in_sub & ~np.isnan(sc)
            sel = in_sub & main_set & (split == "val")
            cut = cutoffs_fixed.get(name) or val_cutoff(sc[sel], label[sel])
            for sp in ("val", "test"):
                base = in_sub & (split == sp)
                pos = base & main_set & (label == 1)
                for t in ("all", "neighbor", "far", "other_movie"):
                    if t == "all":
                        neg_mask = base & main_set & (label == 0)
                    elif t == "other_movie":  # reference rows (main=0), positives are the main-set positives
                        neg_mask = base & ~main_set
                    else:
                        neg_mask = base & main_set & (tier == t)
                    m = pos | neg_mask
                    if neg_mask.sum() == 0 or pos.sum() == 0:
                        continue
                    bal, auc = metrics(sc[m], label[m], cut)
                    out_rows.append([name, subset, sp, t, int(pos.sum()), int(neg_mask.sum()), f"{cut:.4f}", f"{bal:.4f}", f"{auc:.4f}"])

    with open(a.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["score", "subset", "split", "tier", "n_pos", "n_neg", "val_cutoff", "bal_acc", "auc"])
        w.writerows(out_rows)
    print(f"{'score':7s}{'subset':7s}{'split':6s}{'tier':12s}{'n_pos':>7s}{'n_neg':>7s}{'cutoff':>8s}{'bal_acc':>8s}{'auc':>7s}")
    for r in out_rows:
        if r[2] == "test":
            print(f"{r[0]:7s}{r[1]:7s}{r[2]:6s}{r[3]:12s}{r[4]:>7d}{r[5]:>7d}{r[6]:>8s}{r[7]:>8s}{r[8]:>7s}")


if __name__ == "__main__":
    main()
