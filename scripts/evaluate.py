#!/usr/bin/env python3
"""Evaluate prediction files on the test movies: overall and per tier, bootstrap CIs by movie, paired differences, and the
near-identical sweep.

Usage:
  python3 -I scripts/evaluate.py --pairs data/pairs.csv --hist data/pair_hist.csv \
      --preds results/preds_dino_0.csv results/preds_clip_0.csv --out results/eval.csv [--boot 1000 --seed 0]

Each preds file (from train_pair_mlp.py: pair_id, score) is one model, named by its file stem. Rule: predict "same scene" when
score >= cutoff, with the cutoff chosen on VAL main-set pairs only (max balanced accuracy). Reports on TEST:
  slice `all`, `neighbor`, `far` (all positives against that tier's negatives), `other_movie` (reference, main=0);
  `ni_<cutoff>`: all pairs minus the different-scene pairs flagged near-identical at that cutoff of the sweep, with the
  number of flagged negatives removed, for every cutoff column in --hist (nothing is picked by test accuracy);
each with balanced accuracy, ROC-AUC and 95% bootstrap CIs (resample test MOVIES with replacement, --boot times, all models
on the same resamples). With 2 or more preds files, `diff_vs_<first>` rows give the paired difference of the others minus
the first, with CI from the same resamples. Slices by scene length, shot scale, etc. are added in task 7.
"""
import argparse
import csv
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve


def bal_acc(score: np.ndarray, y: np.ndarray, cut: float) -> float:
    pred = score >= cut
    return float((pred[y == 1].mean() + (~pred[y == 0]).mean()) / 2)


def auc(score: np.ndarray, y: np.ndarray) -> float:
    return float(roc_auc_score(y, score)) if 0 < y.sum() < len(y) else float("nan")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--hist", required=True)
    ap.add_argument("--preds", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    rows = list(csv.DictReader(open(a.pairs)))
    hist = list(csv.DictReader(open(a.hist)))
    assert len(hist) == len(rows), "pair_hist.csv does not match pairs.csv"
    n = len(rows)
    label = np.array([int(r["label"]) for r in rows])
    main_set = np.array([r["main"] == "1" for r in rows])
    split = np.array([r["split"] for r in rows])
    tier = np.array([r["tier"] for r in rows])
    movie = np.array([r["movie"] for r in rows])
    ni_cols = [c for c in hist[0] if c.startswith("ni_")]
    ni = {c: np.array([int(h[c]) for h in hist], bool) for c in ni_cols}

    # slices: name -> mask over all pairs (test only)
    test = split == "test"
    slices = {"all": test & main_set, "neighbor": test & main_set & ((label == 1) | (tier == "neighbor")),
              "far": test & main_set & ((label == 1) | (tier == "far")), "other_movie": test & ((label == 1) & main_set | ~main_set)}
    for c in ni_cols:
        slices[c] = test & main_set & ~ni[c]
    kept_neg = {c: int((test & main_set & ni[c]).sum()) for c in ni_cols}  # flagged negatives removed per cutoff

    models, cuts = {}, {}
    for p in a.preds:
        s = np.full(n, np.nan)
        for r in csv.DictReader(open(p)):
            s[int(r["pair_id"])] = float(r["score"])
        name = Path(p).stem
        models[name] = s
        v = main_set & (split == "val") & ~np.isnan(s)
        fpr, tpr, thr = roc_curve(label[v], s[v])
        cuts[name] = float(thr[np.argmax(tpr - fpr)])

    # bootstrap over test movies: draw movies with replacement, pool their pairs, recompute every metric
    test_movies = sorted(set(movie[test]))
    by_movie = {m: np.where(test & (movie == m))[0] for m in test_movies}
    rng = np.random.default_rng(a.seed)
    names = list(models)
    boot = {(nm, sl, met): [] for nm in names for sl in slices for met in ("bal", "auc")}
    for _ in range(a.boot):
        idx = np.concatenate([by_movie[m] for m in rng.choice(test_movies, size=len(test_movies))])
        for sl, mask in slices.items():
            sub = idx[mask[idx]]
            for nm in names:
                s = models[nm][sub]
                ok = ~np.isnan(s)
                boot[(nm, sl, "bal")].append(bal_acc(s[ok], label[sub][ok], cuts[nm]) if ok.any() else np.nan)
                boot[(nm, sl, "auc")].append(auc(s[ok], label[sub][ok]) if ok.any() else np.nan)
    ci = lambda v: tuple(np.nanpercentile(v, [2.5, 97.5]))

    out = []
    for nm in names:
        for sl, mask in slices.items():
            m = mask & ~np.isnan(models[nm])
            s, y = models[nm][m], label[m]
            if len(y) == 0 or y.sum() in (0, len(y)):
                continue
            b, u = bal_acc(s, y, cuts[nm]), auc(s, y)
            (bl, bh), (ul, uh) = ci(boot[(nm, sl, "bal")]), ci(boot[(nm, sl, "auc")])
            out.append([nm, sl, int(y.sum()), int((1 - y).sum()), kept_neg.get(sl, ""), f"{cuts[nm]:.4f}",
                        f"{b:.4f}", f"{bl:.4f}", f"{bh:.4f}", f"{u:.4f}", f"{ul:.4f}", f"{uh:.4f}"])
    for nm in names[1:]:  # paired difference vs the first model, same resamples
        for sl in slices:
            cells = []
            for met in ("bal", "auc"):
                d = np.array(boot[(nm, sl, met)]) - np.array(boot[(names[0], sl, met)])
                lo, hi = ci(d)
                cells += [f"{np.nanmean(d):.4f}", f"{lo:.4f}", f"{hi:.4f}"]
            out.append([f"diff_{nm}_minus_{names[0]}", sl, "", "", "", "", *cells])
    hdr = ["model", "slice", "n_pos", "n_neg", "ni_removed_neg", "val_cutoff", "bal_acc", "bal_lo", "bal_hi", "auc", "auc_lo", "auc_hi"]
    with open(a.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(hdr)
        w.writerows(out)
    print(f"test movies {len(test_movies)}, boot {a.boot}")
    for r in out:
        if r[1] in ("all", "neighbor", "far", "other_movie") or r[1].startswith("ni_"):
            print(f"{r[0][:34]:34s}{r[1]:12s}{str(r[2]):>6s}{str(r[3]):>6s} rm {str(r[4]):>5s} bal {r[6]:>7s} [{r[7]},{r[8]}] auc {r[9]:>7s} [{r[10]},{r[11]}]")


if __name__ == "__main__":
    main()
