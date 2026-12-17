#!/usr/bin/env python3
"""Task 13 B1: is part of the error a cross-movie scale problem (one cutoff and one score scale for all movies)?

Usage:
  /home/jerry/miniconda3/envs/movienet/bin/python -I scripts/analysis/further_b1.py --root . --out results/further_b1.md \
      [--readings results/further_b1_readings.md]

Per model, on test main pairs (64 movies):
  pooled AUC against the mean of per-movie AUCs (every test movie has both classes); within minus pooled with a movie-bootstrap CI.
  Per-movie balanced accuracy at the global (val) cutoff: mean, sd, 10th and 90th percentile.
  Oracle bound (uses test labels, descriptive only): each movie gets its own cutoff, cross-fitted inside the movie. Its anchor scenes are
  split at random into two halves (seed 0), the cutoff that maximizes balanced accuracy on one half is applied to the other, and back.
  Reported as pooled balanced accuracy with these per-movie cutoffs minus pooled balanced accuracy with the global cutoff, on the same pairs.
Reading: within-movie AUC much higher than pooled means scores shift between movies, so one cutoff and one scale lose accuracy (what
centering, the `_fbc` rows, partly fixes).
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path[:0] = [str(d) for d in Path(__file__).resolve().parents[1].iterdir() if d.is_dir()]  # python -I drops the script dir from sys.path
from evaluate import auc, bal_acc, md, val_cutoff  # noqa: E402
from further_common import CORE, ci, cutoffs, fmt, load_models, load_pairs, movie_resamples, readings  # noqa: E402

MODELS = CORE + ["dino_clip_fbc", "qwen_fbc"]


def own_cutoff_pred(sc: np.ndarray, y: np.ndarray, movie: np.ndarray, half: np.ndarray) -> np.ndarray:
    """Same/different calls with a per-movie cutoff fitted on the other half of the movie's anchor scenes."""
    pred = np.zeros(len(sc), dtype=bool)
    for m in np.unique(movie):
        for h in (0, 1):
            fit, use = (movie == m) & (half != h), (movie == m) & (half == h)
            if use.any():
                pred[use] = sc[use] >= val_cutoff(sc[fit], y[fit])
    return pred


def bal_pred(pred: np.ndarray, y: np.ndarray) -> float:
    return float((pred[y == 1].mean() + (~pred[y == 0]).mean()) / 2)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--readings", type=Path, default=None)
    a = ap.parse_args()

    d = load_pairs(a.root)
    models = load_models(a.root, MODELS, len(d))
    cuts = cutoffs(models, d)
    t = d[(d.split == "test").to_numpy() & (d.main == 1).to_numpy()].reset_index(drop=True)
    rows_t = np.flatnonzero((d.split == "test").to_numpy() & (d.main == 1).to_numpy())
    y, movie = t.label.to_numpy(), t.movie.to_numpy()
    assert all(0 < y[movie == m].mean() < 1 for m in np.unique(movie)), "a test movie lacks one class"
    rng = np.random.default_rng(0)  # random half per anchor scene, the same for every model
    scenes = t[["movie", "scene_a"]].drop_duplicates()
    half_of = dict(zip(zip(scenes.movie, scenes.scene_a), rng.integers(0, 2, len(scenes))))
    half = np.array([half_of[k] for k in zip(t.movie, t.scene_a)])
    res = movie_resamples(np.arange(len(t)), movie)
    movies = np.unique(movie)
    n_rows = pd.Series(movie).value_counts()

    out = []
    for nm in MODELS:
        sc = models[nm][rows_t]
        assert not np.isnan(sc).any(), f"{nm}: unscored test pairs"
        per_auc = {m: auc(sc[movie == m], y[movie == m]) for m in movies}
        per_bal = np.array([bal_acc(sc[movie == m], y[movie == m], cuts[nm]) for m in movies])
        own = own_cutoff_pred(sc, y, movie, half)
        glob = sc >= cuts[nm]
        # within minus pooled per resample: mean per-movie AUC weighted by how often each movie was drawn, minus pooled AUC of the drawn rows
        gap_b, gain_b = [], []
        for r in res:
            draws = pd.Series(movie[r]).value_counts() / n_rows[pd.Series(movie[r]).value_counts().index]
            gap_b.append(float((draws * pd.Series(per_auc)[draws.index]).sum() / draws.sum()) - auc(sc[r], y[r]))
            gain_b.append(bal_pred(own[r], y[r]) - bal_pred(glob[r], y[r]))
        pooled, within = auc(sc, y), float(np.mean(list(per_auc.values())))
        gain = bal_pred(own, y) - bal_pred(glob, y)
        out.append({"model": nm, "pooled_auc": pooled, "within_auc": within, "gap": within - pooled, **dict(zip(("gap_lo", "gap_hi"), ci(gap_b))),
                    "pooled_bal": bal_pred(glob, y), "movie_bal_mean": per_bal.mean(), "movie_bal_sd": per_bal.std(ddof=1),
                    "movie_bal_p10": np.percentile(per_bal, 10), "movie_bal_p90": np.percentile(per_bal, 90),
                    "own_cut_bal": bal_pred(own, y), "gain": gain, **dict(zip(("gain_lo", "gain_hi"), ci(gain_b)))})
        print(f"{nm:14s} pooled {pooled:.4f} within {within:.4f} gain own cutoff {gain:+.4f}")
    tab = pd.DataFrame(out)
    tab.to_csv(a.out.with_suffix(".csv"), index=False, float_format="%.4f")

    show = pd.DataFrame({"pooled AUC": tab.pooled_auc.map("{:.3f}".format), "mean per-movie AUC": tab.within_auc.map("{:.3f}".format),
                         "within minus pooled": [fmt(x, lo, hi, True) for x, lo, hi in zip(tab.gap, tab.gap_lo, tab.gap_hi)],
                         "pooled bal": tab.pooled_bal.map("{:.3f}".format),
                         "per-movie bal mean (sd)": [f"{m:.3f} ({s:.3f})" for m, s in zip(tab.movie_bal_mean, tab.movie_bal_sd)],
                         "per-movie bal p10 to p90": [f"{lo:.3f} to {hi:.3f}" for lo, hi in zip(tab.movie_bal_p10, tab.movie_bal_p90)],
                         "bal, own cutoff per movie": tab.own_cut_bal.map("{:.3f}".format),
                         "own minus global cutoff": [fmt(x, lo, hi, True) for x, lo, hi in zip(tab.gain, tab.gain_lo, tab.gain_hi)]})
    show.index = tab.model
    lines = ["# B1: cross-movie scale problem (test, main pairs, 64 movies, 33,268 pairs)", "",
             "Planned in advance (tasks.md 13 B1). Pooled AUC ranks all test pairs together; per-movie AUC ranks pairs inside one movie, then the "
             "mean over movies. Balanced accuracy uses each model's val cutoff. `own cutoff per movie` is an ORACLE bound that uses test labels: "
             "per movie, anchor scenes split at random into two halves, the best cutoff of one half applied to the other (cross-fitted). "
             "95% CIs from 1,000 movie resamples. `_fbc` = per-movie centering (transductive ablation).", ""]
    lines += readings(a.readings)
    lines += ["## Pooled against per-movie", "", md(show), ""]
    a.out.write_text("\n".join(lines))
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
