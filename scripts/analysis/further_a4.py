#!/usr/bin/env python3
"""Task 13 A4: why is CLIP weaker than DINO without training? Separation of same-scene and different-scene cosine per family and tier.

Usage:
  /home/jerry/miniconda3/envs/movienet/bin/python -I scripts/analysis/further_a4.py --root . --out results/further_a4.md \
      [--readings results/further_a4_readings.md]

Test pairs. Per untrained score (cosine of DINO, CLIP with its center crop, CLIP on the full frame, Qwen embedding, place; histogram
similarity) and negative tier (neighbor, far, other_movie as reference): mean and sd of the score on same-scene pairs and on the tier's
negatives, d' = (mean_pos - mean_neg) / sqrt((sd_pos^2 + sd_neg^2) / 2), and AUC, with 95% CIs from 1,000 movie resamples; then paired
AUC differences against DINO cosine on identical pairs. Place covers 18 test movies, compare it only with itself.
Reading: CLIP's cosine separating worse at every tier points to the features (or the crop, if clip_full closes the gap); a gap only in
balanced accuracy and not in AUC or d' would point to the cutoff.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path[:0] = [str(d) for d in Path(__file__).resolve().parents[1].iterdir() if d.is_dir()]  # python -I drops the script dir from sys.path
from evaluate import auc, md  # noqa: E402
from further_common import ci, fmt, load_models, load_pairs, movie_resamples, readings  # noqa: E402

SCORES = ["dino_cos", "clip_cos", "clip_full_cos", "qwen_cos", "place_cos", "hist"]
TIERS = ["neighbor", "far", "other_movie"]


def dprime(pos: np.ndarray, neg: np.ndarray) -> float:
    return float((pos.mean() - neg.mean()) / np.sqrt((pos.var(ddof=1) + neg.var(ddof=1)) / 2))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--readings", type=Path, default=None)
    a = ap.parse_args()

    d = load_pairs(a.root)
    sc = load_models(a.root, SCORES, len(d))
    y, tier, movie = d.label.to_numpy(), d.tier.to_numpy(), d.movie.to_numpy()
    test = (d.split == "test").to_numpy()
    res = movie_resamples(np.flatnonzero(test), movie)
    rows = []
    for t in TIERS:
        m = test & np.isin(tier, ["same_scene", t])
        for s in SCORES:
            mm = m & ~np.isnan(sc[s])

            def stats(r: np.ndarray) -> tuple[float, float, float]:
                k = r[mm[r]]
                v, yy = sc[s][k], y[k]
                return dprime(v[yy == 1], v[yy == 0]), auc(v, yy), auc(v, yy) - auc(sc["dino_cos"][k], yy)

            k = np.flatnonzero(mm)
            v, yy = sc[s][k], y[k]
            pt = stats(np.flatnonzero(mm))
            bs = np.array([stats(r) for r in res])
            row = {"tier": t, "score": s, "movies": len(set(movie[k])), "pairs": len(k), "mean_pos": v[yy == 1].mean(), "sd_pos": v[yy == 1].std(ddof=1),
                   "mean_neg": v[yy == 0].mean(), "sd_neg": v[yy == 0].std(ddof=1), "dprime": pt[0], "auc": pt[1], "auc_minus_dino": pt[2]}
            for j, kk in enumerate(("dprime", "auc", "auc_minus_dino")):
                row[f"{kk}_lo"], row[f"{kk}_hi"] = ci(bs[:, j])
            rows.append(row)
        print(f"{t}: done")
    tab = pd.DataFrame(rows)
    tab.to_csv(a.out.with_suffix(".csv"), index=False, float_format="%.4f")
    show = pd.DataFrame({"movies": tab.movies.to_numpy(), "pairs": tab.pairs.to_numpy(),
                         "same scene mean (sd)": [f"{m:.3f} ({s:.3f})" for m, s in zip(tab.mean_pos, tab.sd_pos)],
                         "negative mean (sd)": [f"{m:.3f} ({s:.3f})" for m, s in zip(tab.mean_neg, tab.sd_neg)],
                         "d'": [fmt(x, lo, hi) for x, lo, hi in zip(tab.dprime, tab.dprime_lo, tab.dprime_hi)],
                         "AUC": [fmt(x, lo, hi) for x, lo, hi in zip(tab.auc, tab.auc_lo, tab.auc_hi)],
                         "AUC minus DINO cosine": [fmt(x, lo, hi, True) if s != "dino_cos" else "" for x, lo, hi, s in
                                                   zip(tab.auc_minus_dino, tab.auc_minus_dino_lo, tab.auc_minus_dino_hi, tab.score)]},
                        index=[f"{t}, {s}" for t, s in zip(tab.tier, tab.score)])
    show.index.name = "tier, score"
    lines = ["# A4: separation of untrained similarity scores by family and tier (test pairs)", "",
             "Planned in advance (tasks.md 13 A4). Each row: all test same-scene pairs against the tier's negatives. d' is scale-free, so it "
             "compares families whose cosines live on different ranges. `clip_cos` = CLIP with its center crop (the default processor), "
             "`clip_full_cos` = CLIP on the full frame (task 11). 95% CIs from 1,000 movie resamples. Place: 18 test movies.", ""]
    lines += readings(a.readings)
    lines += ["## Separation by tier and score", "", md(show), ""]
    a.out.write_text("\n".join(lines))
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
