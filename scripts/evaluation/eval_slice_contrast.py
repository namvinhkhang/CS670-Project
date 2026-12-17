#!/usr/bin/env python3
"""Contrasts between two slice cells with movie-bootstrap CIs (task 7b follow-up): is cell A really lower than cell B?

Usage:
  python3 -I scripts/evaluation/eval_slice_contrast.py --pairs data/pairs.csv --hist data/pair_hist.csv --slices data/pair_slices_det.csv \
      --models "dino=results/preds_dino_fb_?.csv" ... vlm=results/preds_base_vlm.csv --out results/slice_contrast.csv [--boot 1000]

The cells of one table (e.g. wide+close and wide+wide) hold DIFFERENT pairs, so their separate CIs do not say whether the gap is
real. Here every resample draws test MOVIES with replacement once, and A minus B is computed on the same resample for every model,
so the CI of the difference accounts for movie-level correlation (cells share movies). Metric: balanced accuracy with each model's
val-chosen cutoff (as evaluate.py) and ROC-AUC. Contrasts, all on the cells of evaluate.py's slices:
  scale: wide+close against each other shot-scale pair of cells, and scale_diff against scale_same
  people: 3+3 against 1+1, 1+3 against 1+1, 1+3 against 3+3
25 contrasts per model are screened, so about one in twenty of the cells would exclude 0 by chance alone; the CI is not corrected.
--set story (task 11, needs story_a/story_b from story_slices.py): same-story against different-story negatives, inside each tier and overall.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path[:0] = [str(d) for d in Path(__file__).resolve().parents[1].iterdir() if d.is_dir()]
from evaluate import auc, bal_acc, build_slices, load_model, val_cutoff  # noqa: E402

CONTRASTS = ([("scale_wide+close", c) for c in ("scale_wide+wide", "scale_wide+medium", "scale_medium+medium", "scale_medium+close",
                                              "scale_close+close")]
             + [("scale_diff", "scale_same"), ("people_3+3", "people_1+1"), ("people_1+3", "people_1+1"), ("people_1+3", "people_3+3")])
SETS = {"scale_people": CONTRASTS,
        "story": [("neighbor_story_same", "neighbor_story_diff"), ("far_story_same", "far_story_diff"), ("story_same", "story_diff")]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--hist", required=True)
    ap.add_argument("--slices", required=True)
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--set", default="scale_people", choices=list(SETS))
    a = ap.parse_args()
    contrasts = SETS[a.set]

    d = pd.read_csv(a.pairs)
    h = pd.read_csv(a.hist)
    s = pd.read_csv(a.slices)
    d = pd.concat([d, h[[c for c in h.columns if c.startswith("ni_")] + ["hist_sim"]], s.drop(columns="pair_id")], axis=1)
    label = d.label.to_numpy()
    slices = build_slices(d, "test")
    models = dict(load_model(m, len(d)) for m in a.models)
    cuts = {}
    for nm, sc in models.items():  # cutoff on val main pairs only
        v = ((d.split == "val") & (d.main == 1)).to_numpy() & ~np.isnan(sc)
        cuts[nm] = val_cutoff(sc[v], label[v])
    cells = sorted({c for pair in contrasts for c in pair})

    def cell_metrics(nm: str, cell: str, idx: np.ndarray) -> tuple[float, float]:
        k = idx[slices[cell][0][idx]]
        k = k[~np.isnan(models[nm][k])]
        return bal_acc(models[nm][k], label[k], cuts[nm]), auc(models[nm][k], label[k])

    test_idx = np.where((d.split == "test").to_numpy())[0]
    movie = d.movie.to_numpy()
    movies = sorted(set(movie[test_idx]))
    by_movie = {m: test_idx[movie[test_idx] == m] for m in movies}
    point = {(nm, c): cell_metrics(nm, c, test_idx) for nm in models for c in cells}
    rng = np.random.default_rng(a.seed)
    boots: dict[tuple, list[tuple[float, float]]] = {}
    for _ in range(a.boot):
        idx = np.concatenate([by_movie[m] for m in rng.choice(movies, len(movies))])
        for nm in models:
            res = {c: cell_metrics(nm, c, idx) for c in cells}
            for ca, cb in contrasts:
                boots.setdefault((nm, ca, cb), []).append((res[ca][0] - res[cb][0], res[ca][1] - res[cb][1]))
    rows = []
    for nm in models:
        for ca, cb in contrasts:
            b = np.array(boots[(nm, ca, cb)])
            row = {"model": nm, "a": ca, "b": cb, "n_a": int(slices[ca][0].sum()), "n_b": int(slices[cb][0].sum())}
            for j, k in enumerate(("bal", "auc")):
                row[f"{k}_diff"] = point[(nm, ca)][j] - point[(nm, cb)][j]
                row[f"{k}_lo"], row[f"{k}_hi"] = np.nanpercentile(b[:, j], [2.5, 97.5])
            rows.append(row)
    pd.DataFrame(rows).to_csv(a.out, index=False, float_format="%.4f")
    print(f"{len(models)} models, {len(contrasts)} contrasts, boot {a.boot}, wrote {a.out}")


if __name__ == "__main__":
    main()
