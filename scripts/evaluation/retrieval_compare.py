#!/usr/bin/env python3
"""Paired retrieval differences between two retrieval.py runs on the SAME anchors (task 14: DINOv3 run minus the DINO v1 run).

Usage:
  python -I scripts/evaluation/retrieval_compare.py --a results/task14/v3/retrieval_v3.csv --b results/retrieval.csv \
      --pairs cos_dinov3:cos_dino mlp_dinov3_fb:mlp_dino_fb mlp_dinov3_clip_fb:mlp_dino_clip_fb --out results/task14/v3/retrieval_v3_vs_v1.md

Each pair `x:y` is column stem x of run a minus stem y of run b, per anchor. The anchors must be identical (asserted on movie, shot,
scene). CIs: 1,000 resamples of the test movies, the movie-weighted mean as in retrieval.py (anchors per movie are capped, not equal).
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path[:0] = [str(d) for d in Path(__file__).resolve().parents[1].iterdir() if d.is_dir()]  # python -I drops the script dir from sys.path
from evaluate import md  # noqa: E402
from retrieval import METRICS  # noqa: E402

NAMES = {"ap": "mAP", "hit1": "hit@1", "hit5": "hit@5", "hit10": "hit@10"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--pairs", nargs="+", required=True, metavar="STEM_A:STEM_B")
    ap.add_argument("--out", required=True)
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    da, db = pd.read_csv(a.a), pd.read_csv(a.b)
    key = ["movie", "shot", "scene"]
    assert da[key].equals(db[key]), "the two runs must have identical anchors in the same order"
    code = pd.factorize(da.movie)[0]
    cnt = np.bincount(code).astype(float)
    rng = np.random.default_rng(a.seed)  # one generator before the loop (lesson: never re-create it per resample)
    idx = rng.integers(0, len(cnt), (a.boot, len(cnt)))
    assert not (idx[0] == idx[1]).all(), "bootstrap resamples must differ"
    rows = []
    for pair in a.pairs:
        x, y = pair.split(":")
        row = {}
        for k in METRICS:
            diff = da[f"{x}__{k}"].to_numpy() - db[f"{y}__{k}"].to_numpy()
            sums = np.bincount(code, weights=diff)
            boot = sums[idx].sum(1) / cnt[idx].sum(1)
            lo, hi = np.percentile(boot, [2.5, 97.5])
            pt = diff.mean()
            assert lo <= pt <= hi, f"{pair} {k}: point {pt} outside its CI [{lo}, {hi}]"
            row[NAMES[k]] = f"{pt:+.3f} [{lo:+.3f}, {hi:+.3f}]"
        rows.append(row)
    t = pd.DataFrame(rows, index=pd.Index([f"{x} (a) - {y} (b)" for x, y in (p.split(":") for p in a.pairs)], name="difference"))
    out = ["# Retrieval: paired differences between two runs", "",
           f"a = `{a.a}`, b = `{a.b}`, {len(da)} identical anchors on {len(cnt)} test movies. Per-anchor difference, mean over anchors, "
           f"95% CI from {a.boot} resamples of the movies.", "", md(t), ""]
    Path(a.out).write_text("\n".join(out))
    print("\n".join(out))


if __name__ == "__main__":
    main()
