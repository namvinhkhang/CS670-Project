#!/usr/bin/env python3
"""Task 11 learning curve: val and test accuracy of the pair MLP trained on 25%, 50% and 100% of the 190 train movies.

Usage:
  python3 -I scripts/models/learning_curve.py --pairs data/pairs.csv --lc-dir results/task11 --full-dir results \
      --out results/learning_curve.csv [--boot 1000 --seed 0]

Runs (written by run_followups.sh lcurve): preds_<fam>[_fb]_lc<pct>s<subset>_<seed>.csv for pct 25, 50 and subset seeds 0 to 2 (nested
subsets of one permutation per subset seed); 100% is the task 6 run preds_<fam>[_fb]_<seed>.csv. Every run is a 5-seed ensemble
(mean logit), cutoff = max balanced accuracy on val pairs (evaluate.py rule). Columns: val AUC and test AUC / balanced accuracy per
subset seed, and for each family and setting the paired test difference 100% minus 50% and 50% minus 25% (each averaged over the 3
subset seeds) with a 95% CI from resampling test movies. Nothing is chosen from these numbers.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path[:0] = [str(d) for d in Path(__file__).resolve().parents[1].iterdir() if d.is_dir()]  # python -I drops the script dir from sys.path
from evaluate import auc, bal_acc, load_model, val_cutoff  # noqa: E402

FAMILIES = ["dino", "dino_clip", "qwen"]
SETTINGS = {"plain": "", "fb": "_fb"}
PCTS = [25, 50]
SUBSETS = [0, 1, 2]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--lc-dir", required=True, type=Path)
    ap.add_argument("--full-dir", required=True, type=Path)
    ap.add_argument("--out", required=True)
    ap.add_argument("--families", nargs="+", default=FAMILIES, help="run-name stems (task 16: qwen8b)")
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    d = pd.read_csv(a.pairs)
    y = d.label.to_numpy()
    val = ((d.split == "val") & (d.main == 1)).to_numpy()
    test = ((d.split == "test") & (d.main == 1)).to_numpy()
    movie = d.movie.to_numpy()
    test_idx = np.where(test)[0]
    movies = sorted(set(movie[test_idx]))
    by_movie = {m: test_idx[movie[test_idx] == m] for m in movies}
    rng = np.random.default_rng(a.seed)  # one generator: a new one per draw would repeat the same resample
    resamples = [np.concatenate([by_movie[m] for m in rng.choice(movies, len(movies))]) for _ in range(a.boot)]
    assert a.boot < 2 or not np.array_equal(resamples[0], resamples[1]), "bootstrap resamples are identical"
    # the same resamples for every run, so differences between fractions are paired

    rows, diffs = [], []
    for fam in a.families:
        for setting, sfx in SETTINGS.items():
            runs: dict[int, list[np.ndarray]] = {}
            for pct in PCTS:
                runs[pct] = [load_model(f"x={a.lc_dir}/preds_{fam}{sfx}_lc{pct}s{s}_?.csv", len(d))[1] for s in SUBSETS]
            runs[100] = [load_model(f"x={a.full_dir}/preds_{fam}{sfx}_?.csv", len(d))[1]]
            for pct, scores in runs.items():
                for k, sc in enumerate(scores):
                    cut = val_cutoff(sc[val], y[val])
                    rows.append({"family": fam, "setting": setting, "pct": pct, "subset": k if pct < 100 else "all",
                                 "val_auc": auc(sc[val], y[val]), "test_auc": auc(sc[test], y[test]),
                                 "test_bal": bal_acc(sc[test], y[test], cut)})
            for hi, lo in ((100, 50), (50, 25)):
                point = np.mean([auc(s[test], y[test]) for s in runs[hi]]) - np.mean([auc(s[test], y[test]) for s in runs[lo]])
                boot = [np.mean([auc(s[i], y[i]) for s in runs[hi]]) - np.mean([auc(s[i], y[i]) for s in runs[lo]]) for i in resamples]
                lo_ci, hi_ci = np.percentile(boot, [2.5, 97.5])
                diffs.append({"family": fam, "setting": setting, "pct": f"{hi}-{lo}", "subset": "mean",
                              "test_auc_diff": point, "diff_lo": lo_ci, "diff_hi": hi_ci})
    out = pd.concat([pd.DataFrame(rows), pd.DataFrame(diffs)], ignore_index=True)
    out.to_csv(a.out, index=False, float_format="%.4f")
    summ = pd.DataFrame(rows).groupby(["family", "setting", "pct"])[["val_auc", "test_auc", "test_bal"]].agg(["mean", "min", "max"])
    print(summ.round(4).to_string())
    print(pd.DataFrame(diffs).round(4).to_string(index=False))
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
