#!/usr/bin/env python3
"""Self-check of the logic every reported number depends on. Exits non-zero on the first failure.

Usage:
  /home/jerry/miniconda3/envs/movienet/bin/python -I scripts/selfcheck.py --pairs data/pairs.csv --features-root features \
      --results results

1. val_cutoff and bal_acc on a tiny hand-made case.
2. fallback (b) sampler on the real train pool: every pair inside one train movie, positives in one scene (two different shots),
   negatives in another scene, 1:1 labels, about half the negatives from a neighbor scene.
3. headline test cells: recompute balanced accuracy and ROC-AUC of the 5-seed ensembles from the prediction files with
   sklearn (independent of evaluate.py) and compare with the `all` rows of eval_before_test.csv and eval_after_test.csv.
"""
import argparse
import csv
import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))  # python -I drops the script dir from sys.path
from evaluate import bal_acc, val_cutoff  # noqa: E402
from train_pair_mlp import build_pool, load_features, sample_fresh  # noqa: E402

# table name -> prediction files, per evaluation file (eval_after uses the `_fb` runs under the family names)
HEADLINE = {"eval_before_test.csv": {"dino": "preds_dino_?.csv", "dino_clip": "preds_dino_clip_?.csv", "qwen": "preds_qwen_?.csv",
                                     "vlm": "preds_base_vlm.csv"},
            "eval_after_test.csv": {"dino": "preds_dino_fb_?.csv", "dino_clip": "preds_dino_clip_fb_?.csv", "qwen": "preds_qwen_fb_?.csv"}}


def check_cutoff() -> None:
    y = np.array([0, 0, 1, 1])
    s = np.array([0.1, 0.3, 0.35, 0.8])
    assert val_cutoff(s, y) == 0.35, val_cutoff(s, y)  # the only cutoff with TPR 1 and FPR 0
    assert bal_acc(np.array([0.1, 0.4, 0.6, 0.8]), y, 0.5) == 1.0


def check_sampler(rows: list[dict], root: Path) -> None:
    _, index = load_features(root, ["dino"], rows)
    inv = {v: k for k, v in index.items()}
    scene = {**{(r["movie"], int(r["shot_a"])): int(r["scene_a"]) for r in rows},
             **{(r["movie_b"], int(r["shot_b"])): int(r["scene_b"]) for r in rows}}
    split = {r["movie"]: r["split"] for r in rows}
    ia, ib, y = sample_fresh(build_pool(rows, index), np.random.default_rng(0))
    a, b = [inv[i] for i in ia], [inv[i] for i in ib]
    assert all(split[x[0]] == "train" and x[0] == z[0] for x, z in zip(a, b)), "pair outside one train movie"
    assert all((scene[x] == scene[z] and x != z) == (lab == 1) for x, z, lab in zip(a, b, y)), "label does not match scenes"
    assert y.mean() == 0.5, y.mean()
    neighbor = np.mean([abs(scene[x] - scene[z]) == 1 for x, z, lab in zip(a, b, y) if lab == 0])
    assert 0.45 < neighbor < 0.55, neighbor
    print(f"sampler: {len(y)} pairs, neighbor share of negatives {neighbor:.3f}")


def check_headline(d: pd.DataFrame, results: Path) -> None:
    y = d.label.to_numpy()
    val = ((d.split == "val") & (d.main == 1)).to_numpy()
    test = ((d.split == "test") & (d.main == 1)).to_numpy()
    for table, models in HEADLINE.items():
        t = pd.read_csv(results / table).query("slice == 'all'").set_index("model")
        for name, pattern in models.items():
            files = sorted(glob.glob(str(results / pattern)))
            assert len(files) in (1, 5), (pattern, len(files))
            s = np.mean([pd.read_csv(f).set_index("pair_id").score.reindex(range(len(d))).to_numpy() for f in files], axis=0)
            v, m = val & ~np.isnan(s), test & ~np.isnan(s)
            bal, auc = bal_acc(s[m], y[m], val_cutoff(s[v], y[v])), roc_auc_score(y[m], s[m])
            assert abs(bal - t.loc[name, "bal"]) < 1e-4 and abs(auc - t.loc[name, "auc"]) < 1e-4, (table, name, bal, auc)
            print(f"{table} {name}: bal {bal:.4f} auc {auc:.4f} match")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--features-root", required=True, type=Path)
    ap.add_argument("--results", required=True, type=Path)
    a = ap.parse_args()
    check_cutoff()
    check_sampler(list(csv.DictReader(open(a.pairs))), a.features_root)
    check_headline(pd.read_csv(a.pairs), a.results)
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
