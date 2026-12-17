#!/usr/bin/env python3
"""Self-check of the logic every reported number depends on. Exits non-zero on the first failure.

Usage:
  /home/jerry/miniconda3/envs/movienet/bin/python -I scripts/evaluation/selfcheck.py --pairs data/pairs.csv --features-root features \
      --results results

1. val_cutoff and bal_acc on a tiny hand-made case.
2. fallback (b) sampler on the real train pool: every pair inside one train movie, positives in one scene (two different shots),
   negatives in another scene, 1:1 labels, about half the negatives from a neighbor scene.
3. headline test cells: recompute balanced accuracy and ROC-AUC of the 5-seed ensembles from the prediction files with
   sklearn (independent of evaluate.py) and compare with the `all` rows of eval_before_test.csv and eval_after_test.csv.
4. learning-curve subsets (task 11): nested, the right size, train movies only.
5. with --train-shots (task 11, all train shots): the fresh-pair pool built from the shot list holds every shot of the
   pairs-based pool under the same scene, and only train movies.
6. PairMLP.set_scale (chunked mean and std of the pair features) equals mean and std of the full matrix; --channels widths and symmetry.
"""
import argparse
import csv
import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path[:0] = [str(d) for d in Path(__file__).resolve().parents[1].iterdir() if d.is_dir()]  # python -I drops the script dir from sys.path
from evaluate import bal_acc, val_cutoff  # noqa: E402
import torch  # noqa: E402
from train_pair_mlp import PairMLP, build_pool, load_features, sample_fresh, train_subset  # noqa: E402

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


def check_subsets(rows: list[dict]) -> None:
    train = {r["movie"] for r in rows if r["split"] == "train"}
    subs = [train_subset(rows, f, 0) for f in (0.25, 0.5, 1.0)]
    assert [len(x) for x in subs] == [round(f * len(train)) for f in (0.25, 0.5, 1.0)], [len(x) for x in subs]
    assert subs[0] <= subs[1] <= subs[2] == train, "subsets are not nested inside the train movies"
    assert train_subset(rows, 0.25, 1) != subs[0], "subset seed has no effect"
    print(f"learning-curve subsets: {[len(x) for x in subs]} movies, nested")


def check_shot_pool(rows: list[dict], shot_rows: list[dict]) -> None:
    # an index over every listed shot stands in for the features, so only the shot and scene bookkeeping is tested
    index = {(r["movie"], int(r["shot"])): i for i, r in enumerate(shot_rows)}
    index.update({k: len(index) + j for j, k in enumerate({(r[m], int(r[s])) for r in rows for m, s in
                                                             (("movie", "shot_a"), ("movie_b", "shot_b"))} - index.keys())})
    old, new = build_pool(rows, index), build_pool(rows, index, shot_rows)
    as_sets = lambda pool: [{(i, int(x)) for i, v in mp.scenes.items() for x in v} for mp in pool]  # noqa: E731
    assert len(old) == len(new) == len({r["movie"] for r in rows if r["split"] == "train"}), (len(old), len(new))
    assert all(o <= n for o, n in zip(as_sets(old), as_sets(new))), "a train-pair shot is missing or has another scene in the shot list"
    n_old, n_new = sum(len(mp.shots) for mp in old), sum(len(mp.shots) for mp in new)
    print(f"shot-list pool: {n_new} shots in {len(new)} train movies, contains the {n_old} train-pair shots")


def check_scale() -> None:
    g = torch.Generator().manual_seed(0)
    feats = torch.randn(500, 16, generator=g)
    ia, ib = torch.randint(0, 500, (2, 3001), generator=g)
    m = PairMLP(16, 8, 0.0)
    m.set_scale(feats, ia, ib, bs=97)  # chunk size that does not divide n
    x = m.pair_features(feats[ia], feats[ib])
    assert torch.allclose(m.mu, x.mean(0), atol=1e-5) and torch.allclose(m.sd, x.std(0) + 1e-8, atol=1e-5), "chunked scale differs"
    print("set_scale: chunked mean and std match the full matrix")
    for ch, width in (("both", 32), ("product", 16), ("diff", 16)):  # task 13 A2: each channel choice keeps the model symmetric in a, b
        m = PairMLP(16, 8, 0.0, channels=ch).eval()
        m.set_scale(feats, ia, ib)
        assert m.pair_features(feats[ia], feats[ib]).shape[1] == width and torch.allclose(m(feats[ia], feats[ib]), m(feats[ib], feats[ia]))
    print("channels: product, diff and both have the right width and are symmetric")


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
    ap.add_argument("--train-shots", help="data/train_shots.csv, enables check 5")
    a = ap.parse_args()
    check_cutoff()
    rows = list(csv.DictReader(open(a.pairs)))
    check_sampler(rows, a.features_root)
    check_subsets(rows)
    check_scale()
    if a.train_shots:
        check_shot_pool(rows, list(csv.DictReader(open(a.train_shots))))
    check_headline(pd.read_csv(a.pairs), a.results)
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
