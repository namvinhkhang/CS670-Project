#!/usr/bin/env python3
"""Task 9, retrieval version: for an anchor shot, rank every other labeled shot of its movie and check where its scene mates land.

Usage:
  /home/jerry/miniconda3/envs/movienet/bin/python -I scripts/evaluation/retrieval.py --pool data/retrieval_shots.csv --pool-features features_pool \
      --models-dir results/task9 --out-csv results/retrieval.csv --out-md results/retrieval.md [--anchors-per-movie 100 --boot 1000 --seed 0]

Setup (fixed before looking at any result): movies = the test movies of the pool file. Anchors = shots of scenes with at least 2 shots, at
most --anchors-per-movie per movie (random, fixed seed). Pool = ALL other scene-labeled shots of the same movie. Relevant = the other
shots of the anchor's scene. A method scores every (anchor, pool shot) pair, higher = more likely the same scene.
Methods: cosine of frozen DINO, CLIP and Qwen embedding features (ranking by cosine needs no cutoff, so this is the thresholded
baseline); the four frozen `_fb` pair MLPs (dino, clip, dino+clip, qwen; mean logit of 5 seeds, weights from train_pair_mlp.py --save-model);
two reference rows that are not models: `random` (chance) and `temporal` (closest shot index first, uses the order the task otherwise
ignores, shows how much of retrieval is just "the neighbors are the same scene").
Metrics per anchor: AP (mean precision at each relevant shot's rank), hit@k (a relevant shot is in the top k), k = 1, 5, 10. Reported as the mean over
anchors with 95% CIs from resampling MOVIES (the same resamples for every method, so paired differences are paired).
Models were trained on train movies and the cutoff-free ranking never touches val or test labels, so nothing here is tuned on test.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path[:0] = [str(d) for d in Path(__file__).resolve().parents[1].iterdir() if d.is_dir()]
from evaluate import md  # noqa: E402
from train_pair_mlp import PairMLP, VRAM_FRACTION  # noqa: E402  (python -I drops the script dir from sys.path)

METRICS = ("ap", "hit1", "hit5", "hit10")


def spec(dino: str = "dino", qwen: str = "qwen") -> tuple[tuple[str, ...], dict[str, str], list[tuple[str, str]]]:
    """Families, `_fb` models (method -> run name) and paired differences, with `dino` the DINO family (task 14: dinov3)
    and `qwen` the Qwen family (task 16: qwen8b); method names follow both."""
    families = (dino, "clip", qwen)
    models = {f"mlp_{dino}_fb": f"{dino}_fb", "mlp_clip_fb": "clip_fb", f"mlp_{dino}_clip_fb": f"{dino}_clip_fb", f"mlp_{qwen}_fb": f"{qwen}_fb"}
    diffs = [(f"mlp_{dino}_fb", f"cos_{dino}"), ("mlp_clip_fb", "cos_clip"), (f"mlp_{qwen}_fb", f"cos_{qwen}"),
             (f"mlp_{qwen}_fb", f"mlp_{dino}_clip_fb"), (f"mlp_{dino}_clip_fb", f"mlp_{dino}_fb")]
    return families, models, diffs


FAMILIES, MODELS, DIFFS = spec()  # task 9 defaults, also used by retrieval_failures.py


def load_movie(root: Path, movie: str, shots: np.ndarray, families: tuple[str, ...] = FAMILIES) -> dict[str, np.ndarray]:
    """L2-normalized features of every family for the movie's shots, rows in `shots` order (all must exist)."""
    out = {}
    for fam in families:
        f = np.load(root / fam / f"{movie}.npy").astype(np.float32)
        pos = {int(s): i for i, s in enumerate(np.load(root / fam / f"{movie}.shots.npy"))}
        f = f[[pos[int(s)] for s in shots]]
        out[fam] = f / np.linalg.norm(f, axis=1, keepdims=True)
    return out


def load_models(models_dir: Path | list[Path], dev: str, models: dict[str, str] = MODELS) -> dict[str, list[tuple[PairMLP, list[str]]]]:
    """The 5 seed models of every `_fb` family, best-epoch weights (with their train-pair standardization), eval mode.
    `models_dir` may be several directories (task 14: DINOv3 models in their own dir), searched together."""
    dirs = [models_dir] if isinstance(models_dir, Path) else models_dir
    out = {}
    for method, name in models.items():
        files = sorted(f for d in dirs for f in d.glob(f"model_{name}_?.pt"))
        assert len(files) == 5, f"{name}: expected 5 seed models in {dirs}, found {len(files)}"
        ms = []
        for f in files:
            ck = torch.load(f, map_location=dev, weights_only=True)
            m = PairMLP(ck["dim"], ck["hidden"], 0.0, channels=ck.get("channels", "both")).to(dev)
            m.load_state_dict(ck["state"])
            ms.append((m.eval(), ck["features"]))
        out[method] = ms
    return out


@torch.no_grad()
def mlp_scores(models: list[tuple[PairMLP, list[str]]], feats: dict[str, np.ndarray], anchors: np.ndarray, dev: str,
               chunk: int = 4) -> np.ndarray:
    """Mean logit over seeds of every (anchor, shot) pair: [n_anchors, n_shots]."""
    out = np.zeros((len(anchors), len(next(iter(feats.values())))), dtype=np.float32)
    for m, fams in models:
        x = torch.from_numpy(np.concatenate([feats[f] for f in fams], axis=1)).to(dev)  # families concatenated after normalization
        for k in range(0, len(anchors), chunk):
            a = x[anchors[k:k + chunk]]
            fa = a.repeat_interleave(len(x), dim=0)
            fb = x.repeat(len(a), 1)
            out[k:k + chunk] += m(fa, fb).view(len(a), len(x)).cpu().numpy()
    return out / len(models)


def anchor_metrics(score: np.ndarray, anchor: int, relevant: np.ndarray) -> tuple[float, float, float, float]:
    """AP and hit@1/5/10 of one ranking. The anchor itself is dropped from the pool."""
    s = score.astype(np.float64).copy()
    s[anchor] = -np.inf
    order = np.argsort(-s, kind="stable")[:-1]  # the anchor sorts last
    hits = relevant[order]
    ranks = np.flatnonzero(hits) + 1
    ap = float((np.arange(1, len(ranks) + 1) / ranks).mean())  # precision at the r-th relevant shot = r / its rank
    return (ap, *(float(hits[:k].any()) for k in (1, 5, 10)))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", required=True)
    ap.add_argument("--pool-features", required=True, type=Path)
    ap.add_argument("--models-dir", required=True, type=Path, nargs="+", help="one or more dirs with model_<run>_<seed>.pt")
    ap.add_argument("--dino", default="dino", help="DINO feature family (task 14: dinov3); method names follow it")
    ap.add_argument("--qwen", default="qwen", help="Qwen feature family (task 16: qwen8b); method names follow it")
    ap.add_argument("--out-csv", required=True)
    ap.add_argument("--out-md", required=True)
    ap.add_argument("--anchors-per-movie", type=int, default=100)
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--anchor-sampling", choices=["shot", "scene"], default="shot",
                    help="shot (default, the task 9 setup) or scene: pick scenes uniformly, then one shot per scene")
    ap.add_argument("--vram-frac", type=float, default=VRAM_FRACTION, help="per-process GPU cap (task 16 raises it for the 8B)")
    ap.add_argument("--limit", type=int, default=0, help="only the first N movies (smoke test)")
    ap.add_argument("--readings", default=None, help="markdown file appended as a Readings section (hand-written from the tables)")
    a = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if dev == "cuda":
        torch.cuda.set_per_process_memory_fraction(a.vram_frac)  # default: same 50% cap as the trainer
    pool = pd.read_csv(a.pool)
    families, model_names, diffs = spec(a.dino, a.qwen)
    models = load_models(a.models_dir, dev, model_names)
    rng = np.random.default_rng(a.seed)
    movies = sorted(pool.movie.unique())[: a.limit or None]
    rows = []
    for mi, movie in enumerate(movies):
        g = pool[pool.movie == movie].sort_values("shot")
        shots, scene = g.shot.to_numpy(), g.scene.to_numpy()
        feats = load_movie(a.pool_features, movie, shots, families)
        size = pd.Series(scene).map(pd.Series(scene).value_counts()).to_numpy()
        eligible = np.flatnonzero(size >= 2)
        if a.anchor_sampling == "shot":  # every eligible shot equally likely, so long scenes dominate
            anchors = np.sort(rng.choice(eligible, min(a.anchors_per_movie, len(eligible)), replace=False))
        else:  # scene first (every scene with 2+ shots equally likely), then one random shot of it
            picked = rng.choice(np.unique(scene[eligible]), min(a.anchors_per_movie, len(np.unique(scene[eligible]))), replace=False)
            anchors = np.sort([rng.choice(np.flatnonzero(scene == sc)) for sc in picked])
        scores = {f"cos_{f}": feats[f][anchors] @ feats[f].T for f in families}
        scores.update({m: mlp_scores(ms, feats, anchors, dev) for m, ms in models.items()})
        scores["random"] = rng.random((len(anchors), len(shots)))
        scores["temporal"] = -np.abs(shots[anchors][:, None] - shots[None, :]).astype(np.float64)  # closest index first, ties by order
        for j, i in enumerate(anchors):
            rel = (scene == scene[i]) & (np.arange(len(shots)) != i)
            row = {"movie": movie, "shot": int(shots[i]), "scene": int(scene[i]), "n_rel": int(rel.sum()), "n_pool": len(shots) - 1}
            for name, sc in scores.items():
                row.update(zip((f"{name}__{k}" for k in METRICS), anchor_metrics(sc[j], i, rel)))
            rows.append(row)
        print(f"{mi + 1}/{len(movies)} {movie}: {len(shots)} shots, {len(anchors)} anchors", flush=True)
    d = pd.DataFrame(rows)
    d.to_csv(a.out_csv, index=False)
    methods = ["random", "temporal", *(f"cos_{f}" for f in families), *model_names]

    # movie bootstrap: per-movie sums of every metric, resampled movies give weighted means (anchors per movie are capped, not equal)
    cols = [f"{m}__{k}" for m in methods for k in METRICS]
    code = pd.factorize(d.movie)[0]
    sums = np.zeros((code.max() + 1, len(cols)))
    np.add.at(sums, code, d[cols].to_numpy())
    cnt = np.bincount(code).astype(float)
    brng = np.random.default_rng(a.seed)
    idx = brng.integers(0, len(cnt), (a.boot, len(cnt)))
    point = d[cols].mean().to_numpy()
    boot = sums[idx].sum(1) / cnt[idx].sum(1)[:, None]
    lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
    ci = {c: (point[i], lo[i], hi[i]) for i, c in enumerate(cols)}
    cell = lambda c: f"{ci[c][0]:.3f} [{ci[c][1]:.3f}, {ci[c][2]:.3f}]"  # noqa: E731

    head = ["# Retrieval (task 9)", "",
            f"{len(movies)} test movies, {len(d)} anchors (at most {a.anchors_per_movie} per movie, anchor sampling: {a.anchor_sampling}, scenes with 2 or more shots), pool = all other labeled shots of "
            f"the movie (median {int(d.n_pool.median())}, range {int(d.n_pool.min())} to {int(d.n_pool.max())}), relevant = other shots of the anchor's scene "
            f"(median {int(d.n_rel.median())}, mean {d.n_rel.mean():.1f}). Mean over anchors, 95% CI by resampling movies ({a.boot}x). "
            "`random` and `temporal` are references, not models: `temporal` ranks by distance in shot index.", ""]
    t = pd.DataFrame({k: [cell(f"{m}__{k}") for m in methods] for k in METRICS}, index=pd.Index(methods, name="method"))
    t.columns = ["mAP", "hit@1", "hit@5", "hit@10"]
    out = head + ["## Overall", "", md(t), ""]

    dr = []
    for x, y in diffs:
        row = {}
        for k, name in zip(METRICS, t.columns):
            i, j = cols.index(f"{x}__{k}"), cols.index(f"{y}__{k}")
            dv = boot[:, i] - boot[:, j]
            row[name] = f"{point[i] - point[j]:+.3f} [{np.percentile(dv, 2.5):+.3f}, {np.percentile(dv, 97.5):+.3f}]"
        dr.append(row)
    out += ["## Paired differences (same anchors, same movie resamples)", "",
            md(pd.DataFrame(dr, index=pd.Index([f"{x} - {y}" for x, y in diffs], name="difference"))), ""]

    bins = pd.cut(d.n_rel, [0, 1, 4, 9, 10**6], labels=["1", "2-4", "5-9", "10+"])
    for k, name in (("ap", "mAP"), ("hit1", "hit@1")):
        tb = pd.DataFrame({b: [f"{d.loc[bins == b, f'{m}__{k}'].mean():.3f}" for m in methods] for b in bins.cat.categories},
                          index=pd.Index(methods, name="method"))
        out += [f"## {name} by number of relevant shots (scene length minus 1)", "",
                "anchors per bin: " + ", ".join(f"{b} = {int((bins == b).sum())}" for b in bins.cat.categories), "", md(tb), ""]
    if a.readings and Path(a.readings).exists():
        out += ["## Readings", "", Path(a.readings).read_text().strip(), ""]
    Path(a.out_md).write_text("\n".join(out))
    print("\n".join(out))


if __name__ == "__main__":
    main()
