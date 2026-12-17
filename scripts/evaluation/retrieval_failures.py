#!/usr/bin/env python3
"""Task 9 follow-up: what outranks the scene mates? Re-ranks the anchors of results/retrieval.csv with one model and measures the
wrong shots at the top, then renders contact sheets to read them by eye.

Usage:
  /home/jerry/miniconda3/envs/movienet/bin/python -I scripts/evaluation/retrieval_failures.py --pool data/retrieval_shots.csv \
      --pool-features features_pool --models-dir results/task9 --anchors results/retrieval.csv --frames frames \
      --out-dir results/retrieval_failures [--method mlp_dino_clip_fb --n-first 40 --n-deep 16 --seed 0]

Uses the SAME anchors as retrieval.py (movie, shot read from --anchors), so nothing is resampled. Per anchor it records the top-1 shot
(same scene or not, scene distance, shot gap), the composition of the top 10 (same scene / adjacent scene (scene index +-1) / far scene)
against the pool's own composition, and the rank of the first scene mate. Writes
  failures.csv              one row per anchor
  failures.md               tables (see the section headers)
  sheet_first_<k>.jpg       hit@1 failures: anchor | wrong top-1 | best-ranked scene mate
  sheet_deep_<k>.jpg        low-AP anchors with a correct top-1: anchor | ranks 1 to 6, green border = scene mate, red = other scene
  sample_first.csv, sample_deep.csv   what is on the sheets (item number, shots, ranks), plus an empty `human` column to fill
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageDraw

sys.path[:0] = [str(d) for d in Path(__file__).resolve().parents[1].iterdir() if d.is_dir()]
from retrieval import load_models, load_movie, mlp_scores, md  # noqa: E402
from train_pair_mlp import VRAM_FRACTION  # noqa: E402

TOP = 10


def analyse(rank_scores: np.ndarray, anchor: int, scene: np.ndarray) -> dict:
    """Ranking facts of one anchor: top-1, top-10 composition by scene distance, rank of the first scene mate."""
    s = rank_scores.astype(np.float64).copy()
    s[anchor] = -np.inf
    order = np.argsort(-s, kind="stable")[:-1]
    dist = np.abs(scene[order] - scene[anchor])  # 0 = same scene, 1 = adjacent scene, 2+ = far
    top = dist[:TOP]
    pool_dist = np.abs(np.delete(scene, anchor) - scene[anchor])
    hits = np.flatnonzero(dist == 0)
    return {"order": order, "top1": int(order[0]), "top1_dist": int(dist[0]), "first_rel_rank": int(hits[0]) + 1,
            "top10_same": float((top == 0).mean()), "top10_adj": float((top == 1).mean()), "top10_far": float((top >= 2).mean()),
            "pool_same": float((pool_dist == 0).mean()), "pool_adj": float((pool_dist == 1).mean()), "pool_far": float((pool_dist >= 2).mean()),
            "top10_scenes": int(len(set(scene[order[:TOP]])))}


def tile(frames: Path, movie: str, shot: int, w: int, h: int, border: str | None = None, label: str = "") -> Image.Image:
    im = Image.open(frames / movie / f"shot_{shot:04d}_img_1.jpg").convert("RGB").resize((w, h))
    d = ImageDraw.Draw(im)
    if border:
        d.rectangle([0, 0, w - 1, h - 1], outline=border, width=4)
    if label:
        d.rectangle([0, 0, 8 * len(label) + 4, 12], fill="white")
        d.text((2, 0), label, fill="black")
    return im


def sheet(rows: list[Image.Image], path: Path, gap: int = 6) -> None:
    w, h = max(r.width for r in rows), sum(r.height + gap for r in rows)
    out = Image.new("RGB", (w, h), "white")
    y = 0
    for r in rows:
        out.paste(r, (0, y))
        y += r.height + gap
    out.save(path, quality=88)


def row_of(tiles: list[Image.Image], header: str) -> Image.Image:
    w = sum(t.width + 4 for t in tiles)
    r = Image.new("RGB", (w, tiles[0].height + 14), "white")
    ImageDraw.Draw(r).text((2, 1), header, fill="black")
    x = 0
    for t in tiles:
        r.paste(t, (x, 14))
        x += t.width + 4
    return r


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", required=True)
    ap.add_argument("--pool-features", required=True, type=Path)
    ap.add_argument("--models-dir", required=True, type=Path)
    ap.add_argument("--anchors", required=True)
    ap.add_argument("--frames", required=True, type=Path)
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--method", default="mlp_dino_clip_fb")
    ap.add_argument("--n-first", type=int, default=40)
    ap.add_argument("--n-deep", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if dev == "cuda":
        torch.cuda.set_per_process_memory_fraction(VRAM_FRACTION)
    pool, anc = pd.read_csv(a.pool), pd.read_csv(a.anchors, usecols=["movie", "shot", "scene", "n_rel", f"{a.method}__ap", f"{a.method}__hit1"])
    assert a.method in ("mlp_dino_clip_fb", "mlp_dino_fb", "mlp_clip_fb", "mlp_qwen_fb"), "only the learned models are re-scored here"
    models = {a.method: load_models(a.models_dir, dev)[a.method]}
    rows, orders = [], {}
    for movie, ga in anc.groupby("movie"):
        g = pool[pool.movie == movie].sort_values("shot")
        shots, scene = g.shot.to_numpy(), g.scene.to_numpy()
        idx = np.searchsorted(shots, ga.shot.to_numpy())
        assert (shots[idx] == ga.shot.to_numpy()).all()
        sc = mlp_scores(models[a.method], load_movie(a.pool_features, movie, shots), idx, dev)
        for j, i in enumerate(idx):
            r = analyse(sc[j], int(i), scene)
            order = r.pop("order")
            orders[(movie, int(shots[i]))] = (order[:6], order[np.flatnonzero(scene[order] == scene[i])[0]], shots, scene, sc[j])
            top1 = r["top1"]
            r.update(movie=movie, shot=int(shots[i]), scene=int(scene[i]), top1_shot=int(shots[top1]), top1_scene=int(scene[top1]),
                     top1_gap=int(abs(shots[top1] - shots[i])), n_pool=len(shots) - 1)
            r.pop("top1")
            rows.append(r)
    d = pd.DataFrame(rows).merge(anc, on=["movie", "shot", "scene"])
    a.out_dir.mkdir(parents=True, exist_ok=True)
    d.to_csv(a.out_dir / "failures.csv", index=False)

    hit = d[f"{a.method}__hit1"] == 1
    fail = d[~hit]
    bins = pd.cut(d.n_rel, [0, 1, 4, 9, 10**6], labels=["1", "2-4", "5-9", "10+"])
    out = [f"# Retrieval failures of `{a.method}` (task 9 follow-up)", "",
           f"Same {len(d)} anchors as `results/retrieval.md`. hit@1 failures: {len(fail)} ({len(fail) / len(d):.3f}). "
           "Scene distance: 0 = same scene, 1 = adjacent scene (index +-1), 2+ = far. `chance` is the share of the anchor's own pool in that class.", "",
           "## Where the top-1 comes from, all anchors", "",
           md(pd.DataFrame({"top-1 share": [f"{(d.top1_dist == k).mean():.3f}" for k in (0, 1)] + [f"{(d.top1_dist >= 2).mean():.3f}"],
                            "chance": [f"{d[c].mean():.3f}" for c in ("pool_same", "pool_adj", "pool_far")]},
                           index=pd.Index(["same scene", "adjacent scene", "far scene"], name="class"))), "",
           "## Composition of the top 10 (mean over anchors)", "",
           md(pd.DataFrame({"top 10": [f"{d[f'top10_{c}'].mean():.3f}" for c in ("same", "adj", "far")],
                            "chance": [f"{d[f'pool_{c}'].mean():.3f}" for c in ("same", "adj", "far")]},
                           index=pd.Index(["same scene", "adjacent scene", "far scene"], name="class"))),
           "", f"Distinct scenes in the top 10: mean {d.top10_scenes.mean():.2f}, median {int(d.top10_scenes.median())}.", "",
           "## hit@1 failures only", "",
           f"- top-1 from an adjacent scene: {(fail.top1_dist == 1).mean():.3f}, from a far scene: {(fail.top1_dist >= 2).mean():.3f}",
           f"- shot gap between anchor and wrong top-1: median {fail.top1_gap.median():.0f}, share within 10 shots {(fail.top1_gap <= 10).mean():.3f}, "
           f"share over 100 shots {(fail.top1_gap > 100).mean():.3f}",
           f"- rank of the first scene mate: median {fail.first_rel_rank.median():.0f}, in the top 10 {(fail.first_rel_rank <= 10).mean():.3f}, "
           f"in the top 100 {(fail.first_rel_rank <= 100).mean():.3f}", "",
           "## hit@1 failure rate by number of scene mates", "",
           md(pd.DataFrame({"anchors": [int((bins == b).sum()) for b in bins.cat.categories],
                            "hit@1 failure rate": [f"{(~hit[bins == b]).mean():.3f}" for b in bins.cat.categories]},
                           index=pd.Index(list(bins.cat.categories), name="scene mates"))), ""]
    (a.out_dir / "failures.md").write_text("\n".join(out))
    print("\n".join(out))

    first = fail.sample(min(a.n_first, len(fail)), random_state=a.seed).reset_index(drop=True)
    deep = d[hit & (d[f"{a.method}__ap"] < 0.3)]
    deep = deep.sample(min(a.n_deep, len(deep)), random_state=a.seed).reset_index(drop=True)
    W, H = 397, 240
    items = []
    for k, r in first.iterrows():
        order6, first_rel, shots, scene, sc = orders[(r.movie, r.shot)]
        ts = [tile(a.frames, r.movie, r.shot, W, H, "blue", "anchor"),
              tile(a.frames, r.movie, r.top1_shot, W, H, "red", f"top1 scene dist {r.top1_dist}"),
              tile(a.frames, r.movie, int(shots[first_rel]), W, H, "green", f"first scene mate, rank {r.first_rel_rank}")]
        items.append(row_of(ts, f"#{k + 1} {r.movie} anchor shot {r.shot} (scene {r.scene}, {r.n_rel + 1} shots) | wrong top-1 shot {r.top1_shot}, gap {r.top1_gap}"))
    for k in range(0, len(items), 6):
        sheet(items[k:k + 6], a.out_dir / f"sheet_first_{k // 6 + 1}.jpg")
    first.assign(item=np.arange(1, len(first) + 1), human="")[["item", "movie", "shot", "scene", "top1_shot", "top1_scene", "top1_dist", "top1_gap",
                                                             "first_rel_rank", "human"]].to_csv(a.out_dir / "sample_first.csv", index=False)
    items = []
    w, h = W // 2, H // 2
    for k, r in deep.iterrows():
        order6, _, shots, scene, sc = orders[(r.movie, r.shot)]
        ts = [tile(a.frames, r.movie, r.shot, w, h, "blue", "anchor")]
        for rank, o in enumerate(order6, 1):
            ok = scene[o] == r.scene
            ts.append(tile(a.frames, r.movie, int(shots[o]), w, h, "green" if ok else "red", f"r{rank} d{abs(scene[o] - r.scene)} gap{abs(shots[o] - r.shot)}"))
        items.append(row_of(ts, f"#{k + 1} {r.movie} anchor shot {r.shot} (scene {r.scene}, {r.n_rel + 1} shots), AP {r[f'{a.method}__ap']:.2f}; d = scene distance, gap = shots apart"))
    for k in range(0, len(items), 8):
        sheet(items[k:k + 8], a.out_dir / f"sheet_deep_{k // 8 + 1}.jpg")
    deep.assign(item=np.arange(1, len(deep) + 1), human="")[["item", "movie", "shot", "scene", "n_rel", f"{a.method}__ap", "human"]].to_csv(
        a.out_dir / "sample_deep.csv", index=False)
    print(f"sheets: {len(first)} first-failure items, {len(deep)} deep items in {a.out_dir}")


if __name__ == "__main__":
    main()
