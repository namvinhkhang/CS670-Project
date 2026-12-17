#!/usr/bin/env python3
"""Task 13 A3: how much of each frozen feature's variance is movie, scene and shot?

Usage:
  /home/jerry/miniconda3/envs/movienet/bin/python -I scripts/analysis/further_a3.py --root . --out results/further_a3.md \
      [--families dino clip clip_full qwen place] [--readings results/further_a3_readings.md]

All cached shots (183,305 in 318 movies; place 98 movies), the shot-to-scene map from pairs.csv. The total sum of squares around the grand
mean (summed over dimensions, so the trace of the covariance) splits exactly into between-movie (movie means), between-scene within movie
(scene means minus their movie mean) and residual (shot minus its scene mean). Reported as shares, for the raw features and for unit-length
features (what cosine sees). Scenes are represented by few cached shots, so a scene mean also carries shot noise: the `scene, chance`
column repeats the split after shuffling scene labels inside each movie (seed 0), the share that the sample sizes alone produce.
Reading: a large movie share explains the overfit to movie style and why fresh pairs and centering help.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path[:0] = [str(d) for d in Path(__file__).resolve().parents[1].iterdir() if d.is_dir()]  # python -I drops the script dir from sys.path
from evaluate import md  # noqa: E402
from further_common import readings  # noqa: E402


def scene_ss(x: np.ndarray, codes: np.ndarray) -> float:
    """sum over scenes of n_s * ||scene mean||^2 (the part of sum ||x||^2 explained by scene means)."""
    k = codes.max() + 1
    s = np.zeros((k, x.shape[1]))
    np.add.at(s, codes, x)
    n = np.bincount(codes, minlength=k)
    return float((s ** 2).sum(axis=1)[n > 0].__truediv__(n[n > 0]).sum())


def decompose(feat_dir: Path, scene_of: dict[str, dict[int, int]], unit: bool, rng: np.random.Generator) -> dict[str, float]:
    n_tot, sum_x, sum_sq, movie_ss, scene_part, perm_part, n_mov = 0, None, 0.0, 0.0, 0.0, 0.0, 0
    for f in sorted(feat_dir.glob("tt*.shots.npy")):
        m = f.name.split(".")[0]
        x = np.load(feat_dir / f"{m}.npy").astype(np.float64)
        if unit:
            x /= np.linalg.norm(x, axis=1, keepdims=True)
        shots = np.load(f)
        codes = np.unique([scene_of[m][int(s)] for s in shots], return_inverse=True)[1]
        n = len(x)
        mu = x.sum(axis=0)
        sum_x = mu if sum_x is None else sum_x + mu
        sum_sq += float((x ** 2).sum())
        movie_ss += float(mu @ mu) / n  # n_m * ||movie mean||^2
        scene_part += scene_ss(x, codes)
        perm_part += scene_ss(x, rng.permutation(codes))
        n_tot += n
        n_mov += 1
    grand = float(sum_x @ sum_x) / n_tot
    total = sum_sq - grand
    between_movie = movie_ss - grand
    between_scene = scene_part - movie_ss
    resid = sum_sq - scene_part
    assert abs(between_movie + between_scene + resid - total) < 1e-6 * total
    return {"movies": n_mov, "shots": n_tot, "movie": between_movie / total, "scene": between_scene / total, "shot": resid / total,
            "scene_chance": (perm_part - movie_ss) / total}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--families", nargs="+", default=["dino", "clip", "clip_full", "qwen", "place"])
    ap.add_argument("--readings", type=Path, default=None)
    a = ap.parse_args()

    d = pd.read_csv(a.root / "data/pairs.csv", usecols=["movie", "shot_a", "scene_a", "movie_b", "shot_b", "scene_b"])
    sh = pd.concat([d[["movie", "shot_a", "scene_a"]].set_axis(["m", "s", "c"], axis=1),
                    d[["movie_b", "shot_b", "scene_b"]].set_axis(["m", "s", "c"], axis=1)]).drop_duplicates()
    assert not sh.duplicated(["m", "s"]).any(), "a shot maps to two scenes"
    scene_of: dict[str, dict[int, int]] = {}
    for m, s, c in sh.itertuples(index=False):
        scene_of.setdefault(m, {})[int(s)] = int(c)

    rows = []
    for fam in a.families:
        for unit in (False, True):
            r = decompose(a.root / "features" / fam, scene_of, unit, np.random.default_rng(0))
            rows.append({"family": fam, "features": "unit length" if unit else "raw", **r})
            print(f"{fam:10s} {'unit' if unit else 'raw '} movie {r['movie']:.3f} scene {r['scene']:.3f} shot {r['shot']:.3f} chance {r['scene_chance']:.3f}")
    res = pd.DataFrame(rows)
    res.to_csv(a.out.with_suffix(".csv"), index=False, float_format="%.4f")
    show = pd.DataFrame({"movies": res.movies, "shots": res.shots, "movie": res.movie.map("{:.3f}".format),
                         "scene within movie": res.scene.map("{:.3f}".format), "scene, chance": res.scene_chance.map("{:.3f}".format),
                         "scene minus chance": (res.scene - res.scene_chance).map("{:.3f}".format), "shot (residual)": res.shot.map("{:.3f}".format)})
    show.index = [f"{f}, {u}" for f, u in zip(res.family, res.features)]
    show.index.name = "family, features"
    lines = ["# A3: movie, scene and shot shares of feature variance (all cached shots)", "",
             "Planned in advance (tasks.md 13 A3). Shares of the total sum of squares (summed over dimensions). `scene, chance` = the scene share "
             "after shuffling scene labels inside each movie (seed 0): with few cached shots per scene, part of the scene share is shot noise, "
             "so `scene minus chance` is the scene structure. `clip_full` = CLIP on the full frame (task 11).", ""]
    lines += readings(a.readings)
    lines += ["## Shares by family", "", md(show), ""]
    a.out.write_text("\n".join(lines))
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
