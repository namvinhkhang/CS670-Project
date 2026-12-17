#!/usr/bin/env python3
"""Task 13 B2: which movies are hard? Per-movie accuracy of the headline models against movie properties.

Usage:
  /home/jerry/miniconda3/envs/movienet/bin/python -I scripts/analysis/further_b2.py --root . --stats data/shot_stats --meta meta.v1.zip \
      --out results/further_b2.md [--readings results/further_b2_readings.md]

Per movie (test, and val as a replication on 64 other movies; nothing is chosen from either): balanced accuracy at the val cutoff and AUC
of Qwen `_fb` and DINO+CLIP `_fb` (the tied headline models) and the VLM, on the movie's main pairs. Properties:
  color diversity   1 - mean histogram similarity of the movie's negative pairs (pair_hist.csv)
  saturation        mean HSV saturation of the movie's shots (further_d1_frames.py); black and white = below 0.05 (fixed beforehand)
  scenes, mean scene length, dark shot share   audit_movies.csv
  people share      share of the movie's pair shots with at least one detected person (pair_slices_det.csv)
  year, runtime, IMDb rating, genres   meta.v1.zip (meta/<imdb_id>.json, read as JSON)
Spearman correlation per property with a 95% CI from 1,000 movie resamples; genre cells (Drama, Thriller, Action) as pooled balanced
accuracy of movies with against without the genre. 64 movies per split, so the cells are small and many are read without correction.
"""
import argparse
import json
import re
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path[:0] = [str(d) for d in Path(__file__).resolve().parents[1].iterdir() if d.is_dir()]  # python -I drops the script dir from sys.path
from evaluate import auc, bal_acc, md  # noqa: E402
from further_common import ci, cutoffs, fmt, load_models, load_pairs, movie_resamples, readings  # noqa: E402

MODELS = ["qwen_fb", "dino_clip_fb", "vlm"]
PROPS = ["color_diversity", "saturation", "scenes", "scene_len", "dark_share", "people_share", "year", "runtime", "rating"]
GENRES = ["Drama", "Thriller", "Action"]
BW_SAT = 0.05


def movie_meta(zpath: Path, movies: list[str]) -> pd.DataFrame:
    rows = []
    with zipfile.ZipFile(zpath) as z:
        names = set(z.namelist())
        for m in movies:
            n = f"meta/{m}.json"
            j = json.loads(z.read(n)) if n in names else {}
            yr = re.search(r"\((\d{4})\)", j.get("title") or "")
            rt = re.search(r"(\d+)", ((j.get("version") or [{}])[0].get("runtime") or ""))
            rows.append({"movie": m, "year": int(yr.group(1)) if yr else np.nan, "runtime": int(rt.group(1)) if rt else np.nan,
                         "rating": j.get("imdb_rating", np.nan), "genres": set(j.get("genres") or [])})
    return pd.DataFrame(rows).set_index("movie")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, type=Path)
    ap.add_argument("--stats", required=True, type=Path)
    ap.add_argument("--meta", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--readings", type=Path, default=None)
    a = ap.parse_args()

    d = load_pairs(a.root, slices=True)
    models = load_models(a.root, MODELS, len(d))
    cuts = cutoffs(models, d)
    audit = pd.read_csv(a.root / "data/audit_movies.csv").set_index("imdb_id")
    y = d.label.to_numpy()
    out_corr, out_genre, per_movie_all = [], [], []
    for split in ("test", "val"):
        rows = np.flatnonzero((d.split == split).to_numpy() & (d.main == 1).to_numpy())
        t = d.iloc[rows]
        movies = sorted(t.movie.unique())
        meta = movie_meta(a.root / a.meta, movies)
        sat = {m: float(np.load(a.root / a.stats / f"{m}.npz")["s_mean"].mean()) for m in movies}
        shots = pd.concat([t[["movie", "shot_a", "people_a"]].set_axis(["m", "s", "p"], axis=1),
                           t[["movie", "shot_b", "people_b"]].set_axis(["m", "s", "p"], axis=1)]).drop_duplicates(["m", "s"])
        pm = pd.DataFrame(index=pd.Index(movies, name="movie"))
        pm["color_diversity"] = 1 - t[t.label == 0].groupby("movie").hist_sim.mean()
        pm["saturation"] = pd.Series(sat)
        pm["scenes"] = audit.n_scenes
        pm["scene_len"] = audit.shots_per_scene_mean
        pm["dark_share"] = audit.n_dark_mid / audit.n_mid_on_disk
        pm["people_share"] = shots.assign(p=shots.p > 0).groupby("m").p.mean()
        pm[["year", "runtime", "rating"]] = meta[["year", "runtime", "rating"]]
        for nm in MODELS:
            sc = models[nm][rows]
            for m in movies:
                k = (t.movie == m).to_numpy() & ~np.isnan(sc)
                pm.loc[m, f"{nm}_bal"] = bal_acc(sc[k], y[rows][k], cuts[nm])
                pm.loc[m, f"{nm}_auc"] = auc(sc[k], y[rows][k])
        per_movie_all.append(pm.assign(split=split, bw=pm.saturation < BW_SAT,
                                       genres=[", ".join(sorted(meta.genres[m])) for m in movies]))
        rng = np.random.default_rng(0)
        draws = [rng.choice(len(movies), len(movies)) for _ in range(1000)]
        for nm in MODELS:
            for metric in ("bal", "auc"):
                yv = pm[f"{nm}_{metric}"].to_numpy()
                for p in PROPS:
                    xv = pm[p].to_numpy(dtype=float)
                    ok = ~np.isnan(xv)
                    rho = spearmanr(xv[ok], yv[ok])[0]
                    bs = [spearmanr(xv[i][ok[i]], yv[i][ok[i]])[0] for i in draws]
                    lo, hi = ci(bs)
                    out_corr.append({"split": split, "model": nm, "metric": metric, "property": p, "movies": int(ok.sum()), "rho": rho, "lo": lo, "hi": hi})
        # genre cells: pooled balanced accuracy of the pairs of movies with the genre against those without, movie bootstrap
        res = movie_resamples(rows, d.movie.to_numpy())
        for nm in MODELS:
            for gname in GENRES + (["black and white"] if min(sat.values()) < BW_SAT else []):
                has = {m: (gname in meta.genres[m]) if gname in GENRES else bool(sat[m] < BW_SAT) for m in movies}
                mask = np.zeros(len(d), bool)
                mask[rows] = True
                g_in = mask & d.movie.map(has).fillna(False).to_numpy().astype(bool) & ~np.isnan(models[nm])
                g_out = mask & ~d.movie.map(has).fillna(True).to_numpy().astype(bool) & ~np.isnan(models[nm])

                def ba(r: np.ndarray, gm: np.ndarray) -> float:
                    k = r[gm[r]]
                    return bal_acc(models[nm][k], y[k], cuts[nm])
                pt_in, pt_out = ba(rows, g_in), ba(rows, g_out)
                bs = [ba(r, g_in) - ba(r, g_out) for r in res]
                lo, hi = ci(bs)
                out_genre.append({"split": split, "model": nm, "genre": gname, "movies_with": sum(has.values()), "movies_without": len(movies) - sum(has.values()),
                                  "bal_with": pt_in, "bal_without": pt_out, "diff": pt_in - pt_out, "lo": lo, "hi": hi})
        print(f"{split}: {len(movies)} movies, {int(pm.saturation.lt(BW_SAT).sum())} black and white", flush=True)
    corr, genre, pmov = pd.DataFrame(out_corr), pd.DataFrame(out_genre), pd.concat(per_movie_all)
    pd.concat([corr.assign(part="spearman"), genre.assign(part="genre")]).to_csv(a.out.with_suffix(".csv"), index=False, float_format="%.4f")
    pmov.to_csv(a.out.with_name(a.out.stem + "_movies.csv"), float_format="%.4f")

    lines = ["# B2: which movies are hard? (per-movie accuracy against movie properties)", "",
             "Planned in advance (tasks.md 13 B2). One value per movie: balanced accuracy at the model's val cutoff, or AUC, on its main pairs. "
             "Spearman rho with a 95% CI from 1,000 movie resamples, on test (64 movies) and on val (64 other movies, a replication: nothing is "
             "chosen from it). Black and white = mean saturation below 0.05 (fixed beforehand); lowest movie mean saturation "
             f"{pmov.saturation.min():.3f}, so no val or test movie is black and white. Genre cells: pooled balanced accuracy of the pairs "
             "of movies with the genre minus those without, movie bootstrap. Per-movie values in `further_b2_movies.csv`. Small samples and about "
             "100 cells read without correction: trust only a rho whose CI excludes 0 on both splits.", ""]
    lines += readings(a.readings)
    for metric in ("bal", "auc"):
        c = corr[corr.metric == metric]
        piv = c.assign(cell=[fmt(x, lo, hi, True) for x, lo, hi in zip(c.rho, c.lo, c.hi)], col=c.model + ", " + c.split) \
            .pivot(index="property", columns="col", values="cell").reindex(index=PROPS)
        piv = piv[[f"{m}, {s}" for m in MODELS for s in ("test", "val")]]
        lines += [f"## Spearman rho of per-movie {'balanced accuracy' if metric == 'bal' else 'AUC'} with movie properties", "", md(piv), ""]
    gs = pd.DataFrame({"movies with / without": [f"{w} / {wo}" for w, wo in zip(genre.movies_with, genre.movies_without)],
                       "bal with": genre.bal_with.map("{:.3f}".format), "bal without": genre.bal_without.map("{:.3f}".format),
                       "with minus without": [fmt(x, lo, hi, True) for x, lo, hi in zip(genre["diff"], genre.lo, genre.hi)]},
                      )
    gs.index = [f"{g}, {m}, {s}" for g, m, s in zip(genre.genre, genre.model, genre.split)]  # set after building: Series columns align on index
    gs.index.name = "genre, model, split"
    lines += ["## Genre and black-and-white cells (balanced accuracy)", "", md(gs.sort_index()), ""]
    a.out.write_text("\n".join(lines))
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
