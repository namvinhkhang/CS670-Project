#!/usr/bin/env python3
"""Task 13 B3: same place or same people but a different scene. Do shared place tags or shared characters make negatives look alike?

Usage:
  /home/jerry/miniconda3/envs/movienet/bin/python -I scripts/analysis/further_b3.py --root . --out results/further_b3.md \
      [--readings results/further_b3_readings.md]

Two pair cues from the MovieNet annotations (no frames read), on test main pairs:
  place  scene-level `place_tag` (a list of coarse place types). A pair is `shared` if the two scenes' tag sets overlap, `different` if
         both are tagged and disjoint, unknown otherwise. 25 test movies have tags. Positives are one scene, so they always share it.
  cast   per shot the set of named `pid`s over all three keyframes (None and `others` dropped). `shared` = both shots have named people and
         at least one in common, `different` = both have named people, none in common, unknown otherwise (no box, or no named box).
Per model (the 17 of the color-lure table plus the histogram) and group (false same on neighbor negatives, false same on far negatives,
missed same on positives): the error rate in `shared` and in `different`, raw and inside fixed bins of histogram similarity (quintiles of
val main pairs, fixed before looking) so a cue is not color again. `shared minus different` = bin-standardized difference (weights = pairs
of both classes per bin, bins with fewer than 5 pairs in a class dropped), 95% CI from 1,000 movie resamples.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path[:0] = [str(d) for d in Path(__file__).resolve().parents[1].iterdir() if d.is_dir()]  # python -I drops the script dir from sys.path
from evaluate import md  # noqa: E402
from further_common import MODEL_SPECS, ci, cutoffs, fmt, load_models, load_pairs, movie_resamples, readings  # noqa: E402

MODELS = [m for m in MODEL_SPECS if not m.endswith("_cos") or m == "dino_cos"]
GROUPS = [("false same, neighbor", "neighbor"), ("false same, far", "far"), ("missed same", "same_scene")]
N_BINS, MIN_CELL = 5, 5


def tags_of(v: object) -> frozenset:
    if not v:
        return frozenset()
    return frozenset(v if isinstance(v, list) else [v])


def load_cues(ann_dir: Path, movies: list[str]) -> tuple[dict, dict, dict]:
    """place tags by (movie, scene index), named pids by (movie, shot), and box counts for coverage."""
    place, cast, cover = {}, {}, {"boxes": 0, "named": 0, "movies_tagged": 0, "movies_boxes": 0}
    for m in movies:
        a = json.loads((ann_dir / f"{m}.json").read_text())
        sc = a.get("scene") or []
        for i, s in enumerate(sc):
            place[(m, i)] = tags_of(s.get("place_tag"))
        cover["movies_tagged"] += any(place[(m, i)] for i in range(len(sc)))
        boxes = a.get("cast") or []
        cover["movies_boxes"] += bool(boxes)
        for b in boxes:
            cover["boxes"] += 1
            pid = b.get("pid")
            cast.setdefault((m, int(b["shot_idx"])), set())
            if pid not in (None, "others"):
                cover["named"] += 1
                cast[(m, int(b["shot_idx"]))].add(pid)
    return place, cast, cover


def pair_class(sa: frozenset | set, sb: frozenset | set) -> str:
    if not sa or not sb:
        return "unknown"
    return "shared" if sa & sb else "different"


def std_diff(wrong: np.ndarray, cls: np.ndarray, b: np.ndarray, r: np.ndarray) -> tuple[float, float, float]:
    """Raw error rate of shared and different, and the bin-standardized shared minus different, on rows r."""
    w, c, bb = wrong[r], cls[r], b[r]
    key = c * N_BINS + bb
    n = np.bincount(key, minlength=2 * N_BINS).reshape(2, N_BINS)
    e = np.bincount(key, weights=w, minlength=2 * N_BINS).reshape(2, N_BINS)
    ok = (n >= MIN_CELL).all(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        rate = e / n
    wt = n.sum(axis=0) * ok
    diff = float(((rate[0] - rate[1]) * wt)[ok].sum() / wt.sum()) if wt.sum() else float("nan")
    return e[0].sum() / max(n[0].sum(), 1), e[1].sum() / max(n[1].sum(), 1), diff


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--readings", type=Path, default=None)
    ap.add_argument("--models", nargs="+", default=None, help="model names (default: the task 13 list); e.g. vlm4b for a separate run")
    a = ap.parse_args()
    global MODELS
    MODELS = a.models or MODELS

    d = load_pairs(a.root)
    y = d.label.to_numpy()
    val = ((d.split == "val") & (d.main == 1)).to_numpy()
    edges = np.quantile(d.hist_sim[val], np.linspace(0, 1, N_BINS + 1)[1:-1])  # fixed before looking at any error rate
    hbin = np.searchsorted(edges, d.hist_sim.to_numpy(), side="right")
    test = ((d.split == "test") & (d.main == 1)).to_numpy()
    t = d[test]
    place, cast, cover = load_cues(a.root / "annotation.v1/annotation", sorted(t.movie.unique()))
    cues = {"place": np.array([pair_class(place.get((m, sa), frozenset()), place.get((m, sb), frozenset()))
                               for m, sa, sb in zip(t.movie, t.scene_a, t.scene_b)]),
            "cast": np.array([pair_class(cast.get((m, sa), set()), cast.get((m, sb), set()))
                              for m, sa, sb in zip(t.movie, t.shot_a, t.shot_b)])}
    models = load_models(a.root, MODELS, len(d))
    cuts = cutoffs(models, d)
    rows_t = np.flatnonzero(test)
    movie, tier, b = t.movie.to_numpy(), t.tier.to_numpy(), hbin[rows_t]

    counts = []
    for cue, cls in cues.items():
        for g, tr in GROUPS:
            for c in ("shared", "different", "unknown"):
                counts.append({"cue": cue, "group": g, "class": c, "pairs": int(((tier == tr) & (cls == c)).sum()),
                               "movies": int(len(set(movie[(tier == tr) & (cls == c)])))})
    out = []
    for cue, cls_s in cues.items():
        known = cls_s != "unknown"
        cls = (cls_s == "different").astype(int)  # 0 shared, 1 different
        for g, tr in GROUPS:
            base = known & (tier == tr)
            for nm in MODELS:
                sc = models[nm][rows_t]
                m = base & ~np.isnan(sc)
                if m.sum() == 0 or len(set(cls[m])) < 2:
                    continue
                wrong = ((sc >= cuts[nm]) != (y[rows_t] == 1)).astype(float)
                idx = np.flatnonzero(m)
                rs, rd, diff = std_diff(wrong, cls, b, idx)
                boot = [std_diff(wrong, cls, b, r[m[r]])[2] for r in movie_resamples(idx, movie)]
                lo, hi = ci(boot)
                out.append({"cue": cue, "group": g, "model": nm, "n_shared": int((cls[m] == 0).sum()), "n_different": int((cls[m] == 1).sum()),
                            "movies": len(set(movie[m])), "rate_shared": rs, "rate_different": rd, "diff_std": diff, "lo": lo, "hi": hi})
            print(f"{cue} {g}: done")
    res = pd.DataFrame(out)
    res.to_csv(a.out.with_suffix(".csv"), index=False, float_format="%.4f")

    lines = ["# B3: same place tag or same characters, different scene (test, main pairs)", "",
             "Planned in advance (tasks.md 13 B3). Error rate = false-same rate on negatives, missed-same rate on positives, at each model's val cutoff. "
             f"Histogram-similarity bins: quintiles of val main pairs (edges {', '.join(f'{e:.3f}' for e in edges)}). `shared minus different` is "
             "standardized over those bins, 95% CI from 1,000 movie resamples. Place covers 18 test movies for the place models, so compare those rows "
             "only with themselves. Caveats: place tags are coarse types (one tag covers different physical places) and exist in 25 test movies; "
             "cast ids cover only named people. 18 models x 3 groups x 2 cues are read without multiple-comparison correction.", "",
             f"Coverage (test movies): {cover['movies_tagged']} of {t.movie.nunique()} have place tags, {cover['movies_boxes']} have boxes; "
             f"{cover['named']} of {cover['boxes']} boxes ({cover['named'] / cover['boxes']:.3f}) carry a named pid.", ""]
    lines += readings(a.readings)
    cnt = pd.DataFrame(counts).pivot_table(index=["cue", "group"], columns="class", values="pairs").reindex(columns=["shared", "different", "unknown"])
    cnt.index = [f"{c}, {g}" for c, g in cnt.index]
    cnt.index.name = "cue, group"
    lines += ["## Pair counts", "", md(cnt.astype(int)), ""]
    for cue in cues:
        for g, _ in GROUPS:
            r = res[(res.cue == cue) & (res.group == g)].set_index("model")
            show = pd.DataFrame({"pairs shared / different": [f"{s} / {x}" for s, x in zip(r.n_shared, r.n_different)],
                                 "movies": r.movies, "error shared": r.rate_shared.map("{:.3f}".format),
                                 "error different": r.rate_different.map("{:.3f}".format),
                                 "shared minus different, in color bins": [fmt(x, lo, hi, True) for x, lo, hi in zip(r.diff_std, r.lo, r.hi)]})
            show.index.name = "model"
            lines += [f"## {cue}: {g}", "", md(show), ""]
    a.out.write_text("\n".join(lines))
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
