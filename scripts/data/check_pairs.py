#!/usr/bin/env python3
"""Sanity-check data/pairs.csv against the annotations and the audit. Fails loudly on any broken rule.

Usage:
  python3 -I scripts/data/check_pairs.py --pairs data/pairs.csv --ann annotation.v1/annotation --frames frames \
      --split-json movie1K.split.v1.json --audit data/audit_movies.csv

Checks: positives share a scene and differ in shot, negatives do not, `neighbor` is scene gap 1 and `far` gap above 1,
shots lie inside the scenes they claim, each negative reuses its positive's anchor, no movie crosses splits and splits
match the official file, the main set is balanced 1:1 per movie, other_movie rows are main=0 and stay inside one split,
no near-black keyframes were used (random sample), and per-movie positive counts equal the audit's capped counts.
Also prints counts per split and tier, duplicate pairs, and how much of the data comes from very long scenes.
"""
import argparse
import csv
import importlib.util
import json
import os
import random
from collections import Counter, defaultdict
from pathlib import Path

LONG_SCENE = 200  # shots; the audit found 52 movies with a scene this long
DARK_SAMPLE = 3000  # pair frames re-measured for brightness


def load_build_pairs():
    """Import build_pairs.py by path to reuse its brightness function (the same one that dropped dark shots)."""
    spec = importlib.util.spec_from_file_location("build_pairs", Path(__file__).with_name("build_pairs.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def shot_of(path: str) -> int:
    return int(path.split("shot_")[1][:4])


def check_main_rows(rows: list[dict], scene_ranges: dict[str, list[tuple[int, int]]]) -> None:
    """Main rows come in (positive, negative) pairs: same anchor, positive in-scene, negative out-of-scene."""
    assert len(rows) % 2 == 0, "main rows must come in positive/negative pairs"
    for pos, neg in zip(rows[0::2], rows[1::2]):
        m = pos["movie"]
        assert pos["label"] == "1" and neg["label"] == "0" and pos["movie"] == neg["movie"], (pos, neg)
        assert pos["tier"] == "same_scene" and neg["tier"] in ("neighbor", "far"), (pos, neg)
        assert pos["movie_b"] == m and neg["movie_b"] == m, "main pairs stay inside one movie"
        sa, sb = int(pos["scene_a"]), int(pos["scene_b"])
        assert sa == sb and pos["shot_a"] != pos["shot_b"], f"positive must share a scene: {pos}"
        assert neg["shot_a"] == pos["shot_a"] and neg["scene_a"] == pos["scene_a"], "negative reuses the anchor"
        na, nb = int(neg["scene_a"]), int(neg["scene_b"])
        gap = abs(na - nb)
        assert na != nb, f"negative must not share a scene: {neg}"
        assert (neg["tier"] == "neighbor") == (gap == 1), f"tier {neg['tier']} but scene gap {gap}: {neg}"
        for r in (pos, neg):  # shots must lie in the annotated scene ranges
            for sc, sh in ((r["scene_a"], r["shot_a"]), (r["scene_b"], r["shot_b"])):
                lo, hi = scene_ranges[m][int(sc)]
                assert lo <= int(sh) < hi, f"shot {sh} outside scene {sc} {lo, hi} of {m}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--ann", required=True)
    ap.add_argument("--frames", required=True)
    ap.add_argument("--split-json", required=True)
    ap.add_argument("--audit", required=True)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    rows = list(csv.DictReader(open(a.pairs)))
    split_of = {m: k for k, v in json.load(open(a.split_json)).items() if k != "full" for m in v}
    movies = sorted({r["movie"] for r in rows})
    scene_ranges = {m: [tuple(s["shot"]) for s in json.load(open(os.path.join(a.ann, m + ".json")))["scene"]]
                    for m in movies}

    main_rows = [r for r in rows if r["main"] == "1"]
    ref_rows = [r for r in rows if r["main"] == "0"]
    assert all(r["tier"] == "other_movie" for r in ref_rows), "main=0 rows must be other_movie"
    assert [r["main"] for r in rows] == ["1"] * len(main_rows) + ["0"] * len(ref_rows), "main rows first, then reference"
    check_main_rows(main_rows, scene_ranges)

    # splits: every row matches the official split, other_movie partners stay inside the split
    for r in rows:
        assert r["split"] == split_of[r["movie"]], f"{r['movie']} split differs from the official file"
    for r in ref_rows:
        assert r["label"] == "0" and r["movie_b"] != r["movie"] and split_of[r["movie_b"]] == r["split"], r
    assert len({(r["movie"], r["split"]) for r in rows}) == len(movies), "a movie appears in two splits"

    # balance: 1:1 overall and per movie in the main set
    per_movie = defaultdict(Counter)
    for r in main_rows:
        per_movie[r["movie"]][r["label"]] += 1
    assert all(c["1"] == c["0"] for c in per_movie.values()), "main set is not balanced per movie"

    # the audit's capped counts are what build_pairs should produce (flag from task 1)
    audit = {r["imdb_id"]: int(r["n_pos_capped"]) for r in csv.DictReader(open(a.audit))}
    got = {m: per_movie[m]["1"] for m in audit}
    bad = {m: (audit[m], got[m]) for m in audit if audit[m] != got[m]}
    assert not bad, f"positive counts differ from the audit for {len(bad)} movies, e.g. {list(bad.items())[:3]}"

    # near-black check: re-measure a random sample of the frames used by the pairs
    bp = load_build_pairs()
    used = sorted({(r["movie"], r["shot_a"]) for r in main_rows} | {(r["movie"], r["shot_b"]) for r in main_rows})
    rng = random.Random(a.seed)
    sample = rng.sample(used, min(DARK_SAMPLE, len(used)))
    dark = [x for x in sample if bp.mean_brightness(os.path.join(a.frames, bp.frame_path(x[0], int(x[1])))) < 12.0]
    assert not dark, f"near-black keyframes in pairs: {dark[:3]}"

    # reporting: counts, duplicates, long-scene share
    print("ALL CHECKS PASSED")
    print(f"movies {len(movies)}, main rows {len(main_rows)}, other_movie rows {len(ref_rows)}, "
          f"positives {sum(c['1'] for c in per_movie.values())}")
    print("rows per split and tier:")
    for k, v in sorted(Counter((r["split"], r["tier"]) for r in rows).items()):
        print(f"  {k[0]:5s} {k[1]:11s} {v}")
    key = lambda r: (r["movie"], tuple(sorted((int(r["shot_a"]), int(r["shot_b"])))))
    for lab, name in (("1", "positive"), ("0", "negative")):
        c = Counter(key(r) for r in main_rows if r["label"] == lab)
        print(f"duplicate {name} pairs: {sum(v - 1 for v in c.values())} of {sum(c.values())}")
    long_pos = sum(1 for r in main_rows if r["label"] == "1"
                   and (lambda lo, hi: hi - lo)(*scene_ranges[r["movie"]][int(r["scene_a"])]) > LONG_SCENE)
    print(f"positives from scenes over {LONG_SCENE} shots: {long_pos} of {len(main_rows) // 2} "
          f"({100 * long_pos / (len(main_rows) // 2):.1f}%)")
    per_movie_pos = sorted(c["1"] for c in per_movie.values())
    print(f"positives per movie: min {per_movie_pos[0]}, median {per_movie_pos[len(per_movie_pos) // 2]}, "
          f"max {per_movie_pos[-1]}, movies at the cap {sum(p == 300 for p in per_movie_pos)}")


if __name__ == "__main__":
    main()
