#!/usr/bin/env python3
"""Task 11: add the MovieNet `story` segment of each pair's two shots to the per-pair slice table.

Usage:
  python3 -I scripts/data/story_slices.py --pairs data/pairs.csv --slices data/pair_slices_det.csv \
      --annotations annotation.v1/annotation --out data/pair_slices_story.csv

Story segments are synopsis paragraphs tied to shot ranges, coarser than scenes (median 11 per movie, 292 of 318 movies). They are
not a clean partition: about a quarter of scenes fall outside every segment, neighboring segments overlap by a shot or two, and
some scenes straddle two segments. So a shot gets a story id only when exactly one segment covers it (`[start, end)`, the scene
convention); shots in no segment or in an overlap get NaN, and a pair is same-story / different-story only when both ids are known.
Output: the slice table plus `story_a`, `story_b` (segment index or NaN). evaluate.py turns them into story_* slices.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def story_ids(ann_path: Path) -> dict[int, int]:
    """shot -> index of the one story segment that covers it (shots covered by none or by several are left out)."""
    story = json.load(open(ann_path)).get("story") or []
    cover: dict[int, list[int]] = {}
    for i, seg in enumerate(story):
        start, end = seg["shot"]
        for s in range(start, end):
            cover.setdefault(s, []).append(i)
    return {s: ids[0] for s, ids in cover.items() if len(ids) == 1}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--slices", required=True)
    ap.add_argument("--annotations", required=True, type=Path)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    d = pd.read_csv(a.pairs)
    s = pd.read_csv(a.slices)
    assert len(s) == len(d) and (s.pair_id == np.arange(len(d))).all()
    ids = {m: story_ids(a.annotations / f"{m}.json") for m in sorted(set(d.movie) | set(d.movie_b))}
    s["story_a"] = [ids[m].get(int(x), np.nan) for m, x in zip(d.movie, d.shot_a)]
    s["story_b"] = [ids[m].get(int(x), np.nan) for m, x in zip(d.movie_b, d.shot_b)]
    # other-movie pairs: segment indices of two different movies are not comparable
    s.loc[d.main == 0, ["story_a", "story_b"]] = np.nan
    s.to_csv(a.out, index=False)
    main_test = (d.split == "test") & (d.main == 1)
    known = s.story_a.notna() & s.story_b.notna()
    same = known & (s.story_a == s.story_b)
    for lab, name in ((1, "positives"), (0, "negatives")):
        m = main_test & (d.label == lab)
        print(f"test {name}: {m.sum()}, story known for both shots {(m & known).sum()}, same story {(m & same).sum()}")
    for tier in ("neighbor", "far"):
        m = main_test & (d.tier == tier) & known
        print(f"test {tier} negatives with known story: {m.sum()}, same story {(m & same).sum()} ({(m & same).sum() / max(m.sum(), 1):.3f})")
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
