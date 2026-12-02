#!/usr/bin/env python3
"""Turn the hand-sorted error sample into results/error_analysis.md (task 10): counts per category, split by error type and tier,
plus one image per category with up to 3 example pairs.

Usage:
  /home/jerry/miniconda3/envs/movienet/bin/python -I scripts/error_report.py --dir results/error_analysis --frames frames \
      --out results/error_analysis.md [--readings results/error_analysis/readings.md]

Inputs in --dir: sample.csv (error_sample.py) and categories.csv (item,category), filled by looking at the sheets.
"""
import argparse
import sys
from pathlib import Path

import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from error_sample import render  # noqa: E402

CATS = {
    "close_up": "close-up or detail with no place in view (hands, objects, faces on blank background, blurred or near-black frames)",
    "returning_place": "false same: a different scene in the same place or set (or the same character in similar light)",
    "label_doubt": "false same between neighbor scenes that look like one continuous scene, so the label itself is arguable",
    "unrelated_in_scene": "missed same: one scene label covers frames of different places or subjects (establishing shot, insert, cutaway)",
    "true_miss": "none of the above: the frames show what a person would use, and the model is still wrong",
}


def md(df: pd.DataFrame) -> str:
    head = "| " + " | ".join([df.index.name or ""] + [str(c) for c in df.columns]) + " |"
    rows = ["| " + " | ".join([str(i)] + [str(v) for v in r]) + " |" for i, r in zip(df.index, df.to_numpy())]
    return "\n".join([head, "|" + "---|" * (df.shape[1] + 1)] + rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--frames", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--readings", default=None)
    a = ap.parse_args()
    d = Path(a.dir)
    s = pd.read_csv(d / "sample.csv").merge(pd.read_csv(d / "categories.csv"), on="item", validate="one_to_one")
    assert len(s) == 50 and set(s.category) <= set(CATS), "every sampled item needs one known category"
    s["error"] = s.label.map({1: "missed same", 0: "false same"})

    order = list(CATS)
    tot = s.category.value_counts().reindex(order).fillna(0).astype(int)
    by_err = pd.crosstab(s.category, s.error).reindex(order).fillna(0).astype(int)
    by_tier = pd.crosstab(s.category, s.tier).reindex(order).fillna(0).astype(int)
    t = pd.concat([tot.rename("n"), (tot / len(s)).map("{:.2f}".format).rename("share"), by_err, by_tier], axis=1)
    t.index.name = "category"

    lines = ["# Error analysis (task 10)", "",
             f"{len(s)} wrong test predictions of the MLP on Qwen3-VL-Embedding features with the fallbacks (`qwen_fb`, 5-seed mean logit, "
             "val cutoff), drawn at random (seed 0, at most 3 per movie) from all errors on the 64 test movies, by "
             "`scripts/error_sample.py`. One rater (Claude) sorted them by looking at the two frames, with `results/error_analysis/sheet_*.jpg` "
             "open; labels in `results/error_analysis/categories.csv`. A category is a judgment, not a measurement, and the sample is small: "
             "a share of 0.10 is 5 items.", "",
             "## Categories", ""] + [f"- `{k}`: {v}" for k, v in CATS.items()] + ["", "## Counts", "", md(t), ""]
    if a.readings and Path(a.readings).exists():
        lines += ["## Readings", "", Path(a.readings).read_text().strip(), ""]
    lines += ["## Examples", ""]
    for c in order:
        ex = s[s.category == c].sort_values("score", key=lambda x: -x.abs()).head(3)  # most confident wrong calls first
        tiles = [render(r, Path(a.frames)) for r in ex.itertuples()]
        w = max(x.width for x in tiles)
        im = Image.new("RGB", (w, sum(x.height + 6 for x in tiles)), "white")
        y = 0
        for x in tiles:
            im.paste(x, (0, y))
            y += x.height + 6
        fn = f"examples_{c}.jpg"
        im.save(d / fn, quality=88)
        lines += [f"### {c} (items {', '.join(map(str, ex.item))})", "", f"![{c}]({d.name}/{fn})", ""]
    Path(a.out).write_text("\n".join(lines))
    print(md(t))


if __name__ == "__main__":
    main()
