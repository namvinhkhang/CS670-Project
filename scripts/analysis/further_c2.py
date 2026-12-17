#!/usr/bin/env python3
"""Task 13 C2 follow-up: model accuracy on the human-check items where the two annotators agree against where they differ.

Usage:
  /home/jerry/miniconda3/envs/movienet/bin/python -I scripts/analysis/further_c2.py --root . --out results/further_c2.md

Items from task 10 (`results/human_check/`: key.csv, labels_a.csv, labels_b.csv; answers same / different / can't tell). Groups among the
items both annotators answered same or different: `agree, both right`, `agree, both wrong` (both against the label), `disagree`.
Models at their val cutoffs (as evaluate.py); accuracy per group with a Wilson 95% interval. 100 items, so the cells are tiny and
descriptive only.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path[:0] = [str(d) for d in Path(__file__).resolve().parents[1].iterdir() if d.is_dir()]  # python -I drops the script dir from sys.path
from evaluate import md  # noqa: E402
from further_common import cutoffs, load_models, load_pairs  # noqa: E402
from score_recheck import wilson  # noqa: E402

MODELS = ["qwen_fb", "dino_clip_fb", "vlm"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--models", nargs="+", default=None, help="model names (default: the task 13 list); e.g. vlm4b for a separate run")
    a = ap.parse_args()
    global MODELS
    MODELS = a.models or MODELS

    h = a.root / "results/human_check"
    k = pd.read_csv(h / "key.csv").merge(pd.read_csv(h / "labels_a.csv").rename(columns={"answer": "a"}), on="item") \
        .merge(pd.read_csv(h / "labels_b.csv").rename(columns={"answer": "b"}), on="item")
    assert len(k) == 100, len(k)
    d = load_pairs(a.root)
    models = load_models(a.root, MODELS, len(d))
    cuts = cutoffs(models, d)
    ans = {"same": 1, "different": 0}
    both = k.a.isin(ans) & k.b.isin(ans)
    ra, rb = k.a.map(ans), k.b.map(ans)
    group = np.where(~both, "not both answered", np.where(ra != rb, "disagree",
                     np.where(ra == k.label, "agree, both right", "agree, both wrong")))
    rows = []
    for g in ["agree, both right", "agree, both wrong", "disagree", "not both answered"]:
        sel = group == g
        row = {"group": g, "items": int(sel.sum()), "same-scene items": int(k.label[sel].sum())}
        for nm in MODELS:
            right = int(((models[nm][k.pair_id[sel]] >= cuts[nm]).astype(int) == k.label[sel]).sum())
            lo, hi = wilson(right, max(int(sel.sum()), 1))
            row[nm] = f"{right}/{int(sel.sum())} = {right / max(int(sel.sum()), 1):.3f} [{lo:.3f}, {hi:.3f}]"
        rows.append(row)
    tab = pd.DataFrame(rows).set_index("group")
    tab.to_csv(a.out.with_suffix(".csv"))
    lines = ["# C2 follow-up: model accuracy where the annotators agree or differ (task 10 human check)", "",
             "100 test pairs, two annotators. Groups among items both answered same or different. Models at their val cutoffs; accuracy with "
             "Wilson 95% intervals. Tiny cells, descriptive only (not planned as a test).", "", md(tab), ""]
    a.out.write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
