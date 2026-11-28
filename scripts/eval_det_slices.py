#!/usr/bin/env python3
"""Shot-scale and people-count slices with detector boxes next to the MovieNet-box version (task 7b follow-up).

Usage:
  python3 -I scripts/eval_det_slices.py --movienet results/eval_after_test.csv --detector results/eval_after_det_test.csv \
      --readings results/eval_det_readings.md --out results/eval_det_slices.md

Both CSVs come from evaluate.py on the `_fb` models (same pairs, same resamples), only --slices differs (data/pair_slices.csv,
MovieNet img_1 boxes, 27% of pairs; data/pair_slices_det.csv, detector boxes at score 0.5, 79%). Cells are balanced accuracy
with the 95% movie-bootstrap half-width, `n` is the number of pairs in the cell. Readings file blocks: `## scale`, `## people`.
"""
import argparse
import re
from pathlib import Path

import pandas as pd

MODELS = ["dino", "clip", "dino_clip", "qwen", "vlm"]
LABEL = {"dino": "MLP DINO", "clip": "MLP CLIP", "dino_clip": "MLP DINO+CLIP", "qwen": "MLP Qwen emb.", "vlm": "zero-shot VLM"}
SCALE = ["boxes_both", "scale_same", "scale_diff", "scale_wide+wide", "scale_wide+medium", "scale_wide+close",
         "scale_medium+medium", "scale_medium+close", "scale_close+close"]
PEOPLE = ["people_1+1", "people_1+2", "people_1+3", "people_2+2", "people_2+3", "people_3+3"]


def table(d: pd.DataFrame, slices: list[str]) -> str:
    head = ["slice", "n pairs"] + [LABEL[m] for m in MODELS]
    rows = []
    for s in slices:
        r = d[(d.slice == s) & (d.kind == "two")]
        if r.empty:
            continue
        n = int(r[r.model == "dino"].iloc[0][["n_pos", "n_neg"]].sum())
        cells = []
        for m in MODELS:
            x = r[r.model == m].iloc[0]
            cells.append(f"{x.bal:.3f} (±{(x.bal_hi - x.bal_lo) / 2:.3f})")
        rows.append("| " + " | ".join([s.replace("scale_", "").replace("people_", ""), f"{n:,}"] + cells) + " |")
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--movienet", required=True)
    ap.add_argument("--detector", required=True)
    ap.add_argument("--readings", default=None)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    mv, de = pd.read_csv(a.movienet), pd.read_csv(a.detector)
    readings = {}
    if a.readings and Path(a.readings).exists():
        parts = re.split(r"^## (\S+)\s*$", Path(a.readings).read_text(), flags=re.M)
        readings = {parts[i]: parts[i + 1].strip() for i in range(1, len(parts) - 1, 2)}
    out = ["# Shot scale and people count with detector boxes (test, `_fb` models)\n",
           "Balanced accuracy, `_fb` fallback models (5-seed ensembles) and the zero-shot VLM, test pairs, cutoff from val. Shot scale = largest "
           "person box share of the frame cut at terciles of the train shots. The detector rows use Faster R-CNN boxes (score >= 0.5) and cover "
           "every pair whose two shots both have a detected person (79% of test pairs); the MovieNet rows use the annotated `img_1` boxes (27%). "
           "Detector boxes include background people, so a shot's scale and people count are not the same quantities as in the MovieNet rows. "
           "Terciles are recomputed for each box source from its own train shots.\n"]
    for key, title, sl in (("scale", "Shot scale of the two shots", SCALE), ("people", "People in view (1, 2, 3 or more)", PEOPLE)):
        out.append(f"## {title}, detector boxes\n\n{table(de, sl)}\n")
        if key in readings:
            out.append(readings[key] + "\n")
        out.append(f"### Same slices, MovieNet boxes (previous result)\n\n{table(mv, sl)}\n")
    Path(a.out).write_text("\n".join(out))
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
