#!/usr/bin/env python3
"""Markdown tables for task 8 from results/blackout.csv (eval_blackout.py), plus how much of the frame the blackout covers.

Usage:
  python3 -I scripts/blackout/blackout_report.py --csv results/blackout.csv --boxes-dir data/boxes --pairs data/pairs.csv \
      --readings results/blackout_readings.md --out results/blackout.md

Every number comes from the CSV (or the area summary computed here). Cells are `value [95% CI]` from the movie bootstrap.
The readings file holds blocks `## <key>` (keys: headline, specific, subsets, sanity) printed under the matching table.
"""
import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

DEFAULT_MODES, DEFAULT_CONTROLS = ["person", "random"], ["person:random"]
LABEL = {"dino": "DINO", "clip": "CLIP", "dino_clip": "DINO+CLIP", "qwen": "Qwen emb.", "dinov3": "DINOv3", "dinov3_clip": "DINOv3+CLIP", "clip_full": "CLIP full", "qwen8b": "Qwen 8B"}


def run_name(r: str) -> str:
    fam, setting = r.rsplit("_", 1)
    return f"{LABEL[fam]} {'plain' if setting == 'plain' else 'fallback (_fb)'}"


def cell(r: pd.Series, k: str) -> str:
    return f"{r[f'drop_{k}']:+.3f} [{r[f'drop_{k}_lo']:+.3f}, {r[f'drop_{k}_hi']:+.3f}]"


def table(d: pd.DataFrame, subset: str, variants: list[str], metric: str) -> str:
    rows = []
    for run in sorted(set(d.run), key=lambda r: (r.rsplit("_", 1)[0], r.endswith("_fb"))):
        o = d[(d.run == run) & (d.variant == "orig") & (d.subset == subset)].iloc[0]
        cells = [run_name(run), f"{o[metric]:.3f}"]
        for v in variants:
            cells.append(cell(d[(d.run == run) & (d.variant == v) & (d.subset == subset)].iloc[0], metric))
        rows.append("| " + " | ".join(cells) + " |")
    head = ["model", f"original {metric}"] + variants
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + rows)


def area_summary(boxes_dir: Path, pairs: str, modes: list[str], score: float = 0.5) -> str:
    """Share of test shots with a detected person and the mean fraction of the frame blacked out, for the person condition and
    for the random control, measured by running the real masker (blackout.py) on a white 200x200 frame."""
    sys.path[:0] = [str(d) for d in Path(__file__).resolve().parents[1].iterdir() if d.is_dir()]
    from blackout import Blackout

    d = pd.read_csv(pairs)
    movies = sorted(set(d[(d.split == "test") & (d.main == 1)].movie))
    maskers = {m: Blackout(str(boxes_dir), m, score) for m in modes}
    white = Image.new("RGB", (200, 200), (255, 255, 255))
    n = 0
    areas: dict[str, list[float]] = {m: [] for m in modes}
    for movie in movies:
        z = np.load(boxes_dir / f"{movie}.npz")
        for shot in z["shots"]:
            n += 1
            if not len(maskers[modes[0]].boxes(movie, int(shot))):  # same altered set in every mode
                continue
            for mode, mk in maskers.items():
                dark = (np.asarray(mk(movie, int(shot), white)).sum(2) == 0).mean()  # the white probe frame turns black where removed
                areas[mode].append(float(dark))
    cov = len(areas[modes[0]])
    fmt = lambda a: f"mean {np.mean(a):.1%}, median {np.median(a):.1%}, 90th percentile {np.percentile(a, 90):.1%}"  # noqa: E731
    per_mode = "; ".join(f"{m}: {fmt(v)}" for m, v in areas.items())
    return (f"On the {len(movies)} test movies, {cov} of {n} shots ({cov / n:.1%}) have at least one detected person at "
            f"score >= {score}. On those shots the fraction of the frame that is black (removed) is, per mode, {per_mode}. "
            "(`random` boxes can overlap each other, so their union is smaller than the person boxes; the `_shift` controls move the "
            "same mask and keep the area exactly. For `keep*` modes the black part is the background.)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--boxes-dir", required=True, type=Path)
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--readings", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--modes", nargs="+", default=DEFAULT_MODES)
    ap.add_argument("--controls", nargs="+", default=DEFAULT_CONTROLS, help="mode:control pairs")
    ap.add_argument("--title", default="Task 8: person blackout ablation (test)")
    a = ap.parse_args()
    d = pd.read_csv(a.csv)
    readings = {}
    if a.readings and Path(a.readings).exists():
        parts = re.split(r"^## (\S+)\s*$", Path(a.readings).read_text(), flags=re.M)
        readings = {parts[i]: parts[i + 1].strip() for i in range(1, len(parts) - 1, 2)}
    default = a.modes == DEFAULT_MODES and a.controls == DEFAULT_CONTROLS
    pre, re_ = [f"pre_{m}" for m in a.modes], [f"re_{m}" for m in a.modes]
    pv = pre + re_ if default else None
    mode_text = ("`*_person`: detected people filled black. `*_random`: the control, black boxes of the same sizes at random places."
                 if default else
                 "Modes: `person` all detected people black; `largest` only the largest person black; `keep` only the people kept, "
                 "the background black; `*_shift` is the area-matched control of the mode before it: the same mask moved by a "
                 "random wrap-around offset (it can still land on people).")
    rv = [f"{k}_{c.split(':')[0]}_minus_{c.split(':')[1]}" for k in ("pre", "re") for c in a.controls]
    n_all = int(d[(d.subset == "all")].n_pairs.iloc[0])
    sec = [
        f"# {a.title}\n",
        f"{n_all:,} test main pairs, 64 movies, 5-seed mean logits, drops are variant minus original on the same pairs, 95% CIs "
        "resample the test movies (1,000 resamples). Person boxes come from torchvision Faster R-CNN (COCO, score >= 0.5, run at "
        "480 px on `img_1`). `pre_*`: the model trained on original frames, scored on altered frames. `re_*`: a model retrained "
        f"(same frozen setting) on altered frames. {mode_text} Frames without a detected person are identical in all conditions.\n",
        area_summary(a.boxes_dir, a.pairs, a.modes) + "\n"]
    blocks = ([
        ("headline", "Balanced accuracy drop, all test pairs", table(d, "all", pv, "bal")),
        ("headline_auc", "ROC-AUC drop, all test pairs", table(d, "all", pv, "auc"))] if default else [
        ("pre", "Pretrained model on altered frames: balanced accuracy drop, all test pairs", table(d, "all", pre, "bal")),
        ("pre_auc", "Pretrained model on altered frames: ROC-AUC drop, all test pairs", table(d, "all", pre, "auc")),
        ("re", "Model retrained on altered frames: balanced accuracy drop, all test pairs", table(d, "all", re_, "bal")),
        ("re_auc", "Model retrained on altered frames: ROC-AUC drop, all test pairs", table(d, "all", re_, "auc"))]) + [
        ("specific", "Person minus random (negative = blacking out people hurts MORE than the same area elsewhere), all test pairs, ROC-AUC"
         if default else "Mode minus its control (positive = the mode scores higher than its control), all test pairs, ROC-AUC",
         table(d, "all", rv, "auc")),
        ("specific_bal", "Person minus random, all test pairs, balanced accuracy" if default else
         "Mode minus its control, all test pairs, balanced accuracy", table(d, "all", rv, "bal")),
    ] + ([
        ("subsets", "ROC-AUC drop when both shots were altered (both have a detected person)", table(d, "both", pv, "auc")),
        ("subsets_one", "ROC-AUC drop when exactly one shot was altered", table(d, "one", pv, "auc"))] if default else [])
    for key, title, tbl in blocks:
        sec.append(f"## {title}\n\n{tbl}\n")
        if key in readings:
            sec.append(readings[key] + "\n")
    z = d[d.subset == "none"]
    n_none = int(z.n_pairs.iloc[0])
    pre_max = z[z.variant.isin(pre)].drop_auc.abs().max()
    re_drops = z[z.variant.isin(re_)].drop_auc  # retrained variants only, not the mode-minus-control rows
    sec.append(f"## Sanity: pairs where no frame was altered\n\n{n_none:,} test pairs have no detected person in either shot, so their "
               f"features are identical in every condition. The largest absolute AUC change of a pretrained model on them is {pre_max:.4f} "
               "(0 for deterministic extractors such as DINO and CLIP, small but nonzero for Qwen bf16 embeddings). Retrained models differ there only by retraining noise: ROC-AUC change "
               f"{re_drops.min():+.3f} to {re_drops.max():+.3f}.\n")
    if "sanity" in readings:
        sec.append(readings["sanity"] + "\n")
    Path(a.out).write_text("\n".join(sec))
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
