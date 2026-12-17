#!/usr/bin/env python3
"""Task 13 D2: movie look or place? Does a score tell other movies apart through the people or through the rest of the frame?

Usage:
  /home/jerry/miniconda3/envs/movienet/bin/python -I scripts/analysis/further_d2.py --root . --out results/further_d2.md \
      [--readings results/further_d2_readings.md]

Three frame conditions, all from task 8 / 8b / 8q: orig (no mask), person (detected people blacked out) and shift (the same mask moved
by a random wrap-around offset, the area-matched control). Scorers per condition: untrained cosine (DINO, CLIP full frame, Qwen, from
features/, features_person/, features_person_shift/), the `_fb` MLP trained on original frames and scored on masked ones (pretrained),
and the `_fb` MLP retrained on masked frames (retrained). Test pairs, 64 movies. Per scorer and condition:
  movie AUC   far negatives (same movie, other scene) against other_movie negatives: how much the score carries movie identity
  scene AUC   same-scene pairs against far negatives: the in-movie task
  other-movie bal   balanced accuracy of same-scene pairs against other_movie negatives at the condition's val cutoff
and the paired differences person minus orig, shift minus orig, person minus shift, 95% CI from 1,000 movie resamples.
Reading: if blacking out people lowers the movie AUC more than the moved mask, the people (cast, costume) carry movie identity; if the
moved mask lowers it more, the rest of the frame (style, sets) does. Movie look that is constant inside a movie cannot help the in-movie
task, so movie AUC and scene AUC can move apart.
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path[:0] = [str(d) for d in Path(__file__).resolve().parents[1].iterdir() if d.is_dir()]  # python -I drops the script dir from sys.path
from baselines import cosine_scores  # noqa: E402
from evaluate import auc, bal_acc, load_model, md, val_cutoff  # noqa: E402
from further_common import ci, fmt, load_pairs, movie_resamples, readings  # noqa: E402

CONDS = ("orig", "person", "shift")
FEAT_DIR = {"orig": "features", "person": "features_person", "shift": "features_person_shift"}


def scorers(root: Path) -> dict[str, dict[str, str]]:
    """name -> condition -> evaluate.py spec (or 'cos:<family>')."""
    out = {f"{f}_cos": {c: f"cos:{f}" for c in CONDS} for f in ("dino", "clip_full", "qwen")}
    for fam, tag, sub in (("dino", "t8b", "task8b"), ("clip_full", "t8b", "task8b"), ("dino_clip", "t8b", "task8b"), ("qwen", "t8q", "task8q")):
        base = root / "results" / sub / f"preds_{fam}_fb_{tag}"
        out[f"{fam}_fb pretrained"] = {"orig": f"{base}_?.csv", "person": f"{base}_on_person_?.csv", "shift": f"{base}_on_person_shift_?.csv"}
        out[f"{fam}_fb retrained"] = {"orig": f"{base}_?.csv", "person": f"{base}_person_?.csv", "shift": f"{base}_person_shift_?.csv"}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--readings", type=Path, default=None)
    a = ap.parse_args()

    d = load_pairs(a.root)
    rows_csv = list(csv.DictReader(open(a.root / "data/pairs.csv")))
    y, tier, movie = d.label.to_numpy(), d.tier.to_numpy(), d.movie.to_numpy()
    test = (d.split == "test").to_numpy()
    val_main = ((d.split == "val") & (d.main == 1)).to_numpy()
    masks = {"movie": test & np.isin(tier, ["far", "other_movie"]), "scene": test & np.isin(tier, ["same_scene", "far"]),
             "other": test & np.isin(tier, ["same_scene", "other_movie"])}
    target = {"movie": (tier == "far").astype(int), "scene": y, "other": y}  # movie AUC: far = 1, other_movie = 0
    res = movie_resamples(np.flatnonzero(test), movie)

    out = []
    for name, spec in scorers(a.root).items():
        sc = {}
        for c, s in spec.items():
            sc[c] = cosine_scores(rows_csv, a.root / FEAT_DIR[c] / s[4:]) if s.startswith("cos:") else load_model(f"x={s}", len(d))[1]
        cut = {c: val_cutoff(sc[c][val_main], y[val_main]) for c in CONDS}

        def metrics(r: np.ndarray, c: str) -> np.ndarray:
            v = []
            for k in ("movie", "scene"):
                rr = r[masks[k][r]]
                v.append(auc(sc[c][rr], target[k][rr]))
            rr = r[masks["other"][r]]
            v.append(bal_acc(sc[c][rr], y[rr], cut[c]))
            return np.array(v)

        pt = {c: metrics(np.flatnonzero(test), c) for c in CONDS}
        bs = {c: np.array([metrics(r, c) for r in res]) for c in CONDS}
        row = {"scorer": name}
        for c in CONDS:
            for j, k in enumerate(("movie_auc", "scene_auc", "other_bal")):
                row[f"{c}_{k}"] = pt[c][j]
        for lab, (c1, c2) in {"person_minus_orig": ("person", "orig"), "shift_minus_orig": ("shift", "orig"), "person_minus_shift": ("person", "shift")}.items():
            for j, k in enumerate(("movie_auc", "scene_auc", "other_bal")):
                row[f"{lab}_{k}"] = pt[c1][j] - pt[c2][j]
                row[f"{lab}_{k}_lo"], row[f"{lab}_{k}_hi"] = ci(bs[c1][:, j] - bs[c2][:, j])
        out.append(row)
        print(f"{name:24s} movie AUC orig {pt['orig'][0]:.3f} person {pt['person'][0]:.3f} shift {pt['shift'][0]:.3f}", flush=True)
    tab = pd.DataFrame(out).set_index("scorer")
    tab.to_csv(a.out.with_suffix(".csv"), float_format="%.4f")

    n = {k: int(masks[k].sum()) for k in masks}
    lines = ["# D2: movie look or place? (test pairs, 64 movies)", "",
             "Planned in advance (tasks.md 13 D2). Conditions: orig, person (detected people blacked out), shift (the same mask moved, the "
             "area-matched control of task 8b). `movie AUC` = far negatives against other_movie negatives "
             f"({n['movie']} pairs; above 0.5 = the score is higher inside one movie), `scene AUC` = same-scene against far ({n['scene']} pairs), "
             f"`other-movie bal` = same-scene against other_movie at the condition's val cutoff ({n['other']} pairs). Pretrained = `_fb` MLP "
             "trained on original frames, scored on masked frames; retrained = trained on masked frames. CLIP is the full-frame version (task 11), "
             "because the cropped CLIP's controls are not area-matched inside its crop. 95% CIs from 1,000 movie resamples.", ""]
    lines += readings(a.readings)
    for k, title in (("movie_auc", "Movie AUC (far against other_movie)"), ("scene_auc", "Scene AUC (same scene against far)"),
                     ("other_bal", "Other-movie balanced accuracy")):
        show = pd.DataFrame({c: tab[f"{c}_{k}"].map("{:.3f}".format) for c in CONDS})
        for lab in ("person_minus_orig", "shift_minus_orig", "person_minus_shift"):
            show[lab.replace("_", " ")] = [fmt(x, lo, hi, True) for x, lo, hi in zip(tab[f"{lab}_{k}"], tab[f"{lab}_{k}_lo"], tab[f"{lab}_{k}_hi"])]
        show.index.name = "scorer"
        lines += [f"## {title}", "", md(show), ""]
    a.out.write_text("\n".join(lines))
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
