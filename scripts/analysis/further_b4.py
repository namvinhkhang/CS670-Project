#!/usr/bin/env python3
"""Task 13 B4: are the features color-bound? DINO and CLIP (full frame) on grayscale frames against color frames.

Usage:
  /home/jerry/miniconda3/envs/movienet/bin/python -I scripts/analysis/further_b4.py --root . --out results/further_b4.md \
      [--readings results/further_b4_readings.md]

Inputs from `scripts/pipelines/run_further_analysis.sh gray b4`: cosine on features_gray/<family>, the `_fb` MLP trained on color frames (results/task13
preds_<family>_fb_t13), the same model scored on gray frames (pretrained, `_on_gray`) and the `_fb` MLP retrained on gray frames
(`_fb_gray`). Test main pairs. Per comparison (gray minus color on identical pairs, each variant with its own val cutoff):
balanced accuracy and AUC (all, neighbor, far), recall of same-scene pairs per color-similarity bin of evaluate.py (`hist_sim` < 0.3,
0.3-0.5, 0.5-0.7, >= 0.7) with the false-same rate of all negatives (the operating point), and the AUC inside each color bin (positives
and negatives of that bin only, cutoff-free). 95% CIs from 1,000 movie resamples.
Reading: if gray features recover recall on low-color-similarity positives without losing elsewhere, color was misleading the
features; if gray loses everywhere, color is part of the signal.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path[:0] = [str(d) for d in Path(__file__).resolve().parents[1].iterdir() if d.is_dir()]  # python -I drops the script dir from sys.path
from evaluate import auc, bal_acc, load_model, md, val_cutoff  # noqa: E402
from further_common import ci, fmt, load_pairs, movie_resamples, readings  # noqa: E402

EDGES, BIN_NAMES = [-np.inf, 0.3, 0.5, 0.7, np.inf], ["lt0.3", "0.3-0.5", "0.5-0.7", "ge0.7"]


def comparisons(root: Path) -> list[tuple[str, str, str]]:
    """(label, color spec, gray spec)."""
    t = root / "results/task13"
    out = []
    for fam in ("dino", "clip_full"):
        color_cos = root / "results/preds_base_dino_cos.csv" if fam == "dino" else t / "preds_base_clip_full_cos.csv"
        out += [(f"{fam} cosine", str(color_cos), str(t / f"gray/preds_base_{fam}_cos.csv")),
                (f"{fam}_fb pretrained (color model on gray)", str(t / f"preds_{fam}_fb_t13_?.csv"), str(t / f"preds_{fam}_fb_t13_on_gray_?.csv")),
                (f"{fam}_fb retrained on gray", str(t / f"preds_{fam}_fb_t13_?.csv"), str(t / f"preds_{fam}_fb_gray_?.csv"))]
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--readings", type=Path, default=None)
    a = ap.parse_args()

    d = load_pairs(a.root)
    y, tier = d.label.to_numpy(), d.tier.to_numpy()
    main_ = (d.main == 1).to_numpy()
    val, test = main_ & (d.split == "val").to_numpy(), main_ & (d.split == "test").to_numpy()
    hbin = np.digitize(d.hist_sim.to_numpy(), EDGES[1:-1])  # [a, b) bins as in evaluate.py
    res = movie_resamples(np.flatnonzero(test), d.movie.to_numpy())
    keys = (["bal_all", "auc_all", "bal_neighbor", "auc_neighbor", "bal_far", "auc_far", "false_same"]
            + [f"recall_{b}" for b in BIN_NAMES] + [f"auc_in_{b}" for b in BIN_NAMES])

    def metrics(sc: np.ndarray, cut: float, r: np.ndarray) -> np.ndarray:
        v = []
        for t in ("all", "neighbor", "far"):
            k = r if t == "all" else r[np.isin(tier[r], ["same_scene", t])]
            v += [bal_acc(sc[k], y[k], cut), auc(sc[k], y[k])]
        v.append(float((sc[r][y[r] == 0] >= cut).mean()))
        pos = r[y[r] == 1]
        v += [float((sc[pos][hbin[pos] == b] >= cut).mean()) for b in range(4)]
        v += [auc(sc[r][hbin[r] == b], y[r][hbin[r] == b]) for b in range(4)]
        return np.array(v)

    rows = []
    for label, cspec, gspec in comparisons(a.root):
        sc = {k: load_model(f"x={s}", len(d))[1] for k, s in (("color", cspec), ("gray", gspec))}
        cut = {k: val_cutoff(v[val], y[val]) for k, v in sc.items()}
        it = np.flatnonzero(test)
        pt = {k: metrics(sc[k], cut[k], it) for k in sc}
        bs = np.array([metrics(sc["gray"], cut["gray"], r) - metrics(sc["color"], cut["color"], r) for r in res])
        row = {"comparison": label}
        for j, k in enumerate(keys):
            lo, hi = ci(bs[:, j])
            row.update({f"color_{k}": pt["color"][j], f"gray_{k}": pt["gray"][j], f"diff_{k}": pt["gray"][j] - pt["color"][j],
                        f"diff_{k}_lo": lo, f"diff_{k}_hi": hi})
        rows.append(row)
        print(f"{label}: bal color {pt['color'][0]:.3f} gray {pt['gray'][0]:.3f}", flush=True)
    tab = pd.DataFrame(rows).set_index("comparison")
    tab.to_csv(a.out.with_suffix(".csv"), float_format="%.4f")
    n_bin = [int(((hbin == b) & test & (y == 1)).sum()) for b in range(4)]

    def table(cols: list[str]) -> str:
        show = pd.DataFrame(index=tab.index)
        for k in cols:
            show[k] = [f"{c:.3f} / {g:.3f}, {fmt(x, lo, hi, True)}" for c, g, x, lo, hi in
                       zip(tab[f"color_{k}"], tab[f"gray_{k}"], tab[f"diff_{k}"], tab[f"diff_{k}_lo"], tab[f"diff_{k}_hi"])]
        return md(show)

    lines = ["# B4: grayscale against color frames (test, main pairs, 64 movies)", "",
             "Planned in advance (tasks.md 13 B4). Each cell: color / gray, then gray minus color [95% CI] on identical pairs (1,000 movie "
             "resamples); each variant has its own val cutoff. `pretrained` = the `_fb` MLP trained on color frames, scored on gray frames; "
             "`retrained` = trained on gray frames. Color reference for the MLPs is a fresh 5-seed run of the same setting (`_fb_t13`). "
             f"Same-scene test pairs per color bin: {', '.join(f'{b} {n}' for b, n in zip(BIN_NAMES, n_bin))}. Recall differences mix "
             "ranking and operating point (see `false_same`); the AUC inside a color bin is cutoff-free.", ""]
    lines += readings(a.readings)
    lines += ["## Balanced accuracy and AUC", "", table(["bal_all", "auc_all", "bal_neighbor", "bal_far"]), "",
              "## Recall of same-scene pairs by color similarity, and false-same rate", "", table([f"recall_{b}" for b in BIN_NAMES] + ["false_same"]), "",
              "## AUC inside each color-similarity bin", "", table([f"auc_in_{b}" for b in BIN_NAMES]), ""]
    a.out.write_text("\n".join(lines))
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
