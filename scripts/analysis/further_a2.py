#!/usr/bin/env python3
"""Task 13 A2: which input channel does the MLP use, the product f(a)*f(b) or the absolute difference |f(a)-f(b)|?

Usage:
  /home/jerry/miniconda3/envs/movienet/bin/python -I scripts/analysis/further_a2.py --root . --out results/further_a2.md \
      [--readings results/further_a2_readings.md]

Runs from `scripts/pipelines/run_further_analysis.sh a2` (train_pair_mlp.py --channels product|diff, frozen hyperparameters, 5 seeds, standardized as
before) in results/task13/, against the existing both-channel models (results/preds_<family>[_fb]_?.csv). Val AUC first (the 5-seed
ensemble on val main pairs, and the seed mean of the best-epoch val AUC from the run records), then test balanced accuracy and AUC
with the channel model minus the both-channel model on identical pairs, 95% CI from 1,000 movie resamples.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path[:0] = [str(d) for d in Path(__file__).resolve().parents[1].iterdir() if d.is_dir()]  # python -I drops the script dir from sys.path
from evaluate import auc, load_model, md, val_cutoff  # noqa: E402
from further_common import compare, fmt, load_pairs, movie_resamples, readings  # noqa: E402

FAMILIES = ["dino", "dino_clip", "qwen"]
CHANNELS = ["both", "product", "diff"]


def spec(root: Path, fam: str, sfx: str, ch: str) -> Path:
    return root / ("results" if ch == "both" else "results/task13") / f"preds_{fam}{sfx}{'' if ch == 'both' else '_' + ch}_?.csv"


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
    res = movie_resamples(np.flatnonzero(test), d.movie.to_numpy())
    slices = {"all": test, "neighbor": test & np.isin(tier, ["same_scene", "neighbor"]), "far": test & np.isin(tier, ["same_scene", "far"])}
    rows = []
    for fam in FAMILIES:
        for sfx in ("", "_fb"):
            p = {ch: spec(a.root, fam, sfx, ch) for ch in CHANNELS}
            if not all(sorted(q.parent.glob(q.name)) for q in p.values()):
                print(f"{fam}{sfx}: runs missing, skipped")
                continue
            sc = {ch: load_model(f"x={q}", len(d))[1] for ch, q in p.items()}
            cut = {ch: val_cutoff(sc[ch][val], y[val]) for ch in CHANNELS}
            for ch in CHANNELS:
                seed_auc = [json.loads(f.read_text())["best_val_auc"] for f in sorted(p[ch].parent.glob(p[ch].name.replace("?.csv", "?.json")))]
                row = {"model": f"{fam}{sfx}", "channels": ch, "val_auc_ensemble": auc(sc[ch][val], y[val]),
                       "val_auc_seed_mean": float(np.mean(seed_auc)) if seed_auc else np.nan}
                for s, m in slices.items():
                    r = compare(sc[ch], sc["both"], cut[ch], cut["both"], y, m, res)
                    row.update({f"{s}_bal": r["a_bal"], f"{s}_auc": r["a_auc"], **{f"{s}_{k}": v for k, v in r.items() if k.startswith("d_")}})
                rows.append(row)
            print(f"{fam}{sfx}: " + ", ".join(f"{r['channels']} val {r['val_auc_ensemble']:.4f}" for r in rows[-3:]))
    tab = pd.DataFrame(rows)
    tab.to_csv(a.out.with_suffix(".csv"), index=False, float_format="%.4f")

    show = pd.DataFrame({"val AUC (ensemble)": tab.val_auc_ensemble.map("{:.4f}".format).to_numpy(),
                         "val AUC (seed mean)": tab.val_auc_seed_mean.map("{:.4f}".format).to_numpy(),
                         "test bal": tab.all_bal.map("{:.3f}".format).to_numpy(), "test AUC": tab.all_auc.map("{:.3f}".format).to_numpy()},
                        index=[f"{m}, {c}" for m, c in zip(tab.model, tab.channels)])
    for s in slices:
        show[f"minus both, bal, {s}"] = ["" if c == "both" else fmt(x, lo, hi, True)
                                         for c, x, lo, hi in zip(tab.channels, tab[f"{s}_d_bal"], tab[f"{s}_d_bal_lo"], tab[f"{s}_d_bal_hi"])]
    show["minus both, AUC, all"] = ["" if c == "both" else fmt(x, lo, hi, True)
                                    for c, x, lo, hi in zip(tab.channels, tab.all_d_auc, tab.all_d_auc_lo, tab.all_d_auc_hi)]
    show.index.name = "model, channels"
    lines = ["# A2: which pair-feature channel does the MLP use? (val first, then test main pairs)", "",
             "Planned in advance (tasks.md 13 A2). `product` = the MLP sees only f(a)*f(b), `diff` = only |f(a)-f(b)|, `both` = the standard model "
             "(both halves). Same frozen hyperparameters, standardization and 5 seeds; `_fb` = fresh pairs + noise 0.5, 100 epochs. Val AUC is "
             "what a choice would rest on; test columns are descriptive, differences on identical test pairs with 95% CIs from 1,000 movie "
             "resamples. For unit vectors the two halves carry related information (|a-b|^2 summed = 2 - 2 * sum of a*b), so a tie is possible "
             "by construction.", ""]
    lines += readings(a.readings)
    lines += ["## Channels against both halves", "", md(show), ""]
    a.out.write_text("\n".join(lines))
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
