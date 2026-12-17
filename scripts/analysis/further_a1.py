#!/usr/bin/env python3
"""Task 13 A1: does the MLP add anything beyond cosine similarity and color?

Usage:
  /home/jerry/miniconda3/envs/movienet/bin/python -I scripts/analysis/further_a1.py --root . --out results/further_a1.md \
      [--readings results/further_a1_readings.md]

Per pair the inputs are cosine similarities of frozen features (DINO, CLIP, Qwen embedding) and the HSV histogram similarity
(`pair_hist.csv`). A logistic regression on standardized inputs is fitted on TRAIN main pairs, C is chosen by val AUC from a fixed
grid, and test is scored with the project rule (cutoff = max balanced accuracy on val main pairs). Then MLP minus LR on identical
test pairs, balanced accuracy and AUC, 95% CI from 1,000 movie resamples. Writes the LR scores to results/task13/preds_a1_<lr>.csv
(evaluate.py format), the comparison table to <out>.csv and the markdown to <out>.
Reading: MLP clearly higher means it uses more than similarity and color; a tie means the learned gain over cosine is a reweighting.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path[:0] = [str(d) for d in Path(__file__).resolve().parents[1].iterdir() if d.is_dir()]  # python -I drops the script dir from sys.path
from evaluate import auc, md  # noqa: E402
from further_common import compare, cutoffs, fmt, load_models, load_pairs, movie_resamples, readings  # noqa: E402

LR_INPUTS = {"lr_dino": ["dino_cos", "hist"], "lr_clip": ["clip_cos", "hist"], "lr_qwen": ["qwen_cos", "hist"],
             "lr_dino_clip": ["dino_cos", "clip_cos", "hist"], "lr_all": ["dino_cos", "clip_cos", "qwen_cos", "hist"]}
# (learned MLP, LR it is compared with): each MLP against the LR on the cosine of its own family plus color
COMPARE = [("dino_fb", "lr_dino"), ("dino", "lr_dino"), ("clip_fb", "lr_clip"), ("clip", "lr_clip"), ("qwen_fb", "lr_qwen"), ("qwen", "lr_qwen"),
           ("dino_clip_fb", "lr_dino_clip"), ("dino_clip", "lr_dino_clip"), ("qwen_fb", "lr_all"), ("dino_clip_fb", "lr_all"),
           ("lr_dino", "dino_cos"), ("lr_all", "lr_dino")]
CS = 10.0 ** np.arange(-3, 4)
SLICES = ("all", "neighbor", "far")


def fit_lr(x: np.ndarray, y: np.ndarray, train: np.ndarray, val: np.ndarray) -> tuple[np.ndarray, float, dict[float, float], np.ndarray]:
    """LR scores for every row with C picked by val AUC; also the val AUC per C and the standardized coefficients."""
    val_auc, fits = {}, {}
    for c in CS:
        m = make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=1000)).fit(x[train], y[train])
        val_auc[c] = auc(m.decision_function(x[val]), y[val])
        fits[c] = m
    best = max(CS, key=lambda c: val_auc[c])
    return fits[best].decision_function(x), best, val_auc, fits[best][-1].coef_.ravel()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--readings", type=Path, default=None)
    a = ap.parse_args()

    d = load_pairs(a.root)
    y = d.label.to_numpy()
    main_ = (d.main == 1).to_numpy()
    train, val, test = (main_ & (d.split == s).to_numpy() for s in ("train", "val", "test"))
    base = {"hist", "dino_cos", "clip_cos", "qwen_cos"}
    mlps = sorted({m for m, _ in COMPARE if not m.startswith("lr_")})
    models = load_models(a.root, sorted(base) + mlps, len(d))

    fit_rows = []
    out_dir = a.root / "results/task13"
    for name, inputs in LR_INPUTS.items():
        x = np.column_stack([models[i] for i in inputs])
        assert not np.isnan(x[train | val | test]).any(), f"{name}: missing inputs on main pairs"
        sc, c, val_auc, coef = fit_lr(x, y, train, val)
        models[name] = sc
        pd.DataFrame({"pair_id": np.arange(len(d)), "score": sc}).to_csv(out_dir / f"preds_{name}.csv", index=False, float_format="%.5f")
        fit_rows.append({"LR": name, "inputs": " + ".join(inputs), "C": f"{c:g}", "val AUC": f"{val_auc[c]:.4f}",
                         "val AUC range over C": f"{min(val_auc.values()):.4f} to {max(val_auc.values()):.4f}",
                         "standardized coef": ", ".join(f"{i} {w:+.2f}" for i, w in zip(inputs, coef))})
        print(f"{name}: C {c:g}, val AUC {val_auc[c]:.4f}")

    cuts = cutoffs(models, d)
    res = movie_resamples(np.flatnonzero(test), d.movie.to_numpy())
    tier = d.tier.to_numpy()
    masks = {"all": test, "neighbor": test & np.isin(tier, ["same_scene", "neighbor"]), "far": test & np.isin(tier, ["same_scene", "far"])}
    rows = []
    for m_name, l_name in COMPARE:
        for s in SLICES:
            r = compare(models[m_name], models[l_name], cuts[m_name], cuts[l_name], y, masks[s], res)
            rows.append({"model": m_name, "against": l_name, "slice": s, **r})
        print(f"{m_name} minus {l_name}: all bal {rows[-3]['d_bal']:+.4f} [{rows[-3]['d_bal_lo']:+.4f}, {rows[-3]['d_bal_hi']:+.4f}]")
    tab = pd.DataFrame(rows)
    tab.to_csv(a.out.with_suffix(".csv"), index=False, float_format="%.4f")

    lines = ["# A1: does the MLP add anything beyond cosine and color? (test, main pairs)", "",
             "Planned in advance (tasks.md 13 A1). LR = logistic regression on standardized pair inputs (cosine of frozen features, HSV histogram "
             "similarity), fitted on train main pairs, C by val AUC. Every model: cutoff = max balanced accuracy on val main pairs. Differences are "
             "`model minus against` on identical test pairs (64 movies), 95% CI from 1,000 movie resamples. Slices: all, neighbor (positives "
             "against neighbor negatives), far. Twelve comparisons on three slices are read without multiple-comparison correction.", ""]
    lines += readings(a.readings)
    lines += ["## LR fits", "", md(pd.DataFrame(fit_rows).set_index("LR")), ""]
    for s in SLICES:
        t = tab[tab.slice == s]
        show = pd.DataFrame({"pairs": t.n.to_numpy(), "model bal": t.a_bal.map("{:.3f}".format).to_numpy(),
                             "against bal": t.b_bal.map("{:.3f}".format).to_numpy(),
                             "diff bal": [fmt(x, lo, hi, True) for x, lo, hi in zip(t.d_bal, t.d_bal_lo, t.d_bal_hi)],
                             "model AUC": t.a_auc.map("{:.3f}".format).to_numpy(), "against AUC": t.b_auc.map("{:.3f}".format).to_numpy(),
                             "diff AUC": [fmt(x, lo, hi, True) for x, lo, hi in zip(t.d_auc, t.d_auc_lo, t.d_auc_hi)]},
                            index=[f"{m} vs {l}" for m, l in zip(t.model, t.against)])
        show.index.name = "model vs against"
        lines += [f"## Slice {s}", "", md(show), ""]
    a.out.write_text("\n".join(lines))
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
