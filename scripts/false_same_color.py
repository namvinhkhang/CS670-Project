#!/usr/bin/env python3
"""Is the model's false-same error a color lure? Color histogram similarity of the model's errors against its correct calls (test, main pairs).

Usage:
  /home/jerry/miniconda3/envs/movienet/bin/python -I scripts/false_same_color.py --pairs data/pairs.csv --hist data/pair_hist.csv \
      --models "qwen_fb=results/preds_qwen_fb_?.csv" "vlm=results/preds_base_vlm.csv" ... --recheck-dir results/error_analysis/recheck --readings results/false_same_color_readings.md \
      --out results/false_same_color.md

Each model is name=glob (several seed files are averaged as one logit, as in evaluate.py). The VLM and place models cover fewer pairs
(VLM: all test pairs, 4,000 val pairs; place: 98 movies), so each model is scored on the test pairs it has; the histogram cutoff uses all val pairs.

Model cutoff and histogram cutoff are both the max balanced accuracy on VAL main pairs (same rule as evaluate.py), applied to test.
Per tier, false same (negative called same) against true negative, and missed same (positive called different) against true positive:
median histogram similarity, the AUC of histogram similarity for telling the two groups apart (0.5 = no color difference), movie bootstrap CI,
and how often the histogram baseline itself, at its own val cutoff, calls the pair the way the model did.
Caveat: the model score and color similarity are correlated (Spearman is reported), so errors having higher color similarity is expected even for a
model that uses place. The informative cells are the share of errors the color baseline gets right and the rater split of the sampled errors.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr
from sklearn.metrics import roc_curve

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate import load_model  # noqa: E402  (python -I drops the script dir from sys.path)

BOOT, SEED = 1000, 0


def val_cutoff(score: np.ndarray, label: np.ndarray) -> float:
    """Cutoff with the highest balanced accuracy (max TPR - FPR) on the given pairs."""
    fpr, tpr, thr = roc_curve(label, score)
    return float(thr[np.argmax(tpr - fpr)])


def auc(pos: np.ndarray, neg: np.ndarray) -> float:
    """P(pos value > neg value), ties half: Mann-Whitney AUC."""
    r = rankdata(np.concatenate([pos, neg]))
    return float((r[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def boot_auc(h: np.ndarray, grp: np.ndarray, movie: np.ndarray, rng: np.random.Generator) -> tuple[float, float, float]:
    """AUC of h for grp==1 against grp==0, with a 95% CI from resampling whole movies."""
    est = auc(h[grp == 1], h[grp == 0])
    by = {m: np.flatnonzero(movie == m) for m in np.unique(movie)}
    keys = list(by)
    vals = []
    for _ in range(BOOT):
        idx = np.concatenate([by[k] for k in rng.choice(keys, len(keys))])
        g = grp[idx]
        if g.min() == g.max():
            continue
        vals.append(auc(h[idx][g == 1], h[idx][g == 0]))
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return est, float(lo), float(hi)


def md(df: pd.DataFrame) -> str:
    head = "| " + " | ".join([df.index.name or ""] + [str(c) for c in df.columns]) + " |"
    rows = ["| " + " | ".join([str(i)] + [str(v) for v in r]) + " |" for i, r in zip(df.index, df.to_numpy())]
    return "\n".join([head, "|" + "---|" * (df.shape[1] + 1)] + rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--hist", required=True)
    ap.add_argument("--models", required=True, nargs="+", help="name=glob, one per model")
    ap.add_argument("--recheck-dir", default=None, type=Path)
    ap.add_argument("--out", required=True)
    ap.add_argument("--readings", default=None, help="markdown file with readings, inserted after the intro")
    a = ap.parse_args()

    d = pd.read_csv(a.pairs)
    h = pd.read_csv(a.hist)
    assert (h.pair_id.to_numpy() == np.arange(len(d))).all(), "pair_hist.csv must follow pairs.csv row order"
    d["hsim"] = h.hist_sim.to_numpy()
    val_all = ((d.split == "val") & (d.main == 1)).to_numpy()
    h_cut = val_cutoff(d.hsim[val_all].to_numpy(), d.label[val_all].to_numpy())
    d["hist_same"] = d.hsim >= h_cut
    groups = [("false same, neighbor", 0, "neighbor", True), ("false same, far", 0, "far", True), ("missed same, same_scene", 1, "same_scene", False)]

    rows = []
    for spec in a.models:
        name, sc = load_model(spec, len(d))
        val = val_all & ~np.isnan(sc)
        m_cut = val_cutoff(sc[val], d.label.to_numpy()[val])
        t = d[(d.split == "test").to_numpy() & (d.main == 1).to_numpy() & ~np.isnan(sc)].assign(score=lambda x: sc[x.index])
        t["model_same"] = t.score >= m_cut
        rho = spearmanr(t.score[t.label == 0], t.hsim[t.label == 0])[0]
        rng = np.random.default_rng(SEED)  # same resamples for every model
        for gname, label, tier, wrong_means_same in groups:
            g = t[(t.label == label) & (t.tier == tier)]
            err = (g.model_same == wrong_means_same).astype(int).to_numpy()
            est, lo, hi = boot_auc(g.hsim.to_numpy(), err, g.movie.to_numpy(), rng)
            e = g[err == 1]
            # the histogram baseline is right on an error exactly when it makes the opposite call to the model
            rows.append({"model": name, "group": gname, "movies": g.movie.nunique(), "n_pairs": len(g), "n_errors": len(e),
                         "med_err": e.hsim.median(), "med_correct": g.hsim[err == 0].median(), "auc": est, "lo": lo, "hi": hi,
                         "hist_right": float((e.hist_same != e.model_same).mean()), "spearman_neg": rho, "cutoff": m_cut})
        print(f"{name}: cutoff {m_cut:.3f}, {len(t)} test pairs")
    res = pd.DataFrame(rows)
    res.to_csv(Path(a.out).with_suffix(".csv"), index=False, float_format="%.4f")

    out = ["# Color lure of the errors, all models (test, main pairs)", "",
           f"Histogram similarity cutoff {h_cut:.3f} (max balanced accuracy on all val main pairs). Each model: 5-seed mean logit where it has seeds, cutoff = max "
           "balanced accuracy on its val pairs. AUC = chance that an error has higher color similarity than a correct call of the same label and tier "
           "(0.5 = no color difference; below 0.5 = errors have LOWER color similarity), 95% CI from 1,000 movie resamples (same resamples for every model). "
           "`hist right` = share of the model's errors the histogram baseline calls correctly. `rho` = Spearman of model score with color similarity on test negatives. "
           "Place covers 18 test movies, so compare it only with itself. Full numbers: `false_same_color.csv`.", ""]
    if a.readings and Path(a.readings).exists():
        out += ["## Readings", "", Path(a.readings).read_text().strip(), ""]
    for gname, *_ in groups:
        g = res[res.group == gname].set_index("model")
        tab = pd.DataFrame({"movies": g.movies, "pairs": g.n_pairs, "errors": g.n_errors,
                            "median sim, errors": g.med_err.map("{:.3f}".format), "median sim, correct": g.med_correct.map("{:.3f}".format),
                            "AUC color, errors vs correct": [f"{x:.3f} [{l:.3f}, {u:.3f}]" for x, l, u in zip(g.auc, g.lo, g.hi)],
                            "hist right": g.hist_right.map("{:.3f}".format), "rho": g.spearman_neg.map("{:.3f}".format)})
        tab.index.name = "model"
        out += [f"## {gname}", "", md(tab), ""]

    if a.recheck_dir is not None:
        key = pd.read_csv(a.recheck_dir / "key_recheck.csv").merge(pd.read_csv(a.recheck_dir / "labels_recheck.csv"), on="item")
        k = key[(key.kind == "error") & (key.label == 0)].assign(hsim=lambda x: d.hsim[x.pair_id].to_numpy())
        k["hist_same"] = k.hsim >= h_cut
        r = k.groupby("place").agg(n=("item", "size"), median_color_sim=("hsim", lambda x: f"{x.median():.3f}"),
                                   histogram_also_says_same=("hist_same", "sum"))
        out += ["## Sampled false-same errors of `qwen_fb` in the blind recheck, by the rater's place answer", "",
                "Descriptive, tiny cells.", "", md(r), ""]

    Path(a.out).write_text("\n".join(out))
    print("\n".join(out))


if __name__ == "__main__":
    main()
