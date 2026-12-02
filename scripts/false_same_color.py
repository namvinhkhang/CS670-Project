#!/usr/bin/env python3
"""Is the model's false-same error a color lure? Color histogram similarity of the model's errors against its correct calls (test, main pairs).

Usage:
  /home/jerry/miniconda3/envs/movienet/bin/python -I scripts/false_same_color.py --pairs data/pairs.csv --hist data/pair_hist.csv \
      --model "results/preds_qwen_fb_?.csv" --recheck-dir results/error_analysis/recheck --out results/false_same_color.md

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
    ap.add_argument("--model", required=True)
    ap.add_argument("--recheck-dir", default=None, type=Path)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    d = pd.read_csv(a.pairs)
    h = pd.read_csv(a.hist)
    assert (h.pair_id.to_numpy() == np.arange(len(d))).all(), "pair_hist.csv must follow pairs.csv row order"
    d["hsim"] = h.hist_sim.to_numpy()
    _, d["score"] = load_model(f"m={a.model}", len(d))
    val = ((d.split == "val") & (d.main == 1) & d.score.notna()).to_numpy()
    m_cut = val_cutoff(d.score[val].to_numpy(), d.label[val].to_numpy())
    h_cut = val_cutoff(d.hsim[val].to_numpy(), d.label[val].to_numpy())
    t = d[(d.split == "test") & (d.main == 1) & d.score.notna()].copy()
    t["model_same"] = t.score >= m_cut
    t["hist_same"] = t.hsim >= h_cut
    rng = np.random.default_rng(SEED)

    out = ["# False same as a color lure (test, main pairs)", "",
           f"Model `{a.model}` (5-seed mean logit), cutoff {m_cut:.3f}; histogram similarity cutoff {h_cut:.3f}; both max balanced accuracy on val. "
           f"Spearman of model score with histogram similarity on test negatives: {spearmanr(t.score[t.label == 0], t.hsim[t.label == 0])[0]:.3f}. "
           "AUC = chance that an error has higher color similarity than a correct call of the same label and tier (0.5 = no difference).", ""]
    rows = {}
    for kind, label, wrong_means_same in [("false same", 0, True), ("missed same", 1, False)]:
        for tier in (["neighbor", "far"] if label == 0 else ["same_scene"]):
            g = t[(t.label == label) & (t.tier == tier)]
            err = (g.model_same == wrong_means_same).astype(int).to_numpy()
            est, lo, hi = boot_auc(g.hsim.to_numpy(), err, g.movie.to_numpy(), rng)
            e = g[err == 1]
            # does the histogram baseline make the same call as the model on the errors?
            same_call = float((e.hist_same == e.model_same).mean())
            rows[f"{kind}, {tier}"] = [len(g), len(e), f"{e.hsim.median():.3f}", f"{g.hsim[err == 0].median():.3f}",
                                       f"{est:.3f} [{lo:.3f}, {hi:.3f}]", f"{1 - same_call:.3f}"]
    tab = pd.DataFrame(rows, index=["n pairs", "n errors", "median color sim, errors", "median color sim, correct", "AUC color sim, errors vs correct",
                                    "share of errors the histogram baseline gets right"]).T
    tab.index.name = "group"
    out += [md(tab), ""]

    if a.recheck_dir is not None:
        key = pd.read_csv(a.recheck_dir / "key_recheck.csv").merge(pd.read_csv(a.recheck_dir / "labels_recheck.csv"), on="item")
        k = key[(key.kind == "error") & (key.label == 0)].assign(hsim=lambda x: d.hsim[x.pair_id].to_numpy())
        k["hist_same"] = k.hsim >= h_cut
        r = k.groupby("place").agg(n=("item", "size"), median_color_sim=("hsim", lambda x: f"{x.median():.3f}"),
                                   histogram_also_says_same=("hist_same", "sum"))
        out += ["The 27 sampled false-same errors of the blind recheck, by the rater's place answer (descriptive, tiny cells):", "", md(r), ""]

    Path(a.out).write_text("\n".join(out))
    print("\n".join(out))


if __name__ == "__main__":
    main()
