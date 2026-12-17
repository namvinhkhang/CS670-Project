#!/usr/bin/env python3
"""Task 13 C1: do the zero-shot VLM and the learned MLPs fail on the same pairs, and does a combination help?

Usage:
  /home/jerry/miniconda3/envs/movienet/bin/python -I scripts/analysis/further_c1.py --root . --out results/further_c1.md \
      [--readings results/further_c1_readings.md] [--preds-dir results]

Test main pairs (the VLM scored all 33,268). Each model is right or wrong at its own val cutoff. Per MLP against the VLM: the 2x2 table,
McNemar's exact test on the discordant pairs, error overlap (both wrong / either wrong), P(VLM wrong | MLP wrong) against P(VLM wrong),
the phi correlation of the two error indicators, per tier as well; 95% CIs from 1,000 movie resamples.
Combiner: logistic regression on the standardized scores, fitted on the val pairs the VLM scored (4,443), cutoff = max balanced accuracy on
those same val pairs, applied to test. Paired difference against the single model with the higher val AUC (chosen on val), and against the other.
--preds-dir: also write the reported combiners as `preds_ens_<name>.csv` (pair_id,score; the pairs the VLM scored, so the val pairs
evaluate.py fits the cutoff on are the 4,443 the regression was fitted on) for the standard evaluate.py breakdown (results/ensemble.md).
Reading: different errors mean an ensemble helps; overlapping errors point to pairs that are ambiguous for every scorer (label noise or hard cases).
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path[:0] = [str(d) for d in Path(__file__).resolve().parents[1].iterdir() if d.is_dir()]  # python -I drops the script dir from sys.path
from evaluate import auc, md, val_cutoff  # noqa: E402
from further_common import ci, compare, cutoffs, fmt, load_models, load_pairs, movie_resamples, readings  # noqa: E402

MLPS = ["qwen_fb", "dino_clip_fb", "dino_fb"]
REPORTED = {"vlm+qwen_fb+dino_clip_fb": "ens3", "qwen_fb+dino_clip_fb": "ens2"}  # combiner -> preds file tag
COMBOS = {"vlm+qwen_fb": ["vlm", "qwen_fb"], "vlm+dino_clip_fb": ["vlm", "dino_clip_fb"], "vlm+qwen_fb+dino_clip_fb": ["vlm", "qwen_fb", "dino_clip_fb"],
          "qwen_fb+dino_clip_fb": ["qwen_fb", "dino_clip_fb"]}


def overlap_stats(wv: np.ndarray, wm: np.ndarray) -> dict[str, float]:
    """Error overlap of two boolean 'wrong' vectors."""
    both, either = (wv & wm).sum(), (wv | wm).sum()
    return {"jaccard": both / either, "p_v_wrong_given_m_wrong": wv[wm].mean(), "p_v_wrong": wv.mean(),
            "phi": float(np.corrcoef(wv, wm)[0, 1])}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--readings", type=Path, default=None)
    ap.add_argument("--preds-dir", type=Path, default=None)
    ap.add_argument("--vlm", default="vlm", help="VLM score set (vlm = Qwen3-VL-2B, vlm4b = 4B); a non-default VLM is also compared with the 2B")
    ap.add_argument("--suffix", default="", help="task 14: load every model as <name><suffix> (e.g. _kf3, three keyframes); tags get it too")
    a = ap.parse_args()
    V = a.vlm
    combos = {k.replace("vlm", V): [V if i == "vlm" else i for i in v] for k, v in COMBOS.items()}
    reported = {k.replace("vlm", V): t + ("" if V == "vlm" else f"_{V}") + a.suffix for k, t in REPORTED.items()}
    mlps = MLPS + (["vlm"] if V != "vlm" and not a.suffix else [])  # the 4B run also measures its error overlap with the 2B (one keyframe only)

    d = load_pairs(a.root)
    names = [V] + mlps
    models = dict(zip(names, load_models(a.root, [n + a.suffix for n in names], len(d)).values()))
    y = d.label.to_numpy()
    main_ = (d.main == 1).to_numpy()
    val = main_ & (d.split == "val").to_numpy() & ~np.isnan(models[V])
    test = main_ & (d.split == "test").to_numpy()
    assert not np.isnan(models[V][test]).any(), "VLM must cover every test main pair"
    cuts = cutoffs(models, d)
    res = movie_resamples(np.flatnonzero(test), d.movie.to_numpy())
    tier = d.tier.to_numpy()

    # 1. agreement tables
    agree, ov_rows = [], []
    wrong = {nm: (models[nm] >= cuts[nm]) != (y == 1) for nm in models}
    for nm in mlps:
        for tname, tmask in (("all", test), ("same_scene", test & (tier == "same_scene")), ("neighbor", test & (tier == "neighbor")),
                             ("far", test & (tier == "far"))):
            wv, wm = wrong[V][tmask], wrong[nm][tmask]
            st = overlap_stats(wv, wm)
            boot = [overlap_stats(wrong[V][r[tmask[r]]], wrong[nm][r[tmask[r]]]) for r in res]
            row = {"mlp": nm, "tier": tname, "pairs": int(tmask.sum()), "both_right": int((~wv & ~wm).sum()), "vlm_only_right": int((~wv & wm).sum()),
                   "mlp_only_right": int((wv & ~wm).sum()), "both_wrong": int((wv & wm).sum()),
                   "mcnemar_p": binomtest(int((wv & ~wm).sum()), int((wv ^ wm).sum())).pvalue, **st}
            for k in ("jaccard", "phi"):
                row[f"{k}_lo"], row[f"{k}_hi"] = ci([b[k] for b in boot])
            ov_rows.append(row)
        print(f"{nm}: overlap {ov_rows[-4]['jaccard']:.3f}, phi {ov_rows[-4]['phi']:.3f}")
    ov = pd.DataFrame(ov_rows)

    # 2. combiners fitted on the VLM's val pairs
    fit_rows = []
    for cname, inputs in combos.items():
        x = np.column_stack([models[i] for i in inputs])
        ok = ~np.isnan(x).any(axis=1)
        m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(x[val], y[val])
        sc = np.full(len(d), np.nan)
        sc[ok] = m.decision_function(x[ok])
        models[cname] = sc
        if a.preds_dir and cname in reported:
            keep = ok & ~np.isnan(models[V])  # same pairs for ens2 and ens3, so they compare on identical pairs
            pd.DataFrame({"pair_id": np.flatnonzero(keep), "score": sc[keep]}).to_csv(
                a.preds_dir / f"preds_ens_{reported[cname]}.csv", index=False, float_format="%.6f")
        cuts[cname] = val_cutoff(sc[val], y[val])
        val_auc = {i: auc(models[i][val], y[val]) for i in inputs}
        best = max(inputs, key=lambda i: val_auc[i])
        for other in inputs:
            for s, smask in (("all", test), ("neighbor", test & np.isin(tier, ["same_scene", "neighbor"])), ("far", test & np.isin(tier, ["same_scene", "far"]))):
                r = compare(sc, models[other], cuts[cname], cuts[other], y, smask, res)
                agree.append({"combiner": cname, "against": other, "against_is_val_best": other == best, "slice": s, **r})
        fit_rows.append({"combiner": cname, "val pairs": int(val.sum()), "val AUC": f"{auc(sc[val], y[val]):.4f}",
                         "val AUC of inputs": ", ".join(f"{i} {v:.4f}" for i, v in val_auc.items()), "val-best input": best,
                         "standardized coef": ", ".join(f"{i} {w:+.2f}" for i, w in zip(inputs, m[-1].coef_.ravel()))})
        print(f"{cname}: val AUC {auc(sc[val], y[val]):.4f}")
    # does the VLM add anything once both MLPs are combined?
    for s, smask in (("all", test), ("neighbor", test & np.isin(tier, ["same_scene", "neighbor"])), ("far", test & np.isin(tier, ["same_scene", "far"]))):
        r = compare(models[f"{V}+qwen_fb+dino_clip_fb"], models["qwen_fb+dino_clip_fb"], cuts[f"{V}+qwen_fb+dino_clip_fb"], cuts["qwen_fb+dino_clip_fb"],
                    y, smask, res)
        agree.append({"combiner": f"{V}+qwen_fb+dino_clip_fb", "against": "qwen_fb+dino_clip_fb", "against_is_val_best": False, "slice": s, **r})
    comb = pd.DataFrame(agree)
    pd.concat([ov.assign(part="overlap"), comb.assign(part="combiner")]).to_csv(a.out.with_suffix(".csv"), index=False, float_format="%.4f")

    show_ov = pd.DataFrame({"pairs": ov.pairs, "both right": ov.both_right, "VLM only right": ov.vlm_only_right, "MLP only right": ov.mlp_only_right,
                            "both wrong": ov.both_wrong, "McNemar p": ov.mcnemar_p.map("{:.2g}".format),
                            "overlap (both / either wrong)": [fmt(x, lo, hi) for x, lo, hi in zip(ov.jaccard, ov.jaccard_lo, ov.jaccard_hi)],
                            "P(VLM wrong given MLP wrong)": ov.p_v_wrong_given_m_wrong.map("{:.3f}".format), "P(VLM wrong)": ov.p_v_wrong.map("{:.3f}".format),
                            "phi of errors": [fmt(x, lo, hi) for x, lo, hi in zip(ov.phi, ov.phi_lo, ov.phi_hi)]})
    show_ov.index = [f"{m}, {t}" for m, t in zip(ov.mlp, ov.tier)]
    show_ov.index.name = "MLP, tier"
    show_c = pd.DataFrame({"pairs": comb.n, "combiner bal": comb.a_bal.map("{:.3f}".format), "single bal": comb.b_bal.map("{:.3f}".format),
                           "diff bal": [fmt(x, lo, hi, True) for x, lo, hi in zip(comb.d_bal, comb.d_bal_lo, comb.d_bal_hi)],
                           "combiner AUC": comb.a_auc.map("{:.3f}".format), "single AUC": comb.b_auc.map("{:.3f}".format),
                           "diff AUC": [fmt(x, lo, hi, True) for x, lo, hi in zip(comb.d_auc, comb.d_auc_lo, comb.d_auc_hi)]})
    show_c.index = [f"{c} vs {o}{' (val best)' if b else ''}, {s}" for c, o, b, s in zip(comb.combiner, comb.against, comb.against_is_val_best, comb.slice)]
    show_c.index.name = "combiner vs single, slice"
    lines = ["# C1: do the VLM and the MLPs fail on the same pairs? (test, main pairs, 64 movies)", "",
             "Planned in advance (tasks.md 13 C1). Right or wrong at each model's val cutoff. McNemar = exact binomial test on the discordant pairs "
             "(pairs are not independent inside a movie, so read p only as a rough guide; the movie-bootstrap CIs are the reliable part). "
             "Overlap = both wrong / at least one wrong. Combiners: logistic regression on standardized scores, fitted and cut on the 4,443 val "
             "pairs the VLM scored, applied to test; `diff` = combiner minus single model on identical pairs, 95% CI from 1,000 movie resamples.", ""]
    if V != "vlm":
        lines += [f"VLM here = `{V}` (Qwen3-VL-4B-Instruct, same prompt and pairs, val = its 4,000 val pairs)"
                  + ("." if a.suffix else "; in the error table the `vlm` row is the 2B VLM compared with it."), ""]
    if a.suffix:
        lines += [f"Every model uses its `{a.suffix}` scores: three keyframes per shot. MLP and cosine features are the mean of the three keyframe "
                  "features (task 11); the VLM score is the mean of its scores on the three same-index keyframe pairs (task 14).", ""]
    lines += readings(a.readings)
    lines += ["## Error agreement", "", md(show_ov), "", "## Combiner fits", "", md(pd.DataFrame(fit_rows).set_index("combiner")), "",
              "## Combiner against single models", "", md(show_c), ""]
    a.out.write_text("\n".join(lines))
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
