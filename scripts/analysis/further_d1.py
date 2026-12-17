#!/usr/bin/env python3
"""Task 13 D1: is the background signal just color? Background against people color, and costume and lighting cues on the errors.

Usage:
  /home/jerry/miniconda3/envs/movienet/bin/python -I scripts/analysis/further_d1.py --root . --stats data/shot_stats --out results/further_d1.md \
      [--readings results/further_d1_readings.md]

Pair cues from further_d1_frames.py (128x72 frames, 8x4x4 HSV bins, detector person boxes with score >= 0.5):
  full       histogram intersection of the whole frames (the color baseline at this resolution)
  bg         intersection of the background histograms (person pixels excluded)
  person     intersection of the person histograms (the costume cue)
  bright     minus |difference of mean V| (lighting: higher = more alike)
  contrast   minus |difference of sd of V|
Part 1, threshold rule: each cue alone, cutoff = max balanced accuracy on val main pairs of the same subset, test balanced accuracy and AUC,
and the paired difference against `full` on identical pairs. `people` subset = both shots have at least 184 person pixels (2% of the frame)
and some background; there `bg` and `person` are defined and differ from `full`.
Part 2, cues on the errors (like false_same_color.py, all 17 models): inside fixed bins of the main histogram similarity (pair_hist.csv,
quintiles of val main pairs, the B3 bins), the chance that an error has a higher cue value than a correct call of the same group and bin
(0.5 = no difference), 95% CI from 1,000 movie resamples. Groups: false same (neighbor, far negatives), missed same (positives).
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

sys.path[:0] = [str(d) for d in Path(__file__).resolve().parents[1].iterdir() if d.is_dir()]  # python -I drops the script dir from sys.path
from evaluate import md, val_cutoff  # noqa: E402
from further_common import MODEL_SPECS, ci, compare, cutoffs, fmt, load_models, load_pairs, movie_resamples, readings  # noqa: E402

CUES = ["full", "bg", "person", "bright", "contrast"]
ERR_CUES = ["bg", "person", "bright", "contrast"]
MODELS = [m for m in MODEL_SPECS if not m.endswith("_cos") or m == "dino_cos"]
MODELS.remove("hist")
GROUPS = [("false same, neighbor", "neighbor"), ("false same, far", "far"), ("missed same", "same_scene")]
MIN_PX, N_BINS = 184, 5


def pair_cues(d: pd.DataFrame, stats_dir: Path) -> pd.DataFrame:
    """Cue values for every val/test main pair (NaN elsewhere)."""
    rows = np.flatnonzero(d.split.isin(["val", "test"]).to_numpy() & (d.main == 1).to_numpy())
    out = pd.DataFrame(np.nan, index=d.index, columns=CUES + ["people"])
    sub = d.iloc[rows]
    for m, g in sub.groupby("movie"):
        z = np.load(stats_dir / f"{m}.npz")
        pos = {int(s): i for i, s in enumerate(z["shots"])}
        ia, ib = g.shot_a.map(pos).to_numpy(), g.shot_b.map(pos).to_numpy()
        for c in ("full", "bg", "person"):
            out.loc[g.index, c] = np.minimum(z[c][ia], z[c][ib]).sum(axis=1)
        out.loc[g.index, "bright"] = -np.abs(z["v_mean"][ia] - z["v_mean"][ib])
        out.loc[g.index, "contrast"] = -np.abs(z["v_sd"][ia] - z["v_sd"][ib])
        px = z["person_px"]
        out.loc[g.index, "people"] = ((px[ia] >= MIN_PX) & (px[ib] >= MIN_PX) & (px[ia] < 128 * 72) & (px[ib] < 128 * 72)).astype(float)
    return out


def strat_auc(cue: np.ndarray, err: np.ndarray, b: np.ndarray) -> float:
    """P(cue of an error > cue of a correct call in the same bin), ties half."""
    u, nn = 0.0, 0.0
    for k in np.unique(b):
        sel = b == k
        e = err[sel]
        n1 = int(e.sum())
        n0 = len(e) - n1
        if n1 == 0 or n0 == 0:
            continue
        u += rankdata(cue[sel])[e == 1].sum() - n1 * (n1 + 1) / 2
        nn += n1 * n0
    return u / nn if nn else float("nan")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, type=Path)
    ap.add_argument("--stats", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--readings", type=Path, default=None)
    ap.add_argument("--models", nargs="+", default=None, help="model names (default: the task 13 list); e.g. vlm4b for a separate run")
    a = ap.parse_args()
    global MODELS
    MODELS = a.models or MODELS

    d = load_pairs(a.root)
    cues = pair_cues(d, a.root / a.stats)
    y, tier, movie = d.label.to_numpy(), d.tier.to_numpy(), d.movie.to_numpy()
    main_ = (d.main == 1).to_numpy()
    val, test = main_ & (d.split == "val").to_numpy(), main_ & (d.split == "test").to_numpy()
    people = cues.people.to_numpy() == 1
    res = movie_resamples(np.flatnonzero(test), movie)
    r_full = spearmanr(cues.full[test], d.hist_sim[test])[0]

    # part 1: each cue as a scorer
    p1 = []
    for subset, smask in (("all", np.ones(len(d), bool)), ("people", people)):
        cut = {c: val_cutoff(cues[c].to_numpy()[val & smask], y[val & smask]) for c in CUES}
        for c in CUES:
            if subset == "all" and c in ("bg", "person"):
                continue
            for s, tmask in (("all", test), ("neighbor", test & np.isin(tier, ["same_scene", "neighbor"])), ("far", test & np.isin(tier, ["same_scene", "far"]))):
                r = compare(cues[c].to_numpy(), cues.full.to_numpy(), cut[c], cut["full"], y, tmask & smask, res)
                p1.append({"subset": subset, "cue": c, "slice": s, **r})
        print(f"part 1 {subset}: done")
    p1 = pd.DataFrame(p1)

    # part 2: cues on the errors, inside color bins
    edges = np.quantile(d.hist_sim[val], np.linspace(0, 1, N_BINS + 1)[1:-1])
    hbin = np.searchsorted(edges, d.hist_sim.to_numpy(), side="right")
    models = load_models(a.root, MODELS, len(d))
    cuts = cutoffs(models, d)
    p2 = []
    for nm in MODELS:
        sc = models[nm]
        for g, tr in GROUPS:
            for c in ERR_CUES:
                m = test & (tier == tr) & ~np.isnan(sc) & ~np.isnan(cues[c].to_numpy())
                if c in ("bg", "person"):
                    m &= people
                idx = np.flatnonzero(m)
                cv = cues[c].to_numpy()
                err = ((sc >= cuts[nm]) != (y == 1)).astype(int)
                est = strat_auc(cv[idx], err[idx], hbin[idx])
                boot = [strat_auc(cv[r[m[r]]], err[r[m[r]]], hbin[r[m[r]]]) for r in res]
                lo, hi = ci(boot)
                neg = m & (y == 0) if tr != "same_scene" else m
                p2.append({"model": nm, "group": g, "cue": c, "pairs": len(idx), "errors": int(err[idx].sum()), "auc": est, "lo": lo, "hi": hi,
                           "rho_score_cue": spearmanr(sc[neg], cv[neg])[0]})
        print(f"part 2 {nm}: done", flush=True)
    p2 = pd.DataFrame(p2)
    pd.concat([p1.assign(part="cue_scorer"), p2.assign(part="error_cues")]).to_csv(a.out.with_suffix(".csv"), index=False, float_format="%.4f")

    lines = ["# D1: background against people color, costume and lighting (test, main pairs)", "",
             "Planned in advance (tasks.md 13 D1). Frames at 128x72, 8x4x4 HSV bins, detector person boxes (score >= 0.5). `people` subset: both "
             f"shots have at least {MIN_PX} person pixels (2% of the frame) and some background ({int(people[test].sum())} of {int(test.sum())} "
             f"test pairs). Spearman of `full` with the 64x36 `pair_hist.csv` similarity on test pairs {r_full:.3f}. Cutoffs on val pairs of the "
             "same subset; differences are cue minus `full` on identical pairs; part 2 AUC = P(cue of an error > cue of a correct call in the same "
             f"color bin), bins = quintiles of val main `hist_sim` (edges {', '.join(f'{e:.3f}' for e in edges)}). 95% CIs from 1,000 movie "
             "resamples. `rho` = Spearman of the model score with the cue on that group's pairs (negatives for false same): a cue correlated "
             "with the score differs between errors and correct calls even if the model does not use it, so read AUCs with rho. 17 models x 4 cues x "
             "3 groups are read without correction.", ""]
    lines += readings(a.readings)
    show = pd.DataFrame({"pairs": p1.n, "cue bal": p1.a_bal.map("{:.3f}".format), "full bal": p1.b_bal.map("{:.3f}".format),
                         "cue minus full, bal": [fmt(x, lo, hi, True) for x, lo, hi in zip(p1.d_bal, p1.d_bal_lo, p1.d_bal_hi)],
                         "cue AUC": p1.a_auc.map("{:.3f}".format), "full AUC": p1.b_auc.map("{:.3f}".format),
                         "cue minus full, AUC": [fmt(x, lo, hi, True) for x, lo, hi in zip(p1.d_auc, p1.d_auc_lo, p1.d_auc_hi)]})
    show.index = [f"{s}, {c}, {sl}" for s, c, sl in zip(p1.subset, p1.cue, p1.slice)]
    show.index.name = "subset, cue, slice"
    lines += ["## Part 1: each cue alone as a scorer", "", md(show), ""]
    for g, _ in GROUPS:
        t = p2[p2.group == g]
        piv = t.assign(cell=[f"{x:.3f} [{lo:.3f}, {hi:.3f}] (rho {r:+.2f})" for x, lo, hi, r in zip(t.auc, t.lo, t.hi, t.rho_score_cue)]) \
            .pivot(index="model", columns="cue", values="cell").reindex(index=MODELS, columns=ERR_CUES)
        cnt = t.pivot(index="model", columns="cue", values="errors").reindex(index=MODELS)
        piv.insert(0, "errors (all / people)", [f"{int(cnt.loc[mm, 'bright'])} / {int(cnt.loc[mm, 'bg'])}" for mm in MODELS])
        lines += [f"## Part 2: {g}, cue AUC errors against correct calls inside color bins", "", md(piv), ""]
    a.out.write_text("\n".join(lines))
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
