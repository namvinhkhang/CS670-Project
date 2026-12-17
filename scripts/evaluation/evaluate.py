#!/usr/bin/env python3
"""Evaluate score files on one split (test for the report, val for diagnostics): overall, tiers, task 7 slices, bootstrap CIs
by movie, paired differences, and the near-identical sweep.

Usage:
  python3 -I scripts/evaluation/evaluate.py --pairs data/pairs.csv --hist data/pair_hist.csv --slices data/pair_slices.csv \
      --models "dino=results/preds_dino_?.csv" clip=results/preds_clip_0.csv results/preds_base_vlm.csv \
      --out results/eval_test.csv [--split test --boot 1000 --seed 0 --ref dino]

--models: `name=file1,file2,...` (globs allowed) or a bare file. Several files are averaged (mean logit, a seed ensemble); a
bare file is named by its stem. A file has `pair_id,score` (higher = same scene, NaN/missing = not scored).
Rule: predict "same scene" when score >= cutoff, the cutoff maximizes balanced accuracy on VAL main-set pairs (also when
--split val, then it is a diagnostic fit on the evaluated pairs and says so in the output name). Nothing is picked on test.

Slices (all on main pairs of the split unless noted):
  two-sided, reported as balanced accuracy and ROC-AUC: all, neighbor, far (all positives against that tier's negatives),
    other_movie (reference, main=0), ni_<cutoff> (minus the near-identical different-scene pairs, every cutoff of the sweep),
    boxes_both (both shots have img_1 person boxes), scale_<a>+<b> (shot scale of the two shots, from the largest person box
    share of the frame cut at terciles of the TRAIN shots as they occur in train main pairs, so an anchor shot counts
    twice: wide, medium, close), people_<a>+<b> (people count 1, 2, 3+);
  positive-only, reported as recall (share of same-scene pairs called same): gap_* (shots between the two frames inside the
    scene), len_* (shots in the scene), sim_* (HSV histogram similarity of the pair).
95% CIs: resample the split's MOVIES with replacement (--boot times, all models and slices on the same resamples, --boot 0 = no
CIs). Paired differences `diff_<model>_minus_<ref>` on slices all, neighbor, far (every slice with --diff-all, recall for the
positive-only ones), using only pairs both models scored.
"""
import argparse
import glob
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_curve

DIFF_SLICES = ("all", "neighbor", "far")


def auc(score: np.ndarray, y: np.ndarray) -> float:
    """ROC-AUC by ranks (ties averaged); NaN if one class is missing."""
    n1 = int(y.sum())
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    return float((rankdata(score)[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def val_cutoff(score: np.ndarray, label: np.ndarray) -> float:
    """The project's one cutoff rule: max balanced accuracy (max TPR - FPR) on the given pairs, predict same when score >= it.
    Callers pass VAL main pairs only, so nothing is picked on test."""
    fpr, tpr, thr = roc_curve(label, score)
    return float(thr[np.argmax(tpr - fpr)])


def md(df: pd.DataFrame) -> str:
    """Markdown table from a frame (the env has no tabulate)."""
    head = "| " + " | ".join([df.index.name or ""] + [str(c) for c in df.columns]) + " |"
    rows = ["| " + " | ".join([str(i)] + [str(v) for v in r]) + " |" for i, r in zip(df.index, df.to_numpy())]
    return "\n".join([head, "|" + "---|" * (df.shape[1] + 1)] + rows)


def bal_acc(score: np.ndarray, y: np.ndarray, cut: float) -> float:
    pred = score >= cut
    if y.sum() in (0, len(y)):
        return float("nan")
    return float((pred[y == 1].mean() + (~pred[y == 0]).mean()) / 2)


def recall(score: np.ndarray, y: np.ndarray, cut: float) -> float:
    return float((score >= cut).mean()) if len(score) else float("nan")


def load_model(spec: str, n: int) -> tuple[str, np.ndarray]:
    """Scores laid out by pairs.csv row; several files are averaged and must cover the same pairs."""
    name, paths = spec.split("=", 1) if "=" in spec else (Path(spec).stem, spec)
    files = sorted(f for p in paths.split(",") for f in glob.glob(p))
    assert files, f"{spec}: no files"
    mats = []
    for f in files:
        s = np.full(n, np.nan)
        df = pd.read_csv(f)
        s[df.pair_id.to_numpy()] = df.score.to_numpy()
        mats.append(s)
    assert all((np.isnan(m) == np.isnan(mats[0])).all() for m in mats), f"{spec}: files cover different pairs"
    return name, np.mean(mats, axis=0)


def tercile_class(share: pd.Series, cuts: tuple[float, float]) -> pd.Series:
    out = pd.Series(np.where(share < cuts[0], "wide", np.where(share < cuts[1], "medium", "close")), index=share.index)
    return out.where(share.notna())


def pair_cells(a: pd.Series, b: pd.Series, order: list[str]) -> pd.Series:
    """Unordered pair label like `wide+close` (in the order given); NaN unless both shots have a class."""
    ok = a.notna() & b.notna()
    rank = {o: i for i, o in enumerate(order)}
    swap = a[ok].map(rank) > b[ok].map(rank)
    out = pd.Series(np.nan, index=a.index, dtype=object)
    out[ok] = a[ok].where(~swap, b[ok]) + "+" + b[ok].where(~swap, a[ok])
    return out


def people_class(n: pd.Series) -> pd.Series:
    return n.clip(upper=3).map(lambda v: np.nan if pd.isna(v) else str(int(v)))


def build_slices(d: pd.DataFrame, split: str) -> dict[str, tuple[np.ndarray, str]]:
    """name -> (mask over all pairs, kind) with kind `two` (balanced accuracy, AUC) or `pos` (recall)."""
    in_split = (d.split == split).to_numpy()
    main = (d.main == 1).to_numpy()
    lab = d.label.to_numpy()
    tier = d.tier.to_numpy()
    base = in_split & main
    sl: dict[str, tuple[np.ndarray, str]] = {
        "all": (base, "two"),
        "neighbor": (base & ((lab == 1) | (tier == "neighbor")), "two"),
        "far": (base & ((lab == 1) | (tier == "far")), "two"),
        "other_movie": (in_split & ((main & (lab == 1)) | ~main), "two")}
    for c in [c for c in d.columns if c.startswith("ni_")]:
        sl[c] = (base & ~d[c].astype(bool).to_numpy(), "two")
    pos = base & (lab == 1)
    for name, col, edges, labels in (
            ("gap", "gap_shots", [0, 2, 7, 20, np.inf], ["1-2", "3-7", "8-20", "21+"]),
            ("len", "scene_len_a", [1, 3, 9, 29, np.inf], ["2-3", "4-9", "10-29", "30+"]),
            ("sim", "hist_sim", [-np.inf, 0.3, 0.5, 0.7, np.inf], ["lt0.3", "0.3-0.5", "0.5-0.7", "ge0.7"])):
        bins = pd.cut(d[col], edges, right=(name != "sim"), labels=labels)  # gap/len are integers: (a, b]; sim: [a, b)
        for lb in labels:
            sl[f"{name}_{lb}"] = (pos & (bins == lb).to_numpy(), "pos")
    # shot scale and people count: boxes on img_1 of both shots; scale terciles come from the TRAIN pair rows (no labels, no test).
    # Pair-weighted (an anchor counts twice). Unique-shot terciles differ by under 0.01 (MovieNet boxes 0.299, 0.496 against 0.291, 0.490),
    # kept as is so the reported cells stay reproducible (audit 2026-12-02).
    tr = d[(d.split == "train") & (d.main == 1)]
    cuts = tuple(pd.concat([tr.share_a, tr.share_b]).dropna().quantile([1 / 3, 2 / 3]))
    both = d.share_a.notna() & d.share_b.notna()
    sl["boxes_both"] = (base & both.to_numpy(), "two")
    scale = pair_cells(tercile_class(d.share_a, cuts), tercile_class(d.share_b, cuts), ["wide", "medium", "close"])
    people = pair_cells(people_class(d.people_a), people_class(d.people_b), ["1", "2", "3"])
    for prefix, cell in (("scale", scale), ("people", people)):
        for c in sorted(cell.dropna().unique()):
            sl[f"{prefix}_{c}"] = (base & (cell == c).to_numpy(), "two")
    first, second = scale.str.split("+").str[0], scale.str.split("+").str[1]
    sl["scale_same"] = (base & ((first == second) & scale.notna()).to_numpy(), "two")
    sl["scale_diff"] = (base & ((first != second) & scale.notna()).to_numpy(), "two")
    print(f"shot-scale terciles of train pair shots (largest person box share): {cuts[0]:.3f}, {cuts[1]:.3f}")
    if "story_a" in d.columns:  # task 11 (story_slices.py): all positives against negatives in the same / a different story segment
        known = (d.story_a.notna() & d.story_b.notna()).to_numpy()
        same = known & (d.story_a == d.story_b).to_numpy()
        for name, neg in (("story_same", same), ("story_diff", known & ~same)):
            sl[name] = (base & ((lab == 1) | neg), "two")
            for t in ("neighbor", "far"):  # story level is confounded with the tier, so compare inside each tier
                sl[f"{t}_{name}"] = (base & ((lab == 1) | ((tier == t) & neg)), "two")
    return sl


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--hist", required=True)
    ap.add_argument("--slices", required=True)
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--split", default="test", choices=["val", "test"])
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ref", default=None, help="model the paired differences are taken against (default: first)")
    ap.add_argument("--diff-all", action="store_true", help="paired differences on every slice, not only all, neighbor, far")
    a = ap.parse_args()

    d = pd.read_csv(a.pairs)
    h = pd.read_csv(a.hist)
    s = pd.read_csv(a.slices)
    assert len(h) == len(d) == len(s) and (h.pair_id == np.arange(len(d))).all() and (s.pair_id == np.arange(len(d))).all()
    d = pd.concat([d, h[[c for c in h.columns if c.startswith("ni_")] + ["hist_sim"]], s.drop(columns="pair_id")], axis=1)
    label = d.label.to_numpy()
    slices = build_slices(d, a.split)
    kept_neg = {c: int(((d.split == a.split) & (d.main == 1) & d[c].astype(bool)).sum()) for c in d.columns if c.startswith("ni_")}

    models = dict(load_model(m, len(d)) for m in a.models)
    names = list(models)
    ref = a.ref or names[0]
    cuts = {}
    for nm, sc in models.items():  # cutoff on val main pairs only
        v = ((d.split == "val") & (d.main == 1)).to_numpy() & ~np.isnan(sc)
        cuts[nm] = val_cutoff(sc[v], label[v])

    def metrics(nm: str, mask: np.ndarray, kind: str, idx: np.ndarray | None = None) -> dict[str, float]:
        m = mask if idx is None else idx[mask[idx]]
        sc = models[nm][m]
        ok = ~np.isnan(sc)
        sc, y = sc[ok], label[m][ok]
        if len(y) == 0:
            return {}
        if kind == "pos":
            return {"recall": recall(sc, y, cuts[nm])}
        return {"bal": bal_acc(sc, y, cuts[nm]), "auc": auc(sc, y)}

    def diff_vals(nm: str, sub: np.ndarray, kind: str) -> dict[str, float]:
        """Metric of nm minus metric of ref on the same pairs (sub = row numbers), per slice kind."""
        y = label[sub]
        f = lambda m_: ({"recall": recall(models[m_][sub], y, cuts[m_])} if kind == "pos"  # noqa: E731
                        else {"bal": bal_acc(models[m_][sub], y, cuts[m_]), "auc": auc(models[m_][sub], y)})
        x, r = f(nm), f(ref)
        return {k: x[k] - r[k] for k in x}

    movie = d.movie.to_numpy()
    split_idx = np.where((d.split == a.split).to_numpy())[0]
    movies_in = sorted(set(movie[split_idx]))
    by_movie = {m: split_idx[movie[split_idx] == m] for m in movies_in}
    rng = np.random.default_rng(a.seed)
    boot: dict[tuple, list[float]] = {}
    for _ in range(a.boot):
        idx = np.concatenate([by_movie[m] for m in rng.choice(movies_in, size=len(movies_in))])
        for sname, (mask, kind) in slices.items():
            for nm in names:
                for k, v in metrics(nm, mask, kind, idx).items():
                    boot.setdefault((nm, sname, k), []).append(v)
            if sname in DIFF_SLICES or a.diff_all:
                for nm in names:
                    if nm == ref:
                        continue
                    both = ~np.isnan(models[nm]) & ~np.isnan(models[ref])
                    sub = idx[(mask & both)[idx]]
                    if len(sub) == 0:
                        continue
                    for k, v in diff_vals(nm, sub, kind).items():
                        boot.setdefault((f"diff_{nm}_minus_{ref}", sname, k), []).append(v)

    def ci(key: tuple) -> tuple[float, float]:
        v = boot.get(key)
        return tuple(np.nanpercentile(v, [2.5, 97.5])) if v else (float("nan"), float("nan"))

    out = []
    for nm in names:
        for sname, (mask, kind) in slices.items():
            m = mask & ~np.isnan(models[nm])
            y = label[m]
            res = metrics(nm, mask, kind)
            if not res:
                continue
            row = {"model": nm, "slice": sname, "kind": kind, "n_pos": int(y.sum()), "n_neg": int((1 - y).sum()),
                   "ni_removed_neg": kept_neg.get(sname, ""), "cutoff": cuts[nm]}
            for k, v in res.items():
                lo, hi = ci((nm, sname, k))
                row.update({k: v, f"{k}_lo": lo, f"{k}_hi": hi})
            out.append(row)
    for nm in names:
        if nm == ref:
            continue
        for sname, (mask, kind) in slices.items():
            if not (sname in DIFF_SLICES or a.diff_all):
                continue
            both = ~np.isnan(models[nm]) & ~np.isnan(models[ref]) & mask
            if not both.any():
                continue
            sub = np.where(both)[0]
            row = {"model": f"diff_{nm}_minus_{ref}", "slice": sname, "kind": "diff", "n_pos": int(label[sub].sum()),
                   "n_neg": int((1 - label[sub]).sum())}
            for k, v in diff_vals(nm, sub, kind).items():
                lo, hi = ci((f"diff_{nm}_minus_{ref}", sname, k))
                row.update({k: v, f"{k}_lo": lo, f"{k}_hi": hi})
            out.append(row)
    cols = ["model", "slice", "kind", "n_pos", "n_neg", "ni_removed_neg", "cutoff", "bal", "bal_lo", "bal_hi", "auc", "auc_lo", "auc_hi",
            "recall", "recall_lo", "recall_hi"]
    pd.DataFrame(out).reindex(columns=cols).to_csv(a.out, index=False, float_format="%.4f")
    print(f"split {a.split}, {len(movies_in)} movies, boot {a.boot}, ref {ref}, {len(slices)} slices, wrote {a.out}")
    for r in out:
        if r["slice"] in ("all", "neighbor", "far", "other_movie") and r["kind"] != "diff":
            print(f"{r['model'][:22]:22s}{r['slice']:12s} n {r['n_pos'] + r['n_neg']:6d} bal {r['bal']:.4f} "
                  f"[{r.get('bal_lo', float('nan')):.4f},{r.get('bal_hi', float('nan')):.4f}] auc {r['auc']:.4f}")


if __name__ == "__main__":
    main()
