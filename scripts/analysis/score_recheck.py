#!/usr/bin/env python3
"""Score the blind recheck of the task 10 error analysis (sheet built by make_recheck_sheet.py).

Usage:
  /home/jerry/miniconda3/envs/movienet/bin/python -I scripts/analysis/score_recheck.py --dir results/error_analysis/recheck \
      --categories results/error_analysis/categories.csv --out results/error_analysis/recheck/scores.md

Inputs in --dir: labels_recheck.csv (item, scene, place), key_recheck.csv (item, pair_id, kind error|control, orig_item, label, tier).
Reports: can't-tell rate, how often the rater's scene answer differs from the label (errors against controls: the label-in-doubt rate,
controls give the background noise of the labels), place answer shares (errors against controls: are close-ups just as common among
correct calls?), and the categories derived from the answers (rules below) against the original by-eye `categories.csv` (Cohen's kappa).
Rules (same as make_recheck_sheet.py), applied to errors only:
  place == no_place                                  -> close_up
  label 0 (model said same):      diff_place -> true_miss; same_place -> label_doubt if scene == same and tier == neighbor, else returning_place
  label 1 (model said different): diff_place -> unrelated_in_scene; same_place -> true_miss
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact
from sklearn.metrics import cohen_kappa_score

sys.path[:0] = [str(d) for d in Path(__file__).resolve().parents[1].iterdir() if d.is_dir()]  # python -I drops the script dir from sys.path
from evaluate import md  # noqa: E402

SCENE, PLACE = {"same", "different", "cant_tell"}, {"no_place", "same_place", "diff_place"}
ORDER = ["close_up", "returning_place", "label_doubt", "unrelated_in_scene", "true_miss"]


def derive(r: pd.Series) -> str:
    """Category of one error from the rater's place and scene answers plus the key (rules in the module docstring)."""
    if r.place == "no_place":
        return "close_up"
    if r.label == 0:  # model said same
        if r.place == "diff_place":
            return "true_miss"
        return "label_doubt" if (r.scene == "same" and r.tier == "neighbor") else "returning_place"
    return "unrelated_in_scene" if r.place == "diff_place" else "true_miss"


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson interval for a share, fine for the small cells here."""
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return c - h, c + h


def share(k: int, n: int) -> str:
    lo, hi = wilson(k, n)
    return f"{k}/{n} = {k / max(n, 1):.3f} [{lo:.3f}, {hi:.3f}]"


def fisher_p(a: tuple[int, int], b: tuple[int, int]) -> str:
    """Two-sided Fisher p for (hits, n) in two groups."""
    p = fisher_exact([[a[0], a[1] - a[0]], [b[0], b[1] - b[0]]])[1]
    return "< 0.001" if p < 0.001 else f"{p:.3f}"  # 3 decimals would print 0.000


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True, type=Path)
    ap.add_argument("--categories", default=None, help="first-pass by-eye categories.csv; omit when there was no first pass (task 16, 8B)")
    ap.add_argument("--model", default="qwen_fb", help="name of the model whose errors were sampled, for the title text")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    lab = pd.read_csv(a.dir / "labels_recheck.csv")
    key = pd.read_csv(a.dir / "key_recheck.csv")
    assert len(lab) == len(key) == 76 and set(lab["item"]) == set(key["item"]), "labels and key must cover the same 76 items"
    assert lab.scene.isin(SCENE).all() and lab.place.isin(PLACE).all(), "every item needs a valid scene and place answer"
    d = key.merge(lab, on="item", validate="one_to_one")
    d["rater_same"] = d.scene.map({"same": 1, "different": 0})  # NaN for cant_tell
    err, ctl = d[d.kind == "error"], d[d.kind == "control"]
    assert len(err) == 50 and len(ctl) == 26

    out = ["# Task 10 recheck (blind second look)", "",
           f"76 items: the 50 sampled errors of `{a.model}` and 26 correct controls, shuffled, one rater who saw only the two frames "
           "(`scripts/analysis/make_recheck_sheet.py`, scored by `scripts/analysis/score_recheck.py`). Intervals are 95% Wilson, p values two-sided Fisher exact. "
           "Cells are small, so only large gaps count.", ""]

    # 1. can't tell, and scene answers against the label
    out += ["## Scene answer against the label", "",
            "Disagreement = the rater answered same where the label says different, or different where it says same. Can't tell is left out of that rate.", ""]
    rows = {}
    for name, g in [("errors", err), ("controls", ctl), ("errors, false same (label 0)", err[err.label == 0]),
                    ("errors, missed same (label 1)", err[err.label == 1]), ("controls, label 0", ctl[ctl.label == 0]),
                    ("controls, label 1", ctl[ctl.label == 1])]:
        ans = g.dropna(subset=["rater_same"])
        dis = int((ans.rater_same != ans.label).sum())
        rows[name] = [len(g), share(int((g.scene == "cant_tell").sum()), len(g)), share(dis, len(ans))]
    t = pd.DataFrame(rows, index=["items", "can't tell", "disagrees with label"]).T
    t.index.name = "group"
    out += [md(t), ""]
    ea, ca = err.dropna(subset=["rater_same"]), ctl.dropna(subset=["rater_same"])
    e_dis, c_dis = int((ea.rater_same != ea.label).sum()), int((ca.rater_same != ca.label).sum())
    out += [f"Disagreement, errors against controls: {e_dis}/{len(ea)} against {c_dis}/{len(ca)}, p = {fisher_p((e_dis, len(ea)), (c_dis, len(ca)))}. "
            f"Can't tell, errors against controls: p = "
            f"{fisher_p((int((err.scene == 'cant_tell').sum()), len(err)), (int((ctl.scene == 'cant_tell').sum()), len(ctl)))}.", ""]

    # 2. place answers
    out += ["## Place answer, errors against controls", ""]
    pl = pd.crosstab(d.kind, d.place).reindex(columns=["no_place", "same_place", "diff_place"]).fillna(0).astype(int)
    pl.insert(0, "n", pl.sum(axis=1))
    pl.index.name = "kind"
    out += [md(pl), ""]
    e_np, c_np = int((err.place == "no_place").sum()), int((ctl.place == "no_place").sum())
    out += [f"No place in view: errors {share(e_np, len(err))}, controls {share(c_np, len(ctl))}, p = {fisher_p((e_np, len(err)), (c_np, len(ctl)))}. "
            "A gap means close-ups are over-represented among errors, not just common among all pairs.", ""]

    # 2b. does the rater's scene answer follow the place answer, and does the place answer match the label?
    sp = d[d.scene.isin(["same", "different"]) & d.place.isin(["same_place", "diff_place"])]
    follows = int(((sp.place == "same_place") == (sp.scene == "same")).sum())
    pl2 = d[d.place.isin(["same_place", "diff_place"])]
    matches = int(((pl2.place == "same_place") == (pl2.label == 1)).sum())
    mm = pd.crosstab(pl2.place, pl2.label.map({0: "label different", 1: "label same"})).reindex(["same_place", "diff_place"])
    mm.index.name = "place answer"
    out += ["## Place against scene", "",
            f"The rater's scene answer follows the place answer (same place and same scene, or different places and different scene) on {share(follows, len(sp))} "
            f"of the items where both were answered. The place answer matches the label (same place with label same, different places with label different) on "
            f"{share(matches, len(pl2))} of the items with a same or different place answer. The mismatches are the cases where place and scene come apart "
            "(the sample is errors plus controls, so these are mechanisms, not population rates):", "", md(mm), ""]

    # 3. derived categories, against the by-eye ones when a first pass exists
    if a.categories:
        cat = pd.read_csv(a.categories).rename(columns={"item": "orig_item", "category": "eye"})
        e = err.assign(derived=err.apply(derive, axis=1)).merge(cat, on="orig_item", validate="one_to_one")
        kappa = cohen_kappa_score(e.eye, e.derived)
        same = int((e.eye == e.derived).sum())
        out += ["## Categories of the 50 errors: recheck against the first by-eye pass", "",
                f"Derived from the rater's answers plus the key (rules in the script docstring). Agreement {share(same, len(e))}, Cohen's kappa {kappa:.3f} "
                "(the category set is the same five, but the first pass was one rater who knew the truth, this one is blind).", ""]
        cnt = pd.DataFrame({"first pass": e.eye.value_counts(), "recheck": e.derived.value_counts()}).reindex(ORDER).fillna(0).astype(int)
    else:  # no first pass: only the categories derived from the blind answers
        e = err.assign(derived=err.apply(derive, axis=1), eye="")
        out += ["## Categories of the 50 errors, derived from the blind answers", "",
                "Derived from the rater's answers plus the key (rules in the script docstring). There was no first by-eye pass for these errors.", ""]
        cnt = pd.DataFrame({"recheck": e.derived.value_counts()}).reindex(ORDER).fillna(0).astype(int)
    cnt["recheck share"] = (cnt["recheck"] / len(e)).map("{:.2f}".format)
    cnt.index.name = "category"
    out += [md(cnt), ""]
    if a.categories:
        conf = pd.crosstab(e.eye, e.derived).reindex(index=ORDER, columns=ORDER).fillna(0).astype(int)
        conf.index.name = "first pass \\ recheck"
        out += ["Confusion (rows first pass, columns recheck):", "", md(conf), ""]
    by = pd.crosstab(e.derived, e.tier).reindex(ORDER).fillna(0).astype(int)
    by.insert(0, "n", by.sum(axis=1))
    by.index.name = "recheck category"
    out += ["Recheck categories by tier (returning_place and label_doubt are tier-defined, so their tier cells are by construction):", "", md(by), ""]
    e[["item", "orig_item", "pair_id", "label", "tier", "scene", "place", "eye", "derived"]].sort_values("item").to_csv(a.dir / "derived_categories.csv", index=False)

    Path(a.out).write_text("\n".join(out))
    print("\n".join(out))


if __name__ == "__main__":
    main()
