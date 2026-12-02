#!/usr/bin/env python3
"""Score the 100-pair human check (task 10): each annotator against the key, agreement between the two, can't-tell rate,
and the models on the same 100 pairs.

Usage:
  /home/jerry/miniconda3/envs/movienet/bin/python -I scripts/score_human_check.py --pairs data/pairs.csv \
      --human-dir results/human_check --models qwen_fb=results/preds_qwen_fb_?.csv dino_clip_fb=results/preds_dino_clip_fb_?.csv \
      results/preds_base_vlm.csv --out results/human_check/scores.md

Accuracy is given two ways: on answered items only (can't tell dropped) and strict (can't tell counted as wrong).
Models use the evaluate.py rule: mean logit over seed files, cutoff = max balanced accuracy on VAL main pairs, never test.
Models are also scored on the items BOTH annotators answered, so the comparison is on the same items.
"""
import argparse
import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score, roc_curve

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate import load_model  # noqa: E402  (python -I drops the script dir from sys.path)

ANS = {"same": 1, "different": 0}


def acc_rows(pred: pd.Series, key: pd.DataFrame) -> dict[str, float]:
    """Accuracy overall and per tier for a prediction column aligned to key (NaN = no answer)."""
    out = {}
    for name, m in [("all", np.ones(len(key), bool))] + [(t, (key.tier == t).to_numpy()) for t in ("same_scene", "neighbor", "far")]:
        ok = pred[m].notna()
        right = (pred[m] == key.label[m]) & ok
        out[f"{name}_answered"] = float(right.sum() / ok.sum()) if ok.sum() else float("nan")
        out[f"{name}_strict"] = float(right.sum() / m.sum())
    return out


def md(df: pd.DataFrame) -> str:
    """Markdown table from a frame of strings (the env has no tabulate)."""
    head = "| " + " | ".join([df.index.name or ""] + list(df.columns)) + " |"
    rows = ["| " + " | ".join([str(i)] + [str(v) for v in r]) + " |" for i, r in zip(df.index, df.to_numpy())]
    return "\n".join([head, "|" + "---|" * (df.shape[1] + 1)] + rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--human-dir", required=True)
    ap.add_argument("--models", nargs="+", default=[])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    hd = Path(a.human_dir)
    key = pd.read_csv(hd / "key.csv").set_index("item")
    lab = {w: pd.read_csv(hd / f"labels_{w}.csv").set_index("item").answer for w in ("a", "b")}
    for w, s in lab.items():
        assert list(s.index) == list(key.index), f"labels_{w}: items differ from key"
        bad = set(s.dropna()) - {"same", "different", "cant_tell"}
        assert not bad and s.notna().all(), f"labels_{w}: blank or unknown answers {bad}"
    pred = {w: s.map(ANS) for w, s in lab.items()}  # cant_tell -> NaN

    lines = ["# Human check (task 10)", "", f"{len(key)} test pairs: " + ", ".join(f"{t} {n}" for t, n in key.tier.value_counts().items()), ""]
    rows = []
    for w in ("a", "b"):
        r = acc_rows(pred[w], key)
        r.update(who=f"annotator {w}", cant_tell=float((lab[w] == "cant_tell").mean()))
        rows.append(r)
    # models on the same pairs (cutoff from val, never test)
    d = pd.read_csv(a.pairs)
    cutoffs = {}
    both = pred["a"].notna() & pred["b"].notna()
    for spec in a.models:
        nm, sc = load_model(spec, len(d))
        v = ((d.split == "val") & (d.main == 1)).to_numpy() & ~np.isnan(sc)
        fpr, tpr, thr = roc_curve(d.label[v], sc[v])
        cutoffs[nm] = float(thr[np.argmax(tpr - fpr)])
        p = pd.Series((sc[key.pair_id.to_numpy()] >= cutoffs[nm]).astype(float), index=key.index)
        assert (d.label.to_numpy()[key.pair_id.to_numpy()] == key.label.to_numpy()).all(), "key labels differ from pairs.csv"
        r = acc_rows(p, key)
        r.update(who=f"model {nm}", cant_tell=float("nan"))
        both_r = acc_rows(p.where(both), key)
        r["both_answered_all"] = both_r["all_answered"]
        rows.append(r)
    for r in rows:  # humans on the same both-answered subset
        if "both_answered_all" not in r:
            w = r["who"][-1]
            r["both_answered_all"] = acc_rows(pred[w].where(both), key)["all_answered"]
    t = pd.DataFrame(rows).set_index("who")
    cols = ["cant_tell", "all_answered", "all_strict", "same_scene_answered", "neighbor_answered", "far_answered", "both_answered_all"]
    lines += ["## Accuracy against the key", "",
              "`answered` = can't-tell items dropped, `strict` = can't tell counts as wrong, `both` = only the "
              f"{int(both.sum())} items both annotators answered (same items for humans and models).", "",
              md(t[cols].map(lambda x: "" if pd.isna(x) else f"{x:.3f}")), ""]

    # agreement
    k3 = cohen_kappa_score(lab["a"], lab["b"])
    k2 = cohen_kappa_score(lab["a"][both], lab["b"][both])
    agree = float((lab["a"] == lab["b"]).mean())
    lines += ["## Agreement between the annotators", "",
              f"- exact agreement on 3 answers: {agree:.3f}; Cohen's kappa (3 answers) {k3:.3f}",
              f"- items both answered same/different: {int(both.sum())}; kappa on those {k2:.3f}, raw agreement {float((lab['a'][both] == lab['b'][both]).mean()):.3f}",
              f"- can't tell: A {int((lab['a'] == 'cant_tell').sum())}, B {int((lab['b'] == 'cant_tell').sum())}, "
              f"either {int(((lab['a'] == 'cant_tell') | (lab['b'] == 'cant_tell')).sum())}, both {int(((lab['a'] == 'cant_tell') & (lab['b'] == 'cant_tell')).sum())}", ""]

    # can't-tell rate by tier (ambiguity) and by true label
    amb = pd.DataFrame({w: (lab[w] == "cant_tell") for w in ("a", "b")}).assign(tier=key.tier).groupby("tier").mean()
    amb["n"] = key.tier.value_counts()
    lines += ["## Can't-tell rate by tier", "", md(amb.map(lambda x: f"{x:.3f}" if x < 1.5 else f"{int(x)}")), ""]
    lines += ["Model cutoffs (val): " + ", ".join(f"{k} {v:.3f}" for k, v in cutoffs.items()), "",
              "Per-tier cells hold 25 to 50 items, so one item moves a cell by 2 to 4 points: ties inside about 0.10 are noise.", ""]
    Path(a.out).write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
