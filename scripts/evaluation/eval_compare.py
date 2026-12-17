#!/usr/bin/env python3
"""Paired-difference tables between two versions of the same models (before vs after the fallbacks, or without vs with centering).

Usage:
  python3 -I scripts/evaluation/eval_compare.py --files dino=results/eval_ba_dino_test.csv clip=results/eval_ba_clip_test.csv ... \
      --readings results/eval_readings_compare.md --title "After minus before the fallbacks (test)" --out results/eval_before_after.md

Each file comes from `evaluate.py --diff-all` run on two models (reference first), so its `diff_*` rows hold, for every slice, the
paired difference (second minus first) with a 95% movie-bootstrap CI. Cells are `+0.010 [+0.004, +0.016]*`, `*` = the CI excludes 0.
Metric per section as in eval_report.py (balanced accuracy, AUC, or recall for same-scene-only slices). Recall differences also move
with the cutoff, which is refit on val for each model, so read them together with the balanced-accuracy rows.
"""
import argparse
import re
import sys
from pathlib import Path

import pandas as pd

sys.path[:0] = [str(d) for d in Path(__file__).resolve().parents[1].iterdir() if d.is_dir()]  # python -I drops the script dir from sys.path
from eval_report import LABEL, SECTIONS  # noqa: E402


def cell(r: pd.Series, k: str) -> str:
    star = "*" if (r[f"{k}_lo"] > 0 or r[f"{k}_hi"] < 0) else ""
    return f"{r[k]:+.3f} [{r[f'{k}_lo']:+.3f}, {r[f'{k}_hi']:+.3f}]{star}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--files", nargs="+", required=True, help="family=csv from evaluate.py --diff-all")
    ap.add_argument("--readings", required=True)
    ap.add_argument("--title", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    diffs = {f.split("=")[0]: pd.read_csv(f.split("=", 1)[1]) for f in a.files}
    diffs = {fam: d[d.kind == "diff"] for fam, d in diffs.items()}
    rd = Path(a.readings)
    readings = dict(re.findall(r"^## (\S+)\n(.*?)(?=^## |\Z)", rd.read_text(), flags=re.S | re.M)) if rd.exists() else {}
    out = [f"# {a.title}", "", "Test movies (64). Each cell: difference between the two versions of the same model family on identical pairs, "
           "95% CI from resampling test movies 1000 times, `*` = CI excludes 0. MLP rows are 5-seed ensembles. Place is on its own 98 movies.", ""]
    for key, (title, slices, metric, _cap) in SECTIONS.items():
        if key == "auc":
            continue
        lines = ["| model | " + " | ".join(slices) + " |", "|---|" + "---|" * len(slices)]
        for fam in diffs:
            cells = []
            for s in slices:
                r = diffs[fam][diffs[fam].slice == s]
                cells.append(cell(r.iloc[0], metric) if len(r) and pd.notna(r.iloc[0][metric]) else "")
            lines.append(f"| {LABEL[fam]} | " + " | ".join(cells) + " |")
        out += [f"## {title}", "", "\n".join(lines), "", readings.get(key, "TODO reading\n").strip(), ""]
    Path(a.out).write_text("\n".join(out))
    print("wrote", a.out)


if __name__ == "__main__":
    main()
