#!/usr/bin/env python3
"""Turn evaluate.py output into the markdown report: one table per slice group, a reading under each.

Usage:
  python3 -I scripts/evaluation/eval_report.py --eval results/eval_before_test.csv --eval-vs-vlm results/eval_before_test_vs_vlm.csv \
      --readings results/eval_readings_before.md --title "Evaluation before the fallbacks (test)" --out results/eval_before.md

Every number in the tables comes from the CSVs. Cells are `value (+-half-width of the 95% movie-bootstrap CI)`. The readings
file holds blocks `## <section key>` followed by the 3 lines to print under that table (a missing block prints a TODO).
"""
import argparse
import re
from pathlib import Path

import pandas as pd

ORDER = ["dino_cos", "hist", "vlm", "dino", "clip", "dino_clip", "qwen", "place"]
LABEL = {"dino_cos": "DINO cosine", "hist": "histogram", "vlm": "zero-shot VLM", "dino": "MLP DINO", "clip": "MLP CLIP",
         "dino_clip": "MLP DINO+CLIP", "qwen": "MLP Qwen emb.", "place": "MLP place (98 movies)"}
REF_LABEL = "MLP DINO"
# section key -> (title, slices, metric, caption)
SECTIONS = {
    "overall": ("Overall and negative tier, balanced accuracy", ["all", "neighbor", "far", "other_movie"], "bal",
                "Positives against all negatives, against neighbor-scene negatives, against far negatives, and the reference "
                "other-movie negatives (the VLM was not scored on those)."),
    "auc": ("Overall and negative tier, ROC-AUC", ["all", "neighbor", "far"], "auc", "Same pairs, threshold free."),
    "ni": ("Near-identical different-scene pairs removed, balanced accuracy",
           [f"ni_{c}" for c in ("0.60", "0.65", "0.70", "0.75", "0.80", "0.85", "0.90", "0.95")], "bal",
           "Column = histogram-similarity cutoff above which a different-scene pair counts as near-identical and is dropped. "
           "The whole sweep is shown, no cutoff is chosen."),
    "gap": ("Same-scene pairs by shot gap inside the scene, recall", ["gap_1-2", "gap_3-7", "gap_8-20", "gap_21+"], "recall",
            "Share of same-scene pairs called same, by the number of shots between the two frames."),
    "len": ("Same-scene pairs by scene length, recall", ["len_2-3", "len_4-9", "len_10-29", "len_30+"], "recall",
            "Share of same-scene pairs called same, by the number of shots in the scene."),
    "sim": ("Same-scene pairs by color-histogram similarity, recall", ["sim_lt0.3", "sim_0.3-0.5", "sim_0.5-0.7", "sim_ge0.7"],
            "recall", "Share of same-scene pairs called same, by HSV similarity of the pair (the histogram row is circular)."),
    "scale": ("Shot scale of the two shots, balanced accuracy",
              ["boxes_both", "scale_wide+wide", "scale_wide+medium", "scale_wide+close", "scale_medium+medium", "scale_medium+close",
               "scale_close+close", "scale_same", "scale_diff"], "bal",
              "Largest person box share of the frame on img_1, cut at terciles of the train shots. Only pairs with boxes on both "
              "shots (about 27%), `boxes_both` is the reference for that subset."),
    "people": ("People in view (img_1 boxes), balanced accuracy",
               ["people_1+1", "people_1+2", "people_1+3", "people_2+2", "people_2+3", "people_3+3"], "bal",
               "Number of person boxes per shot (3 means 3 or more), unordered pair of the two shots."),
}


def cell(r: pd.Series, metric: str) -> str:
    lo, hi = r[f"{metric}_lo"], r[f"{metric}_hi"]
    half = f" (±{(hi - lo) / 2:.3f})" if pd.notna(lo) else ""
    return f"{r[metric]:.3f}{half}"


def table(e: pd.DataFrame, slices: list[str], metric: str) -> str:
    x = e[e.kind != "diff"]
    n = {s: (x.n_pos + x.n_neg)[(x.model.isin(ORDER)) & (x.slice == s)] for s in slices}  # slice size = the model that scored most pairs
    head = [f"{s} (n={int(n[s].max())})" if len(n[s]) else s for s in slices]
    lines = ["| model | " + " | ".join(head) + " |", "|---|" + "---|" * len(slices)]
    for m in ORDER:
        cells = []
        for s in slices:
            r = x[(x.model == m) & (x.slice == s)]
            cells.append(cell(r.iloc[0], metric) if len(r) and pd.notna(r.iloc[0][metric]) else "")
        lines.append(f"| {LABEL[m]} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def diff_table(e_dino: pd.DataFrame, e_vlm: pd.DataFrame) -> str:
    lines = ["| model minus reference | reference | all, bal | neighbor, bal | far, bal | all, AUC |", "|---|---|---|---|---|---|"]
    for ref, e in ((REF_LABEL, e_dino), ("zero-shot VLM", e_vlm)):
        d = e[e.kind == "diff"]
        for m in ORDER:
            rows = d[d.model.str.startswith(f"diff_{m}_minus_")]
            if rows.empty:
                continue
            g = lambda s, k: rows[rows.slice == s].iloc[0]  # noqa: E731
            star = lambda r, k: "*" if (r[f"{k}_lo"] > 0 or r[f"{k}_hi"] < 0) else ""  # CI excludes 0  # noqa: E731
            cells = [f"{g(s, 'bal')['bal']:+.3f} [{g(s, 'bal')['bal_lo']:+.3f}, {g(s, 'bal')['bal_hi']:+.3f}]{star(g(s, 'bal'), 'bal')}"
                     for s in ("all", "neighbor", "far")]
            a = g("all", "auc")
            cells.append(f"{a['auc']:+.3f} [{a['auc_lo']:+.3f}, {a['auc_hi']:+.3f}]{star(a, 'auc')}")
            lines.append(f"| {LABEL[m]} | {ref} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", required=True)
    ap.add_argument("--eval-vs-vlm", default=None, help="second evaluate.py output with --ref vlm (omit: one difference table)")
    ap.add_argument("--readings", required=True)
    ap.add_argument("--title", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--models", nargs="+", default=None, help="name=Label in table order (default: the task 7 models)")
    ap.add_argument("--ref-label", default="MLP DINO", help="label of the reference of --eval")
    ap.add_argument("--note", default="", help="extra paragraph under the header (what the rows are)")
    ap.add_argument("--header", default=None, help="replace the test header paragraph (e.g. for a val diagnostic)")
    a = ap.parse_args()
    global REF_LABEL
    REF_LABEL = a.ref_label
    if a.models:
        ORDER[:] = [m.split("=", 1)[0] for m in a.models]
        LABEL.update(dict(m.split("=", 1) for m in a.models))
    e = pd.read_csv(a.eval)
    ev = pd.read_csv(a.eval_vs_vlm) if a.eval_vs_vlm else e.iloc[:0]
    rd = Path(a.readings)
    readings = dict(re.findall(r"^## (\S+)\n(.*?)(?=^## |\Z)", rd.read_text(), flags=re.S | re.M)) if rd.exists() else {}
    out = [f"# {a.title}", "",
           a.header or "Test movies (64), all pairs of the main set. Cutoffs are fit on val only. Cells: value (±half-width of the 95% CI from "
           "resampling test movies 1000 times). MLP rows are the mean logit of 5 seeds. `*` on a difference means the CI excludes 0.", ""]
    if a.note:
        out += [a.note, ""]
    for key, (title, slices, metric, cap) in SECTIONS.items():
        out += [f"## {title}", "", cap, "", table(e, slices, metric), "", readings.get(key, "TODO reading\n").strip(), ""]
    out += ["## Paired differences", "", "Difference in balanced accuracy and AUC on identical pairs, both models scored on the same "
            "resampled movies. Place is compared on its own 98-movie pairs.", "", diff_table(e, ev), "",
            readings.get("diff", "TODO reading\n").strip(), ""]
    Path(a.out).write_text("\n".join(out))
    print("wrote", a.out)


if __name__ == "__main__":
    main()
