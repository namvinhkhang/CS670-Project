#!/usr/bin/env python3
"""Task 11 report: tables from the follow-up CSVs plus a reading under each, written to one markdown file.

Usage:
  python3 -I scripts/reporting/task11_report.py --dir results/task11 --blackout results/blackout_b.csv --lcurve results/learning_curve.csv \
      --readings results/task11_readings.md --out results/task11.md

Sections appear only when their inputs exist: story (eval_story_test.csv, story_contrast.csv), clip (eval_clipfull_*_test.csv and
the clip_full rows of blackout_b.csv), kf3, lowres and alltrain (eval_<tag>_test.csv from run_followups.sh), lcurve (learning_curve.csv).
Cells: value [95% CI from resampling test movies]; differences are paired, on identical pairs. The readings file holds blocks
`## <section key>` with the lines to print under that table (a missing block prints a TODO), as in eval_report.py.
"""
import argparse
import re
import sys
from pathlib import Path

import pandas as pd

sys.path[:0] = [str(d) for d in Path(__file__).resolve().parents[1].iterdir() if d.is_dir()]
from eval_report import LABEL, ORDER  # noqa: E402  (shared model order and names)
from evaluate import md  # noqa: E402

CMP = {"cos": "cosine", "plain": "MLP CLIP plain", "fb": "MLP CLIP _fb", "dc_plain": "MLP DINO+CLIP plain", "dc_fb": "MLP DINO+CLIP _fb"}
VARIANTS = {"kf3": ["kf3_cos", "kf3_dino", "kf3_dino_fb", "kf3_dino_clip", "kf3_dino_clip_fb", "kf3_qwen", "kf3_qwen_fb"],
            "lowres": ["lr_cos", "lr_dino", "lr_dino_fb", "lr_dino_clip", "lr_dino_clip_fb"],
            "alltrain": ["alltrain_dino_fb", "alltrain_dino_clip_fb", "alltrain_qwen_fb"]}
VLABEL = {"cos": "DINO cosine", "dino": "MLP DINO plain", "dino_fb": "MLP DINO _fb", "dino_clip": "MLP DINO+CLIP plain",
          "dino_clip_fb": "MLP DINO+CLIP _fb", "qwen": "MLP Qwen emb. plain", "qwen_fb": "MLP Qwen emb. _fb"}


def ci(r: pd.Series, k: str, sign: bool = False) -> str:
    f = "{:+.3f}" if sign else "{:.3f}"
    return f"{f.format(r[k])} [{f.format(r[k + '_lo'])}, {f.format(r[k + '_hi'])}]"


def get(df: pd.DataFrame, model: str, slc: str) -> pd.Series:
    r = df[(df.model == model) & (df.slice == slc)]
    assert len(r) == 1, (model, slc, len(r))
    return r.iloc[0]


def story_section(d: Path) -> list[tuple[str, str, str]]:
    ev, con = pd.read_csv(d / "eval_story_test.csv"), pd.read_csv(d / "story_contrast.csv")
    rows = []
    for m in [m for m in ORDER if m in set(ev.model)]:
        row = {"model": LABEL[m]}
        for t in ("neighbor", "far"):
            row[f"{t} same story"] = f"{get(ev, m, f'{t}_story_same').bal:.3f}"
            row[f"{t} different story"] = f"{get(ev, m, f'{t}_story_diff').bal:.3f}"
            c = con[(con.model == m) & (con.a == f"{t}_story_same")].iloc[0]
            row[f"{t}: same minus different"] = f"{c.bal_diff:+.3f} [{c.bal_lo:+.3f}, {c.bal_hi:+.3f}]"
        rows.append(row)
    n = ev.groupby("slice").n_neg.first()
    cap = (f"Balanced accuracy, `_fb` models and baselines, test. All positives against the negatives of one cell, so cells differ only "
           f"in their negatives. Negatives with a known story for both shots: neighbor {n['neighbor_story_same']} same story, "
           f"{n['neighbor_story_diff']} different; far {n['far_story_same']} same, {n['far_story_diff']} different. A shot has a story only "
           f"when exactly one MovieNet story segment covers it (`scripts/data/story_slices.py`). Differences: paired movie bootstrap (`eval_slice_contrast.py --set story`).")
    return [("story", "Story segments: same-story against different-story negatives", cap + "\n\n" + md(pd.DataFrame(rows).set_index("model")))]


def clip_section(d: Path, blackout: Path) -> list[tuple[str, str, str]]:
    rows, scale = [], []
    for k, name in CMP.items():
        f = d / f"eval_clipfull_{k}_test.csv"
        if not f.exists():
            continue
        ev = pd.read_csv(f)
        crop, full, diff = get(ev, "crop", "all"), get(ev, "full", "all"), get(ev, "diff_full_minus_crop", "all")
        rows.append({"model": name, "crop bal": f"{crop.bal:.3f}", "full bal": f"{full.bal:.3f}", "full minus crop, bal": ci(diff, "bal", True),
                     "crop AUC": f"{crop.auc:.3f}", "full AUC": f"{full.auc:.3f}", "full minus crop, AUC": ci(diff, "auc", True)})
        srow = {"model": name}
        for c in ("scale_wide+wide", "scale_wide+medium", "scale_wide+close", "scale_medium+medium", "scale_medium+close", "scale_close+close"):
            srow[c.replace("scale_", "")] = f"{get(ev, 'diff_full_minus_crop', c).bal:+.3f}"
        scale.append(srow)
    if not rows:
        return []
    out = [("clip", "CLIP on the full frame against the center crop",
            "Test, 33,268 pairs, 5-seed ensembles, each comparison on identical pairs. `full`: the whole frame resized to 224x224 (as DINO); "
            "`crop`: the default CLIP processor (short side 224, center crop, the middle 60% of a 397x240 frame).\n\n"
            + md(pd.DataFrame(rows).set_index("model"))),
           ("clip_scale", "Full minus crop by shot scale (detector boxes), balanced accuracy",
            "Paired difference per shot-scale cell (CIs in `results/task11/eval_clipfull_*_test.csv`).\n\n" + md(pd.DataFrame(scale).set_index("model")))]
    if blackout.exists():
        b = pd.read_csv(blackout)
        b = b[(b.subset == "all") & b.run.isin(["clip_plain", "clip_fb", "clip_full_plain", "clip_full_fb"])]
        if set(b.run) >= {"clip_full_plain", "clip_full_fb"}:
            brow = []
            for run in ("clip_plain", "clip_full_plain", "clip_fb", "clip_full_fb"):
                g = b[b.run == run].set_index("variant")
                brow.append({"run": run, **{v: ci(g.loc[v], "drop_auc", True) for v in
                             ("re_person_minus_person_shift", "re_largest_minus_largest_shift", "re_keep_minus_keep_shift")}})
            out.append(("clip_blackout", "Blackout with area-matched controls: CLIP crop against CLIP full frame",
                        "Retrained models, ROC-AUC of the person mode minus its moved-mask control (positive = removing people costs less than "
                        "removing the same area elsewhere), from `" + str(blackout) + "` (the task 8b rows reproduce `results/blackout_b.csv` exactly).\n\n" + md(pd.DataFrame(brow).set_index("run"))))
    return out


def variant_section(d: Path, key: str) -> list[tuple[str, str, str]]:
    rows = []
    for tag in VARIANTS[key]:
        f = d / f"eval_{tag}_test.csv"
        if not f.exists():
            continue
        ev = pd.read_csv(f)
        model = tag.split("_", 1)[1]
        others = [m for m in ev.model.unique() if m != "ref" and not m.startswith("diff")]
        row = {"model": VLABEL[model], "ref bal": f"{get(ev, 'ref', 'all').bal:.3f}"}
        for o in others:
            row[f"{o} bal"] = f"{get(ev, o, 'all').bal:.3f}"
            row[f"{o} minus ref, bal"] = ci(get(ev, f"diff_{o}_minus_ref", "all"), "bal", True)
            row[f"{o} minus ref, AUC"] = ci(get(ev, f"diff_{o}_minus_ref", "all"), "auc", True)
        rows.append(row)
    if not rows:
        return []
    title = {"kf3": "Three keyframes per shot (mean feature) against the middle keyframe",
             "lowres": "Lower resolution: frames shrunk to 50% and 25% before the encoder",
             "alltrain": "Fresh pairs from all train shots against fresh pairs from the pairs.csv shots"}[key]
    cap = {"kf3": "`kf3`: mean of the L2-normalized features of img_0, img_1, img_2; ref: img_1 only. Test, paired on identical pairs.",
           "lowres": "`lr50`, `lr25`: frame shrunk by 0.5 or 0.25 (box filter), the processor then resizes to 224 as usual; ref: the original frame.",
           "alltrain": "`all`: the `_fb` setting, but fresh pairs are drawn each epoch from every labeled, non-dark shot of the 190 train movies "
                       "(`data/train_shots.csv`); ref: the task 6 `_fb` run, whose fresh pairs reuse only the shots of the train rows of pairs.csv. "
                       "Same val/test pairs and features, paired on identical pairs."}[key]
    return [(key, title, cap + "\n\n" + md(pd.DataFrame(rows).set_index("model")))]


def lcurve_section(f: Path) -> list[tuple[str, str, str]]:
    if not f.exists():
        return []
    lc = pd.read_csv(f, dtype={"pct": str})  # pct holds 25, 50, 100 and the difference labels "50-25", "100-50"
    runs = lc[lc.test_auc.notna()]
    rows = []
    for (fam, st), g in runs.groupby(["family", "setting"], sort=False):
        row = {"model": f"{LABEL[fam]} {'_fb' if st == 'fb' else st}"}
        for pct in (25, 50, 100):
            x = g[g.pct == str(pct)]
            row[f"{pct}% test AUC"] = f"{x.test_auc.mean():.3f}" + (f" ({x.test_auc.min():.3f} to {x.test_auc.max():.3f})" if len(x) > 1 else "")
        for p in ("50-25", "100-50"):
            r = lc[(lc.family == fam) & (lc.setting == st) & (lc.pct == p)].iloc[0]
            row[f"{p}"] = f"{r.test_auc_diff:+.3f} [{r.diff_lo:+.3f}, {r.diff_hi:+.3f}]"
        rows.append(row)
    return [("lcurve", "Learning curve: 25%, 50% and 100% of the 190 train movies",
             "Test AUC of 5-seed ensembles; 25% and 50% are the mean (range) over 3 nested subset draws, 100% is the task 6 run. "
             "Differences: test AUC of the larger minus the smaller fraction, averaged over subset draws, 95% CI from resampling test movies.\n\n"
             + md(pd.DataFrame(rows).set_index("model")))]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True, type=Path)
    ap.add_argument("--blackout", required=True, type=Path)
    ap.add_argument("--lcurve", required=True, type=Path)
    ap.add_argument("--readings", required=True, type=Path)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    readings = {}
    if a.readings.exists():
        for block in re.split(r"^## ", a.readings.read_text(), flags=re.M)[1:]:
            key, _, body = block.partition("\n")
            readings[key.strip()] = body.strip()
    sections = []
    if (a.dir / "eval_story_test.csv").exists():
        sections += story_section(a.dir)
    sections += clip_section(a.dir, a.blackout) + variant_section(a.dir, "kf3") + variant_section(a.dir, "lowres") + variant_section(a.dir, "alltrain") + lcurve_section(a.lcurve)
    parts = ["# Task 11 follow-ups (test)", "",
             "Every table is generated from the CSVs by `scripts/reporting/task11_report.py`; readings quote its cells. Nothing here was used to choose a model."]
    for key, title, body in sections:
        parts += ["", f"## {title}", "", body, "", readings.get(key, f"TODO: reading for `{key}`.")]
    Path(a.out).write_text("\n".join(parts) + "\n")
    print(f"wrote {a.out}: {[k for k, _, _ in sections]}")


if __name__ == "__main__":
    main()
