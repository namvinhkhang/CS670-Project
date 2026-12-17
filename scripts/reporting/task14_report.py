#!/usr/bin/env python3
"""Task 14 report: the DINOv3 and three-keyframe tables that exist only as evaluate.py CSVs, one markdown file with a reading under each.

Usage:
  python3 -I scripts/reporting/task14_report.py --root . --readings results/task14/v3/task14_readings.md --out results/task14/v3/task14.md

Every cell comes from a CSV (paths in SECTIONS, relative to --root): `value [95% CI from 1,000 resamples of the test movies]`, signed for
paired differences (identical pairs). Val tables have no CI (--boot 0). The learning curve and story tables reuse task11_report.py with
DINOv3 labels. The readings file holds blocks `## <section key>` (a missing block prints a TODO), as in task11_report.py.
"""
import argparse
import re
import sys
from pathlib import Path

import pandas as pd

sys.path[:0] = [str(d) for d in Path(__file__).resolve().parents[1].iterdir() if d.is_dir()]  # python -I drops the script dir from sys.path
import task11_report as t11  # noqa: E402
from eval_report import LABEL, ORDER  # noqa: E402  (the same objects task11_report uses, relabelled below)
from evaluate import md  # noqa: E402

T, V, E = "results/task14", "results/task14/v3/eval", "results/task11"
TIERS = ["all", "neighbor", "far"]
# key -> (title, caption, [(source label, csv)], slices for balanced accuracy; AUC is always shown for `all`)
SECTIONS = {
    "rule": ("Pre-registered val rule: DINOv3 against DINO v1 (val)",
             "Val pairs of the 64 val movies. Rule fixed before the run: DINOv3 replaces DINO v1 if its `_fb` val AUC is higher by more than 0.005.",
             [("", f"{T}/eval_dinov3_val.csv")], ["all"]),
    "val_all": ("All `_fb` scorers on val (img_1)", "The headline rule reads val AUC (highest wins, a tie within 0.005 goes to the simpler model).",
                [("", f"{V}/eval_after_val.csv")], ["all"]),
    "v3v1": ("DINOv3 minus DINO v1 on test (img_1)", "Paired on the 33,268 test pairs; `v1` and `v3` are the same scorer with the other encoder.",
             [("cosine", f"{T}/eval_dinov3_cos_test.csv"), ("MLP _fb", f"{T}/eval_dinov3_fb_test.csv"),
              ("MLP +CLIP _fb", f"{T}/eval_dinov3_clip_fb_test.csv")], TIERS),
    "vlm2b": ("Every model against the zero-shot VLM 2B (test, img_1)",
              "Plain (20 epochs), `_fb` (fresh pairs + noise 0.5, 100 epochs) and `_fbc` (`_fb` + per-movie centering, a transductive ablation). "
              "Only the difference rows are listed; the model rows are in `eval_before_v3.md` and `eval_after_v3.md`.",
              [("plain", f"{V}/eval_before_test_vs_vlm.csv"), ("_fb", f"{V}/eval_after_test_vs_vlm.csv"), ("_fbc", f"{V}/eval_fbc_test_vs_vlm.csv")],
              TIERS),
    "vlm4b": ("Every `_fb` model against the zero-shot VLM 4B (test, img_1)",
              "The 4B saw img_1 only, as the MLPs here; its cutoff comes from its 4,000 val pairs. Only the difference rows are listed.",
              [("", f"{V}/eval_after_test_vs_vlm4b.csv")], TIERS),
    "fb_gain": ("Fallbacks: `_fb` minus plain, DINOv3 families (test)", "Paired on identical pairs.",
                [("DINOv3", f"{V}/eval_ba_dinov3_test.csv"), ("DINOv3+CLIP", f"{V}/eval_ba_dinov3_clip_test.csv")], TIERS + ["other_movie"]),
    "centering": ("Per-movie centering: `_fbc` minus `_fb`, DINOv3 families (test)",
                  "Transductive (centers each test movie on its own shots), reported as an ablation only.",
                  [("DINOv3", f"{V}/eval_cfb_dinov3_test.csv"), ("DINOv3+CLIP", f"{V}/eval_cfb_dinov3_clip_test.csv")], TIERS + ["other_movie"]),
    "place": ("Place features against DINOv3 trained on the same 60 movies (test, the 98 place movies)",
              "`dinov3_pm`: DINOv3 MLP trained only on the 60 train movies that have place features, so data are equal; `dinov3`: the full 190-movie run.",
              [("plain", f"{V}/eval_place_data_plain_test.csv"), ("_fb", f"{V}/eval_place_data_fb_test.csv")], ["all"]),
    "kf3": ("Three keyframes per shot: every headline scorer (test)",
            "Each scorer sees img_0, img_1 and img_2 (feature models: mean of the three L2-normalized features; VLM 4B and histogram: mean of the "
            "three per-keyframe scores). Differences: minus the VLM 4B on three keyframes, paired. `ens3`: the C1 logistic combiner of the VLM 4B, "
            "DINOv3+CLIP `_fb` and Qwen `_fb`, fit on val. Slices: detector boxes.",
            [("", f"{V}/eval_kf3_test.csv")], TIERS),
    "kf3_val": ("Three keyframes, val (diagnostic)", "Same scorers on the val pairs, no CI.", [("", f"{V}/eval_kf3_val.csv")], ["all"]),
    "kf_one_three": ("Three keyframes minus one keyframe, per scorer (test)", "`one` / `ref`: img_1 only; `three` / `kf3`: three keyframes.",
                     [("histogram", f"{T}/eval_kf_hist_test.csv"), ("DINOv3 cosine", f"{V}/eval_kf3_cos.csv"),
                      ("VLM 4B", f"{T}/eval_kf_vlm4b_test.csv"), ("CLIP full _fb", f"{T}/eval_kf_clip_full_fb_test.csv"),
                      ("MLP DINOv3 plain", f"{V}/eval_kf3_dinov3.csv"), ("MLP DINOv3 _fb", f"{V}/eval_kf3_dinov3_fb.csv"),
                      ("MLP DINOv3+CLIP plain", f"{V}/eval_kf3_dinov3_clip.csv"), ("MLP DINOv3+CLIP _fb", f"{V}/eval_kf3_dinov3_clip_fb.csv"),
                      ("MLP Qwen _fb (task 11)", f"{E}/eval_kf3_qwen_fb_test.csv"), ("ens3 (DINOv3)", f"{V}/eval_kf_ens3_test.csv")], ["all"]),
    "lowres": ("Lower resolution with DINOv3 (test)", "`lr50`, `lr25`: frame shrunk by 0.5 or 0.25 before the encoder; ref: the original frame.",
               [("DINOv3 cosine", f"{V}/eval_lr_cos.csv"), ("MLP DINOv3 plain", f"{V}/eval_lr_dinov3.csv"), ("MLP DINOv3 _fb", f"{V}/eval_lr_dinov3_fb.csv"),
                ("MLP DINOv3+CLIP plain", f"{V}/eval_lr_dinov3_clip.csv"), ("MLP DINOv3+CLIP _fb", f"{V}/eval_lr_dinov3_clip_fb.csv")], ["all"]),
    "alltrain": ("Fresh pairs from all train shots with DINOv3 (test)", "`all`: fresh pairs from every labeled non-dark train shot; ref: the `_fb` run.",
                 [("MLP DINOv3 _fb", f"{V}/eval_alltrain_dinov3_fb.csv"), ("MLP DINOv3+CLIP _fb", f"{V}/eval_alltrain_dinov3_clip_fb.csv")], ["all"]),
    "clipfull": ("DINOv3+CLIP with CLIP on the full frame against the center crop (test)", "`full`: CLIP sees the whole frame resized to 224x224.",
                 [("plain", f"{V}/eval_clipfull_dc_plain.csv"), ("_fb", f"{V}/eval_clipfull_dc_fb.csv")], ["all"]),
}
DIFF_ONLY = {"vlm2b", "vlm4b"}
V3_LABELS = {"dino": "MLP DINOv3", "dino_clip": "MLP DINOv3+CLIP"}  # the shadow-root learning curve names DINOv3 `dino`
V3_ORDER = {"dinov3_cos": "DINOv3 cosine", "hist": "histogram", "vlm": "zero-shot VLM", "dinov3": "MLP DINOv3", "clip": "MLP CLIP",
            "dinov3_clip": "MLP DINOv3+CLIP", "qwen": "MLP Qwen emb.", "place": "MLP place (98 movies)"}


def cell(r: pd.Series, k: str) -> str:
    sign = r.model.startswith("diff_")
    f = "{:+.3f}" if sign else "{:.3f}"
    if pd.isna(r[k]):
        return ""
    if pd.isna(r[f"{k}_lo"]):
        return f.format(r[k])
    lo, hi = r[f"{k}_lo"], r[f"{k}_hi"]
    assert lo <= r[k] <= hi, f"{r.model} {k}: point outside its CI"
    return f"{f.format(r[k])} [{f.format(lo)}, {f.format(hi)}]"


def table(root: Path, sources: list[tuple[str, str]], slices: list[str], diff_only: bool) -> str:
    rows = []
    for label, path in sources:
        ev = pd.read_csv(root / path)
        for m in ev.model.unique():
            if diff_only and not m.startswith("diff_"):
                continue
            g = ev[ev.model == m].set_index("slice")
            row = {"model": f"{label}: {m}" if label else m}
            for s in slices:
                row[f"bal {s}"] = cell(g.loc[s], "bal") if s in g.index else ""
            row["AUC all"] = cell(g.loc["all"], "auc")
            rows.append(row)
    return md(pd.DataFrame(rows).set_index("model"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, type=Path)
    ap.add_argument("--readings", required=True, type=Path)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    readings = {}
    if a.readings.exists():
        for block in re.split(r"^## ", a.readings.read_text(), flags=re.M)[1:]:
            key, _, body = block.partition("\n")
            readings[key.strip()] = body.strip()
    sections = [(k, title, cap + "\n\n" + table(a.root, src, sl, k in DIFF_ONLY)) for k, (title, cap, src, sl) in SECTIONS.items()]
    LABEL.update(V3_LABELS)  # learning curve: read through the shadow root, where `dino` is DINOv3
    sections += t11.lcurve_section(a.root / "results/task14/v3/learning_curve.csv")
    ORDER[:] = list(V3_ORDER)  # story table: model names of the DINOv3 evaluate.py run
    LABEL.update(V3_ORDER)
    if (a.root / V / "story_contrast.csv").exists():
        sections += t11.story_section(a.root / V)
    parts = ["# Task 14: DINOv3 and three keyframes (tables)", "",
             "Generated by `scripts/reporting/task14_report.py` from the evaluate.py CSVs listed in its `SECTIONS`; readings quote its cells. "
             "Cells: value [95% CI, movie bootstrap]; `diff_x_minus_y` rows are paired differences on identical pairs. 64 test movies, "
             "33,268 test pairs unless stated. Nothing on test was used to choose a model."]
    for key, title, body in sections:
        parts += ["", f"## {title}", "", body, "", readings.get(key, f"TODO: reading for `{key}`.")]
    Path(a.out).write_text("\n".join(parts) + "\n")
    print(f"wrote {a.out}: {[k for k, _, _ in sections]}")


if __name__ == "__main__":
    main()
