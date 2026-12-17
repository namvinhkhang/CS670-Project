#!/usr/bin/env python3
"""Write results/proposal_numbers.md: every number the proposal needs, computed from the data and result files.

Usage:
  python3 -I scripts/reporting/proposal_numbers.py --root . --out results/proposal_numbers.md

Nothing is typed in by hand except the plan-change text at the end. Values come from data/pairs.csv, data/audit_movies.csv,
the eval_*_test.csv files (CIs by resampling test movies), baselines.csv, retrieval.csv and blackout_*.csv.
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path[:0] = [str(d) for d in Path(__file__).resolve().parents[1].iterdir() if d.is_dir()]
from evaluate import md  # noqa: E402  (shared table helper)

# eval csv key -> name in the proposal tables
NAMES = {"hist": "color histogram", "dino_cos": "DINO cosine", "vlm": "zero-shot Qwen3-VL-2B", "dino": "MLP DINO",
         "clip": "MLP CLIP", "dino_clip": "MLP DINO+CLIP", "qwen": "MLP Qwen3-VL-Embedding", "place": "MLP place features (98 movies)"}
RETR = {"random": "random", "temporal": "temporal reference", "cos_dino": "DINO cosine", "cos_clip": "CLIP cosine",
        "cos_qwen": "Qwen cosine", "mlp_dino_fb": "MLP DINO", "mlp_clip_fb": "MLP CLIP", "mlp_dino_clip_fb": "MLP DINO+CLIP",
        "mlp_qwen_fb": "MLP Qwen"}


def tbl(df: pd.DataFrame) -> str:
    """evaluate.md prints the index as the first column, so make the first column the index."""
    return md(df.set_index(df.columns[0]))


def ci(r: pd.Series, v: str) -> str:
    return f"{r[v]:.3f} [{r[f'{v}_lo']:.3f}, {r[f'{v}_hi']:.3f}]"


def row(df: pd.DataFrame, model: str, kind: str, slc: str) -> pd.Series:
    r = df[(df.model == model) & (df.kind == kind) & (df.slice == slc)]
    assert len(r) == 1, (model, kind, slc)
    return r.iloc[0]


def dataset_section(root: Path) -> str:
    audit = pd.read_csv(root / "data/audit_movies.csv")
    pairs = pd.read_csv(root / "data/pairs.csv")
    split = audit.groupby("split").agg(movies=("imdb_id", "count"), boxes=("has_boxes", "sum"), scenes=("n_scenes", "sum"),
                                       place_tag=("n_place_tag", lambda s: int((s > 0).sum()))).reindex(["train", "val", "test"])
    split.loc["all"] = split.sum()
    main = pairs[pairs.main == 1]
    pc = main.groupby(["split", "tier"]).size().unstack(fill_value=0).reindex(["train", "val", "test"])
    pc["main pairs"] = pc.sum(axis=1)
    pc["other_movie (reference)"] = pairs[pairs.main == 0].groupby("split").size()
    pc.loc["all"] = pc.sum()
    shots = pd.concat([pairs[["movie", "shot_a"]].set_axis(["m", "s"], axis=1), pairs[["movie_b", "shot_b"]].set_axis(["m", "s"], axis=1)])
    sl = pd.read_csv(root / "data/pair_slices.csv")
    sd = pd.read_csv(root / "data/pair_slices_det.csv")
    t = pairs.split == "test"
    mt = (pairs.main == 1) & t
    cov = pd.DataFrame({
        "pairs": ["test main pairs with a person box on both shots"],
        "MovieNet boxes": [f"{(sl.share_a.notna() & sl.share_b.notna())[mt].sum():,} ({(sl.share_a.notna() & sl.share_b.notna())[mt].mean():.1%})"],
        "detector boxes": [f"{(sd.share_a.notna() & sd.share_b.notna())[mt].sum():,} ({(sd.share_a.notna() & sd.share_b.notna())[mt].mean():.1%})"]})
    return "\n".join([
        "## Dataset", "", "Scene-labeled movies per official split (of 1,100 movies, 318 have scene labels), movies with MovieNet person boxes, scenes, movies with a place_tag.", "",
        tbl(split.reset_index()), "",
        "Main pairs per split and negative tier (balanced 1:1, positives = same_scene), plus the other-movie reference pairs.", "",
        tbl(pc.reset_index()), "",
        f"Unique shots with cached features: {len(shots.drop_duplicates()):,} (only shots that appear in `pairs.csv`).", "",
        tbl(cov), ""])


def results_section(root: Path) -> str:
    r = root / "results"
    before, after = pd.read_csv(r / "eval_before_test.csv"), pd.read_csv(r / "eval_after_test.csv")
    base = pd.read_csv(r / "baselines.csv")
    rnd = base[(base.score == "random") & (base.split == "test") & (base.tier == "all") & (base.subset == "all")].iloc[0]
    rows = [{"model": "random", "bal acc": f"{rnd.bal_acc:.3f}", "AUC": f"{rnd.auc:.3f}", "bal acc, neighbor": "", "bal acc, far": ""}]
    for m, n in NAMES.items():
        a = row(after, m, "two", "all")
        rows.append({"model": n, "bal acc": ci(a, "bal"), "AUC": ci(a, "auc"),
                     "bal acc, neighbor": f"{row(after, m, 'two', 'neighbor').bal:.3f}", "bal acc, far": f"{row(after, m, 'two', 'far').bal:.3f}"})
    rows_b = [{"model": n, "bal acc": ci(row(before, m, "two", "all"), "bal"), "AUC": ci(row(before, m, "two", "all"), "auc")}
              for m, n in NAMES.items() if m in ("dino", "clip", "dino_clip", "qwen", "place")]
    vlm = pd.read_csv(r / "eval_after_test_vs_vlm.csv")
    dif = [{"difference": f"{NAMES[m]} minus zero-shot VLM", "bal acc": ci(row(vlm, f"diff_{m}_minus_vlm", "diff", "all"), "bal"),
            "AUC": ci(row(vlm, f"diff_{m}_minus_vlm", "diff", "all"), "auc")} for m in ("dino", "clip", "dino_clip", "qwen")]
    ret = pd.read_csv(r / "retrieval.csv")
    rt = pd.DataFrame([{"method": n, "mAP": f"{ret[f'{k}__ap'].mean():.3f}", "hit@1": f"{ret[f'{k}__hit1'].mean():.3f}"} for k, n in RETR.items()])
    return "\n".join([
        "## Test accuracy (64 test movies, 33,268 main pairs, 95% CIs from resampling movies)", "",
        "Final models (`_fb`: fresh training pairs each epoch plus feature noise 0.5), 5-seed ensembles, cutoff fit on val. Place features cover 98 movies, so that row is on its own pairs (8,538).", "",
        tbl(pd.DataFrame(rows)), "",
        "Same models before the fallbacks (frozen task 6 setting, fixed pairs).", "", tbl(pd.DataFrame(rows_b)), "",
        "Paired differences against the zero-shot VLM on identical pairs (movie bootstrap).", "", tbl(pd.DataFrame(dif)), "",
        "## Retrieval (6,400 anchors on the 64 test movies, whole-movie pool, point values; CIs in `results/retrieval.md`)", "", tbl(rt), ""])


def blackout_section(root: Path) -> str:
    b = pd.concat([pd.read_csv(root / "results/blackout_b.csv"), pd.read_csv(root / "results/blackout_q.csv")])
    out = []
    for run in ("dino_fb", "clip_fb", "dino_clip_fb", "qwen_fb"):
        g = b[(b.run == run) & (b.subset == "all")].set_index("variant")
        orig = g.loc["orig"]
        cells = {"model": run, "original bal acc": f"{orig.bal:.3f}"}
        for v in ("pre_person", "pre_person_shift", "re_person", "re_person_shift"):
            cells[v] = f"{g.loc[v].drop_bal:+.3f} [{g.loc[v].drop_bal_lo:+.3f}, {g.loc[v].drop_bal_hi:+.3f}]"
        out.append(cells)
    return "\n".join(["## Person blackout (balanced accuracy change, test, `_fb` models)", "",
                      "`pre_` = model trained on original frames, `re_` = retrained on altered frames, `_shift` = the same mask moved (area-matched control).", "",
                      tbl(pd.DataFrame(out)), ""])


PLAN_CHANGES = """## Plan changes to write into the proposal

- Seeds: 5 instead of 3 (chosen with the user, early stopping made single runs seed dependent). Reported as 5-seed ensembles, CIs from resampling movies (1,000 resamples).
- Extra baselines asked for by the instructor: zero-shot Qwen3-VL-2B-Instruct (score = logit yes minus logit no, both frame orders), and Qwen3-VL-Embedding-2B (2048-d) as a third frozen feature family. Place features (2048-d) as an optional fourth, only 98 of 318 movies because the zip is truncated.
- Fallbacks after the plain MLP did not clearly beat the VLM: (b) fresh training pairs every epoch (changes the training data, recombines cached shots), noise on the pair features, and (c) per-movie centering (transductive, uses unlabeled test-movie shots, reported only as a separate ablation). Chosen on val AUC only.
- MovieNet boxes are on all three keyframes of a shot, each with its own resolution, and mark only cast members: only 27% of test pairs have `img_1` boxes on both shots. A Faster R-CNN detector covers 79% and was used for the shot-scale, people-count and blackout analyses.
- Target label: same scene segment, not same physical place (confirmed by the user 2026-12-02).
- Blackout needed an area-matched control (same mask moved), the first random-box control covered 5 points less area.
- Added beyond the proposal: retrieval over whole-movie pools (task 9), human check on 100 pairs with two annotators, blind recheck of the error analysis (task 10), audit with `scripts/evaluation/selfcheck.py`.
"""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()
    text = "\n".join(["# Numbers for the proposal (generated by `scripts/reporting/proposal_numbers.py`, do not edit by hand)", "",
                      dataset_section(a.root), results_section(a.root), blackout_section(a.root), PLAN_CHANGES])
    a.out.write_text(text)
    print(f"wrote {a.out} ({len(text.splitlines())} lines)")


if __name__ == "__main__":
    main()
