#!/usr/bin/env python3
"""Draw the final report figures (task 12) from the generated result files, no model is run.

Usage:
  python3 -I scripts/reporting/make_figures.py --results results --out report/figures

Every number plotted is read from a CSV that another script wrote (eval_after*_test.csv, blackout_*.csv,
error_analysis/recheck/*), so the figures cannot drift from the tables. Models are the `_fb` fallback models
(5-seed ensembles) plus the untrained baselines. Error bars are the 95% CIs from resampling test movies.
"""
import argparse
import shutil
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path[:0] = [str(d) for d in Path(__file__).resolve().parents[1].iterdir() if d.is_dir()]
from score_recheck import ORDER, wilson  # noqa: E402  (shared helpers, never copied)

# (key in the eval csv, legend label, color). Okabe-Ito, so the lines stay apart for colorblind readers.
MODELS = [
    ("hist", "histogram", "#999999"),
    ("dino_cos", "DINO cosine", "#56B4E9"),
    ("vlm", "zero-shot VLM", "#CC79A7"),
    ("clip", "MLP CLIP", "#E69F00"),
    ("dino", "MLP DINO", "#0072B2"),
    ("dino_clip", "MLP DINO+CLIP", "#009E73"),
    ("qwen", "MLP Qwen emb.", "#D55E00"),
]
RUNS = [("dino_fb", "DINO", "#0072B2"), ("clip_fb", "CLIP", "#E69F00"), ("dino_clip_fb", "DINO+CLIP", "#009E73"),
        ("qwen_fb", "Qwen emb.", "#D55E00")]
DINO = "dino"  # key of the DINO family in the csvs; --dino dinov3 swaps it (task 14)
ENCODER = {"dino": "DINO", "dinov3": "DINOv3"}


def use_dino(key: str) -> None:
    """Point every DINO key and label at another DINO family (task 14: DINOv3 files, model names dinov3*)."""
    global DINO
    DINO = key
    sw = lambda k, n: (k.replace("dino", key), n.replace("DINO", ENCODER[key]))  # noqa: E731
    MODELS[:] = [(*sw(k, n), c) for k, n, c in MODELS]
    RUNS[:] = [(*sw(k, n), c) for k, n, c in RUNS]


def cell(df: pd.DataFrame, model: str, kind: str, slc: str) -> pd.Series:
    """The one row of an eval csv for (model, kind, slice); asserts it exists exactly once."""
    r = df[(df.model == model) & (df.kind == kind) & (df.slice == slc)]
    assert len(r) == 1, (model, kind, slc, len(r))
    return r.iloc[0]


def errbar(ax, x, r: pd.Series, val: str, **kw) -> None:
    ax.errorbar(x, r[val], yerr=[[r[val] - r[f"{val}_lo"]], [r[f"{val}_hi"] - r[val]]], capsize=2, **kw)


def fig_tier(ev: pd.DataFrame, out: Path, models: list[tuple[str, str, str]]) -> None:
    """Balanced accuracy by negative tier, all models, with the 50% chance line."""
    tiers = ["all", "neighbor", "far", "other_movie"]
    names = ["all negatives", "neighbor scene", "far scene", "other movie (reference)"]
    fig, ax = plt.subplots(figsize=(10, 4.2))
    w = 0.8 / len(models)
    for i, (m, lab, col) in enumerate(models):
        for j, t in enumerate(tiers):
            # the VLM was never scored on other-movie pairs, skip that cell
            if m == "vlm" and t == "other_movie":
                continue
            errbar(ax, j + (i - (len(models) - 1) / 2) * w, cell(ev, m, "two", t), "bal", fmt="o", color=col,
                   ms=4, label=lab if j == 0 else None)
    ax.axhline(0.5, color="k", lw=0.8, ls="--")
    ax.text(3.45, 0.505, "chance", ha="right", fontsize=8)
    ax.set_xticks(range(len(tiers)), names)
    ax.set_ylabel("balanced accuracy (test, 64 movies)")
    ax.set_ylim(0.45, 0.9)
    ax.legend(ncol=4, fontsize=8, loc="upper left", frameon=False)
    ax.set_title("Neighbor-scene negatives are the hardest tier for every model")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out, dpi=170)
    plt.close(fig)


def fig_slices(ev: pd.DataFrame, det: pd.DataFrame, out: Path, models: list[tuple[str, str, str]]) -> None:
    """Four slice panels: recall of same-scene pairs by gap, scene length and color similarity, then shot scale."""
    panels = [
        ("shot gap inside the scene", "pos", ["gap_1-2", "gap_3-7", "gap_8-20", "gap_21+"], ["1-2", "3-7", "8-20", "21+"], ev, "recall"),
        ("scene length (shots)", "pos", ["len_2-3", "len_4-9", "len_10-29", "len_30+"], ["2-3", "4-9", "10-29", "30+"], ev, "recall"),
        ("color similarity of the pair", "pos", ["sim_lt0.3", "sim_0.3-0.5", "sim_0.5-0.7", "sim_ge0.7"], ["<0.3", "0.3-0.5", "0.5-0.7", ">=0.7"], ev, "recall"),
        ("shot scale of the pair (detector boxes)", "two",
         ["scale_wide+wide", "scale_wide+medium", "scale_wide+close", "scale_medium+medium", "scale_medium+close", "scale_close+close"],
         ["wide\nwide", "wide\nmedium", "wide\nclose", "medium\nmedium", "medium\nclose", "close\nclose"], det, "bal"),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.9))
    for ax, (title, kind, slices, ticks, df, val) in zip(axes, panels):
        shown = [t for t in models if t[0] not in ("clip", DINO)]  # keep the lines readable, DINO+CLIP and Qwen stand for the MLPs
        for i, (m, lab, col) in enumerate(shown):
            for x, s in enumerate(slices):
                errbar(ax, x + (i - (len(shown) - 1) / 2) * 0.04, cell(df, m, kind, s), val, fmt="o", color=col, ms=3.5)
            ax.plot(range(len(slices)), [cell(df, m, kind, s)[val] for s in slices], color=col, lw=1.2,
                    label=lab if ax is axes[0] else None)
        ax.set_xticks(range(len(slices)), ticks, fontsize=8)
        ax.set_title(title, fontsize=10)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("recall of same-scene pairs")
    axes[3].set_ylabel("balanced accuracy")
    axes[0].legend(fontsize=7, frameon=False, loc="lower left")
    fig.suptitle("Accuracy by slice: recall falls with gap and length, collapses when color differs, wide against close-up is the lowest scale cell",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(out, dpi=170)
    plt.close(fig)


def fig_blackout(b: pd.DataFrame, q: pd.DataFrame, out: Path, extra: list[pd.DataFrame] = ()) -> None:
    """Balanced accuracy drop for each blackout mode and its moved-mask control, pretrained and retrained, `_fb` models."""
    runs = RUNS
    modes = ["person", "person_shift", "largest", "largest_shift", "keep", "keep_shift"]
    allb = pd.concat([b, q, *extra])
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
    for ax, pre, title in zip(axes, ["pre", "re"], ["pretrained model on altered frames", "model retrained on altered frames"]):
        w = 0.8 / len(runs)
        for i, (run, lab, col) in enumerate(runs):
            for j, mode in enumerate(modes):
                r = allb[(allb.run == run) & (allb.variant == f"{pre}_{mode}") & (allb.subset == "all")]
                if r.empty:  # Qwen was only run for person and person_shift
                    continue
                r = r.iloc[0]
                x = j + (i - (len(runs) - 1) / 2) * w
                ax.bar(x, r.drop_bal, w * 0.9, color=col, alpha=0.45 if mode.endswith("shift") else 1.0,
                       label=lab if j == 0 else None)
                ax.errorbar(x, r.drop_bal, yerr=[[r.drop_bal - r.drop_bal_lo], [r.drop_bal_hi - r.drop_bal]], color="k", lw=0.8, capsize=1.5)
        ax.set_xticks(range(len(modes)), [m.replace("_", "\n") for m in modes], fontsize=8)
        ax.set_title(title, fontsize=10)
        ax.axhline(0, color="k", lw=0.6)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("change in balanced accuracy")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, fontsize=8, frameon=False, loc="lower center", ncol=len(runs))  # outside the axes, bars reach the bottom
    fig.suptitle("Blackout: faded bars are the same mask moved elsewhere (area-matched control). After retraining, removing people costs less than the moved mask",
                 fontsize=9)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(out, dpi=170)
    plt.close(fig)


def fig_errors(rc: Path, out: Path) -> None:
    """Blind-recheck result: derived error categories, and errors against controls on the two measures."""
    d = pd.read_csv(rc / "derived_categories.csv")
    key = pd.read_csv(rc / "key_recheck.csv")
    # derived_categories.csv holds the errors only, controls come from labels + key
    lab = pd.read_csv(rc / "labels_recheck.csv").merge(key, on="item")
    ctrl, err = lab[lab.kind == "control"], lab[lab.kind == "error"]

    def disagree(g: pd.DataFrame) -> tuple[int, int]:
        a = g[g.scene != "cant_tell"]
        return int(((a.scene == "same") != (a.label == 1)).sum()), len(a)

    def noplace(g: pd.DataFrame) -> tuple[int, int]:
        return int((g.place == "no_place").sum()), len(g)

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.8), gridspec_kw={"width_ratios": [1.1, 1]})
    counts = d.derived.value_counts().reindex(ORDER, fill_value=0)
    a1.barh(range(len(ORDER)), counts.values, color="#0072B2")
    a1.set_yticks(range(len(ORDER)), [c.replace("_", " ") for c in ORDER])
    a1.invert_yaxis()
    for i, v in enumerate(counts.values):
        a1.text(v + 0.3, i, str(v), va="center", fontsize=9)
    a1.set_xlabel(f"errors of MLP Qwen 2B _fb (n={len(d)}), blind recheck")
    a1.set_title("Error categories, recheck", fontsize=10)
    measures = [("scene answer opposite\nto the label", disagree), ("no place in view", noplace)]
    for j, (name, fn) in enumerate(measures):
        for k, (g, col, lbl) in enumerate([(err, "#D55E00", "errors"), (ctrl, "#009E73", "correct controls")]):
            n_hit, n = fn(g)
            lo, hi = wilson(n_hit, n)
            x = j + (k - 0.5) * 0.35
            a2.bar(x, n_hit / n, 0.32, color=col, label=lbl if j == 0 else None)
            a2.errorbar(x, n_hit / n, yerr=[[n_hit / n - lo], [hi - n_hit / n]], color="k", lw=0.8, capsize=2)
            a2.text(x, hi + 0.02, f"{n_hit}/{n}", ha="center", fontsize=8)
    a2.set_xticks(range(len(measures)), [m for m, _ in measures])
    a2.set_ylim(0, 0.85)
    a2.set_ylabel("share (95% Wilson)")
    a2.legend(frameon=False, fontsize=8)
    a2.set_title("Errors sit where scene label and place come apart", fontsize=10)
    for ax in (a1, a2):
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out, dpi=170)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--eval-dir", type=Path, default=None, help="dir of eval_after_test.csv and eval_after_det_test.csv (default --results)")
    ap.add_argument("--blackout", type=Path, nargs="*", default=[], help="extra blackout csvs (task 14: blackout_v3.csv)")
    ap.add_argument("--qwen8b", type=Path, default=None, help="task 15: eval csv with qwen8b_fb rows (results/qwen8b/eval_test_ref8b.csv), added to the tier figure")
    ap.add_argument("--qwen8b-slices", type=Path, nargs=2, default=None, metavar=("MB_CSV", "DET_CSV"),
                    help="task 16: slice csvs with `qwen8b` rows (results/qwen8b/t16/eval_slices_{mb,det}_test.csv), added to the slice figure")
    ap.add_argument("--dino", default="dino", choices=list(ENCODER), help="DINO family of the eval and blackout csvs")
    a = ap.parse_args()
    if a.dino != "dino":
        use_dino(a.dino)
    a.out.mkdir(parents=True, exist_ok=True)
    r = a.results
    ed = a.eval_dir or r
    ev = pd.read_csv(ed / "eval_after_test.csv")
    det = pd.read_csv(ed / "eval_after_det_test.csv")
    tier_ev, tier_models = ev, MODELS
    if a.qwen8b:  # the 8B was run on the main tiers only, so it joins the tier figure and nothing else
        q = pd.read_csv(a.qwen8b)
        tier_ev = pd.concat([ev, q[q.model == "qwen8b_fb"].assign(model="qwen8b")])
        tier_models = [(k, n + (" 2B" if k == "qwen" else ""), c) for k, n, c in MODELS] + [("qwen8b", "MLP Qwen emb. 8B", "#000000")]
    fig_tier(tier_ev, a.out / "fig_tier.png", tier_models)
    slice_ev, slice_det, slice_models = ev, det, MODELS
    if a.qwen8b_slices:  # task 16: the 8B went through the slices, so it joins the slice and blackout figures
        pick = lambda f: pd.read_csv(f).query("model == 'qwen8b'")  # noqa: E731
        slice_ev, slice_det = pd.concat([ev, pick(a.qwen8b_slices[0])]), pd.concat([det, pick(a.qwen8b_slices[1])])
        slice_models = [(k, n + (" 2B" if k == "qwen" else ""), c) for k, n, c in MODELS] + [("qwen8b", "MLP Qwen emb. 8B", "#000000")]
        RUNS[:] = [(k, n + (" 2B" if k == "qwen_fb" else ""), c) for k, n, c in RUNS] + [("qwen8b_fb", "Qwen emb. 8B", "#000000")]
    fig_slices(slice_ev, slice_det, a.out / "fig_slices.png", slice_models)
    fig_blackout(pd.read_csv(r / "blackout_b.csv"), pd.read_csv(r / "blackout_q.csv"), a.out / "fig_blackout.png",
                 [pd.read_csv(f) for f in a.blackout])
    fig_errors(r / "error_analysis" / "recheck", a.out / "fig_errors.png")
    shutil.copy(r / "example_grid.png", a.out / "fig_examples.png")  # task 2 figure, kept next to the others
    print(f"wrote {sorted(p.name for p in a.out.glob('fig_*.png'))} to {a.out}")


if __name__ == "__main__":
    main()
