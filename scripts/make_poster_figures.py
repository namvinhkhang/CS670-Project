#!/usr/bin/env python3
"""Figures for the 36x24 in landscape poster, drawn at their print size so every font size is a true point size.

Usage:
  /home/jerry/miniconda3/envs/movienet/bin/python -I scripts/make_poster_figures.py --root . --out poster/figures

Every number comes from a CSV another script wrote (task14/v3/eval/, blackout_*.csv, task11/, human_check/), no model is run.
Headline encoder is DINOv3 (task 14); the hero chart shows every scorer on three keyframes per shot.
Fonts: Liberation Sans (Arial metrics), ticks 24 pt, labels 26 pt, in-figure text 22 to 28 pt (poster minimum for captions is 18 pt).
Colors: one Okabe-Ito color AND one hatch per kind of scorer, so the groups stay apart in grayscale and for colorblind readers.
Writes <name>.png (300 dpi) and <name>.pdf for each figure; the widths match the column widths in poster/README.md.
"""
import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))  # python -I drops the script dir from sys.path
from blackout import Blackout  # noqa: E402
from evaluate import load_model, val_cutoff  # noqa: E402
from make_figures import cell  # noqa: E402
from score_human_check import ANS  # noqa: E402
from score_recheck import wilson  # noqa: E402

plt.rcParams.update({"font.family": "Liberation Sans", "font.size": 24, "axes.titlesize": 28, "axes.labelsize": 26,
                     "xtick.labelsize": 24, "ytick.labelsize": 24, "legend.fontsize": 22, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.linewidth": 1.5, "xtick.major.width": 1.5, "ytick.major.width": 1.5,
                     "hatch.linewidth": 1.5, "savefig.dpi": 300, "text.color": "#1a1a1a", "axes.labelcolor": "#1a1a1a"})
INK = "#1a1a1a"
COL_W = 10.9  # inches, one poster column (README layout)
# kind -> (fill, hatch, legend label)
KIND = {"base": ("#BBBBBB", "..", "Untrained baseline"), "vlm": ("#CC79A7", "//", "Zero-shot VLM"),
        "mlp": ("#0072B2", "", "Learned MLP, frozen features"), "ens": ("#D55E00", "xx", "Ensemble (VLM 4B + 2 MLPs)")}
# (row label, kind, csv under results/, model key in that csv): all scorers on three keyframes per shot (task 14);
# CLIP is the full-frame run (the center crop understated it, task 11)
KF3 = "task14/v3/eval/eval_kf3_test.csv"
Q8 = "qwen8b/"  # task 15: the 8B (headline with DINOv3+CLIP) and the ensemble with the 8B in place of the 2B
HERO = [("Color histogram", "base", KF3, "hist_kf3"),
        ("DINOv3 cosine", "base", KF3, "dinov3_cos_kf3"),
        ("VLM 4B zero-shot", "vlm", KF3, "vlm4b_kf3"),
        ("MLP · CLIP", "mlp", KF3, "clip_full_fb_kf3"),
        ("MLP · Qwen-Emb 8B", "mlp", Q8 + "eval_kf3_test.csv", "qwen8b_fb_kf3"),
        ("MLP · DINOv3", "mlp", KF3, "dinov3_fb_kf3"),
        ("MLP · DINOv3+CLIP", "mlp", KF3, "dinov3_clip_fb_kf3"),
        ("Ensemble", "ens", Q8 + "eval_ens8b_kf3_test.csv", "ens3_8b")]
V3_IMG1 = "task14/v3/eval/eval_after_test_vs_vlm4b.csv"  # one keyframe (img_1), `_fb` MLPs, DINOv3, VLM 4B
TASK_PAIRS = [(136982, "Same scene"), (8401, "Different scene (the next one)")]  # val movies, picked by eye
FAIL_PAIRS = [(55530, "Missed: framing\nand color change"), (132064, "Missed: one scene,\ntwo places"),
              (147501, "Wrong 'same': next\nscene, same street")]  # test pairs every headline scorer gets wrong (VLM 4B, DINOv3, DINOv3+CLIP, Qwen `_fb`), picked by eye
BLACKOUT_PAIR = (136982, "b")
ASPECT = 240 / 397  # height / width of a 240p MovieNet keyframe


def save(fig: plt.Figure, out: Path, name: str) -> None:
    for ext in ("png", "pdf"):
        fig.savefig(out / f"{name}.{ext}", facecolor="white")
    plt.close(fig)


def frame(root: Path, pairs: pd.DataFrame, pid: int, side: str) -> Image.Image:
    return Image.open(root / "frames" / pairs.at[pid, f"path_{side}"]).convert("RGB")


def img_ax(fig: plt.Figure, img: Image.Image, x: float, y: float, w: float) -> plt.Axes:
    """Image cell at (x, y) inches from the bottom left, w wide and 240p-aspect tall; wider frames are centered inside it."""
    W, H = fig.get_size_inches()
    ax = fig.add_axes([x / W, y / H, w / W, w * ASPECT / H])
    ax.imshow(img)
    ax.set_axis_off()
    return ax


def fig_task(root: Path, pairs: pd.DataFrame, out: Path) -> None:
    w, gap, sep = 2.55, 0.1, 0.5  # frame width, gap inside a pair, gap between pairs (inches)
    fig = plt.figure(figsize=(COL_W, 2.1))
    for i, (pid, title) in enumerate(TASK_PAIRS):
        x0 = i * (2 * w + gap + sep)
        for j, side in enumerate("ab"):
            img_ax(fig, frame(root, pairs, pid, side), x0 + j * (w + gap), 0.02, w)
        fig.text((x0 + w + gap / 2) / COL_W, 0.98, title, ha="center", va="top", fontsize=26, fontweight="bold")
    save(fig, out, "p1_task")


def box(ax: plt.Axes, x: float, y: float, w: float, h: float, text: str, fill: str, size: int = 22) -> None:
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12", fc=fill, ec=INK, lw=2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size, linespacing=1.25)


def arrow(ax: plt.Axes, x0: float, x1: float, y: float) -> None:
    ax.annotate("", (x1, y), (x0, y), arrowprops={"arrowstyle": "-|>", "lw": 2.5, "color": INK, "mutation_scale": 28})


def fig_pipeline(root: Path, pairs: pd.DataFrame, out: Path) -> None:
    H = 3.8
    fig = plt.figure(figsize=(COL_W, H))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_axis_off()
    pid = TASK_PAIRS[0][0]
    for k, side in enumerate("ab"):  # the two input frames, stacked
        img = frame(root, pairs, pid, side)
        y = 2.55 - k * 0.95
        ax.imshow(img, extent=(0.4, 1.75, y, y + 1.35 * ASPECT))
        ax.text(0.2, y + 0.41, "AB"[k], ha="center", va="center", fontsize=26, fontweight="bold")
    ax.set_xlim(0, COL_W)
    ax.set_ylim(0, H)
    ym = 2.45  # main lane height
    arrow(ax, 1.78, 2.05, ym)
    box(ax, 2.05, 1.6, 2.05, 1.7, "Frozen\nencoder\nDINOv3\nCLIP · Qwen", "#DCEBF7")
    arrow(ax, 4.1, 4.45, ym)
    box(ax, 4.45, 1.6, 2.45, 1.7, "pair feature\nf(A) × f(B)\n|f(A) − f(B)|\n(order-free)", "#FFFFFF")
    arrow(ax, 6.9, 7.25, ym)
    box(ax, 7.25, 1.6, 1.55, 1.7, "MLP\n256 units\ndropout\n0.5", "#DCEBF7")
    arrow(ax, 8.8, 9.15, ym)
    box(ax, 9.15, 1.9, 1.7, 1.1, "P(same\nscene)", "#FCE3D3", 24)
    box(ax, 0.05, 0.05, 5.3, 1.3, "Baselines: cosine of f(A), f(B)\nor color-histogram similarity,\none cutoff fitted on val", "#EEEEEE", 21)
    box(ax, 5.55, 0.05, 5.3, 1.3, "Zero-shot VLM (Qwen3-VL 2B / 4B):\nboth frames + \"Same scene?\"\nscore = logit(Yes) − logit(No)", "#F5DDEB", 21)
    save(fig, out, "p2_pipeline")


def fig_results(res: Path, out: Path) -> pd.DataFrame:
    rows = []
    for label, kind, csv, key in HERO:
        r = cell(pd.read_csv(res / csv), key, "two", "all")
        assert r.n_pos == r.n_neg == 16634, (label, r.n_pos)  # every row on the same 33,268 test pairs
        rows.append({"label": label, "kind": kind, **r[["bal", "bal_lo", "bal_hi", "auc"]].to_dict()})
    t = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(COL_W, 6.0))
    y = np.arange(len(t))[::-1]
    for yi, r in zip(y, t.itertuples()):
        fill, hatch, _ = KIND[r.kind]
        ax.barh(yi, r.bal - 0.5, left=0.5, height=0.72, color=fill, hatch=hatch, edgecolor=INK, lw=1.5)
        ax.errorbar(r.bal, yi, xerr=[[r.bal - r.bal_lo], [r.bal_hi - r.bal]], color=INK, capsize=6, lw=2.2, capthick=2.2)
        ax.text(r.bal_hi + 0.004, yi, f"{r.bal:.3f}", va="center", fontsize=24, fontweight="bold" if r.kind == "ens" else "normal")
        ax.text(0.858, yi, f"{r.auc:.3f}", va="center", fontsize=22, color="#444444")
    ax.text(0.858, len(t) - 0.45, "AUC", va="bottom", fontsize=22, fontweight="bold", color="#444444")
    ax.set_yticks(y, t.label)
    ax.set_xlim(0.5, 0.9)
    ax.set_xticks(np.arange(0.5, 0.801, 0.05))
    ax.set_ylim(-0.6, len(t) - 0.3)
    ax.set_xlabel("Balanced accuracy, 3 keyframes, 95% CI")
    fig.subplots_adjust(left=0.31, right=0.99, top=0.95, bottom=0.13)
    save(fig, out, "p3_results")
    return t


def fig_blackout(root: Path, pairs: pd.DataFrame, res: Path, out: Path) -> pd.DataFrame:
    fig = plt.figure(figsize=(COL_W, 5.0))
    pid, side = BLACKOUT_PAIR
    img = frame(root, pairs, pid, side)
    movie, shot = pairs.at[pid, "movie"], int(pairs.at[pid, f"shot_{side}"])
    w = 2.9
    for k, (mode, title) in enumerate(((None, "Original"), ("person", "People blacked out"), ("person_shift", "Same mask moved"))):
        im = img if mode is None else Blackout(str(root / "data/boxes"), mode)(movie, shot, img)
        ax = img_ax(fig, im, 0.8 + k * (w + 0.3), 2.83, w)
        ax.set_title(title, fontsize=22, pad=5)
    # retrained `_fb` models, test main pairs: AUC lost against the unaltered frames
    src = [("DINOv3", res / "task14/v3/blackout_v3.csv", "dinov3_fb"), ("CLIP", res / "task11/blackout_b_clipfull.csv", "clip_full_fb"),
           ("DINOv3+CLIP", res / "task14/v3/blackout_v3.csv", "dinov3_clip_fb"), ("Qwen 2B", res / "blackout_q.csv", "qwen_fb"),
           ("Qwen 8B", res / "qwen8b/blackout_8b.csv", "qwen8b_fb")]
    rows = []
    for name, csv, run in src:
        b = pd.read_csv(csv)
        b = b[(b.run == run) & (b.subset == "all")].set_index("variant")
        for v in ("re_person", "re_person_shift"):
            rows.append({"model": name, "variant": v, "lost": -b.at[v, "drop_auc"], "lo": -b.at[v, "drop_auc_hi"], "hi": -b.at[v, "drop_auc_lo"]})
    t = pd.DataFrame(rows)
    ax = fig.add_axes([0.17, 0.17, 0.81, 0.34])
    x = np.arange(len(src))
    style = {"re_person": ("#0072B2", "", "People blacked out"), "re_person_shift": ("#E69F00", "//", "Same mask moved")}
    for k, (v, (fill, hatch, lab)) in enumerate(style.items()):
        s = t[t.variant == v]
        ax.bar(x + (k - 0.5) * 0.38, s.lost, 0.36, color=fill, hatch=hatch, edgecolor=INK, lw=1.5, label=lab,
               yerr=[s.lost - s.lo, s.hi - s.lost], capsize=5, error_kw={"lw": 2, "capthick": 2})
    ax.set_xticks(x, [n.replace("DINOv3+CLIP", "DINOv3\n+CLIP") for n, _, _ in src])
    ax.set_ylabel("AUC lost\n(retrained)")
    ax.set_ylim(0, 0.095)
    ax.set_yticks([0, 0.02, 0.04, 0.06, 0.08])
    ax.legend(loc="upper left", ncol=2, frameon=False, bbox_to_anchor=(0, 1.1))
    save(fig, out, "p4_blackout")
    return t


def fig_failures(res: Path, out: Path) -> None:
    ev = pd.read_csv(res / V3_IMG1)
    ev = pd.concat([ev, pd.read_csv(res / "qwen8b/t16/eval_slices_mb_test.csv").query("model == 'qwen8b'")])  # task 16: the 8B slices
    lines = [("DINOv3 cosine", ev, "dinov3_cos", "#777777", "s", ":"), ("VLM 4B zero-shot", ev, "vlm4b", "#CC79A7", "^", "--"),
             ("MLP · Qwen-Emb 2B", ev, "qwen", "#56B4E9", "o", "-."), ("MLP · Qwen-Emb 8B", ev, "qwen8b", "#009E73", "P", "-."),
             ("MLP · DINOv3+CLIP", ev, "dinov3_clip", "#0072B2", "D", "-")]
    panels = [("Shots between the two", ["gap_1-2", "gap_3-7", "gap_8-20", "gap_21+"], ["1–2", "3–7", "8–20", "21+"]),
              ("Color similarity", ["sim_lt0.3", "sim_0.3-0.5", "sim_0.5-0.7", "sim_ge0.7"], ["<.3", ".3–.5", ".5–.7", "≥.7"])]
    fig, axes = plt.subplots(1, 2, figsize=(COL_W, 3.9), sharey=True)
    for ax, (title, slices, ticks) in zip(axes, panels):
        x = np.arange(len(slices))
        for k, (lab, df, key, col, mk, ls) in enumerate(lines):
            r = pd.DataFrame([cell(df, key, "pos", s) for s in slices])
            ax.errorbar(x + (k - 2) * 0.06, r.recall, yerr=[r.recall - r.recall_lo, r.recall_hi - r.recall], color=col, marker=mk,
                        ls=ls, lw=3, ms=13, capsize=4, label=lab, mec=INK, mew=1)
        ax.set_xticks(x, ticks)
        ax.set_xlabel(title)
        ax.grid(axis="y", lw=0.8, alpha=0.4)
    axes[0].set_ylabel("Recall")  # on same-scene pairs, at each model's val cutoff
    axes[0].set_ylim(0.15, 1.0)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=3, frameon=False, fontsize=20, columnspacing=0.8, handlelength=1.8)
    fig.subplots_adjust(left=0.14, right=0.99, top=0.68, bottom=0.23, wspace=0.08)
    save(fig, out, "p5_failure_curves")


def fig_fail_examples(root: Path, pairs: pd.DataFrame, out: Path) -> None:
    w, H = 2.65, 4.1
    fig = plt.figure(figsize=(COL_W, H))
    for i, (pid, title) in enumerate(FAIL_PAIRS):
        x = i * (w + 1.0)
        for j, side in enumerate("ab"):
            img_ax(fig, frame(root, pairs, pid, side), x + 0.25, 0.05 + (1 - j) * 1.7, w)
        fig.text((x + 0.25 + w / 2) / COL_W, 0.995, title, ha="center", va="top", fontsize=24, fontweight="bold", linespacing=1.15)
    save(fig, out, "p6_failure_examples")


def fig_humans(root: Path, res: Path, out: Path) -> pd.DataFrame:
    """Accuracy on the test items both annotators answered (same items for people and models), Wilson 95% CIs."""
    hd = res / "human_check"
    key = pd.read_csv(hd / "key.csv").set_index("item")
    lab = {w: pd.read_csv(hd / f"labels_{w}.csv").set_index("item").answer.map(ANS) for w in "ab"}  # cant_tell -> NaN
    both = (lab["a"].notna() & lab["b"].notna()).to_numpy()
    d = pd.read_csv(root / "data/pairs.csv")
    yv, val = d.label.to_numpy(), ((d.split == "val") & (d.main == 1)).to_numpy()
    rows = [(f"Person {w.upper()}", "person", lab[w].to_numpy()) for w in "ab"]
    for name, kind, spec in (("MLP · Qwen-Emb 8B", "mlp", "results/qwen8b/preds_qwen8b_fb_?.csv"), ("MLP · DINOv3+CLIP", "mlp", "results/task14/preds_dinov3_clip_fb_?.csv"),
                             ("VLM 4B zero-shot", "vlm", "results/preds_base_vlm4b.csv")):  # the scorers on the poster
        sc = load_model(f"x={root / spec}", len(d))[1]
        m = val & ~np.isnan(sc)
        rows.append((name, kind, (sc[key.pair_id.to_numpy()] >= val_cutoff(sc[m], yv[m])).astype(float)))  # cutoff from val, never test
    t = []
    for name, kind, pred in rows:
        right = int((pred[both] == key.label.to_numpy()[both]).sum())
        lo, hi = wilson(right, int(both.sum()))
        t.append({"who": name, "kind": kind, "right": right, "n": int(both.sum()), "acc": right / both.sum(), "lo": lo, "hi": hi})
    t = pd.DataFrame(t)
    fig, ax = plt.subplots(figsize=(COL_W, 2.6))
    y = np.arange(len(t))[::-1]
    style = {**{k: v[:2] for k, v in KIND.items()}, "person": ("#F0E442", "\\\\")}
    for yi, r in zip(y, t.itertuples()):
        fill, hatch = style[r.kind]
        ax.barh(yi, r.acc - 0.5, left=0.5, height=0.7, color=fill, hatch=hatch, edgecolor=INK, lw=1.5)
        ax.errorbar(r.acc, yi, xerr=[[r.acc - r.lo], [r.hi - r.acc]], color=INK, capsize=5, lw=2, capthick=2)
        ax.text(r.hi + 0.006, yi, f"{r.acc:.2f}", va="center", fontsize=22)
    ax.set_yticks(y, t.who)
    ax.set_xlim(0.5, 0.95)
    ax.set_xlabel(f"Accuracy, {int(both.sum())} test pairs both people answered")
    fig.subplots_adjust(left=0.32, right=0.98, top=0.98, bottom=0.33)
    save(fig, out, "p7_humans")
    return t


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    res = a.root / "results"
    pairs = pd.read_csv(a.root / "data/pairs.csv")  # row index = pair_id
    assert (pairs.loc[[p for p, _ in TASK_PAIRS], "label"].to_numpy() == [1, 0]).all(), "task example labels changed"
    assert (pairs.loc[[p for p, _ in FAIL_PAIRS], "label"].to_numpy() == [1, 1, 0]).all(), "failure example labels changed"
    fig_task(a.root, pairs, a.out)
    fig_pipeline(a.root, pairs, a.out)
    print(fig_results(res, a.out).to_string(index=False))
    print(fig_blackout(a.root, pairs, res, a.out).to_string(index=False))
    fig_failures(res, a.out)
    fig_fail_examples(a.root, pairs, a.out)
    print(fig_humans(a.root, res, a.out).to_string(index=False))
    print(f"wrote {sorted(p.name for p in a.out.glob('*.png'))}")


if __name__ == "__main__":
    main()
