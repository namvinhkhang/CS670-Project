#!/usr/bin/env python3
"""Task 6 check: verify the saved predictions of train_pair_mlp.py, summarize all models, draw the overfitting curves.

Usage:
  python3 -I scripts/models/check_task6.py --pairs data/pairs.csv --results-dir results \
      --models dino clip dino_clip qwen place --seeds 0 1 2 3 4 \
      --out-csv results/task6_summary.csv --fig results/curves_overfit.png

Checks per run (asserts, so a bad file stops the script): pair_ids are unique and in range, their count equals the json,
val and test ROC-AUC recomputed from the saved scores equal the logged curve values at the chosen epoch, the chosen epoch
is the argmax of the val curve, and the train/val/test pair counts match across seeds.
Test numbers are shown for the overfitting check and reporting only, no choice is made from them.
"""
import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# validated categorical slots 1 to 3 (dataviz palette, light mode); test is also dashed so color is not the only cue
COLORS = {"train": "#257de0", "val": "#f47230", "test": "#00b894"}
STYLES = {"train": "-", "val": "-", "test": "--"}


def load_scores(path: Path, n_pairs: int, expected: int) -> np.ndarray:
    """Scores laid out by pairs.csv row number (NaN where the model had no features), with sanity checks."""
    p = pd.read_csv(path)
    assert p.pair_id.is_unique and p.pair_id.between(0, n_pairs - 1).all(), f"{path}: bad pair_id"
    assert len(p) == expected, f"{path}: {len(p)} rows, json says {expected}"
    s = np.full(n_pairs, np.nan)
    s[p.pair_id.to_numpy()] = p.score.to_numpy()
    return s


def check_run(pairs: pd.DataFrame, rdir: Path, name: str, seed: int) -> dict:
    info = json.loads((rdir / f"preds_{name}_{seed}.json").read_text())
    s = load_scores(rdir / f"preds_{name}_{seed}.csv", len(pairs), info["pairs_scored"])
    curves = pd.read_csv(rdir / f"curves_{name}_{seed}.csv")
    ep = info["best_epoch"]
    val_curve = curves[curves.split == "val"].set_index("epoch").auc
    assert val_curve.idxmax() == ep, f"{name} seed {seed}: epoch {ep} is not the val argmax"
    out = {"model": name, "seed": seed, "best_epoch": ep}
    for sp in ("train", "val", "test"):
        m = ((pairs.main == 1) & (pairs.split == sp) & ~np.isnan(s)).to_numpy()
        auc = roc_auc_score(pairs.label[m], s[m])
        logged = curves[(curves.split == sp) & (curves.epoch == ep)].auc.item()
        # the preds are the best-epoch model, so they must reproduce the logged curve value at that epoch
        assert abs(auc - logged) < 2e-4, f"{name} seed {seed} {sp}: preds {auc:.5f} vs curve {logged:.5f}"
        out[f"{sp}_auc"] = auc
        out[f"{sp}_acc0"] = curves[(curves.split == sp) & (curves.epoch == ep)].acc.item()
        out[f"n_{sp}"] = int(m.sum())
    assert abs(out["val_auc"] - info["best_val_auc"]) < 1.5e-4, f"{name} seed {seed}: json val auc differs"
    return {**out, "_scores": s}


def plot_curves(rdir: Path, models: list[str], seeds: list[int], fig_path: Path) -> None:
    fig, axes = plt.subplots(1, len(models), figsize=(3.2 * len(models), 3.4), sharey=True)
    for ax, name in zip(np.atleast_1d(axes), models):
        cur = pd.concat([pd.read_csv(rdir / f"curves_{name}_{s}.csv") for s in seeds])
        mean = cur.groupby(["split", "epoch"]).auc.mean().unstack(0)  # mean over seeds
        for sp in ("train", "val", "test"):
            ax.plot(mean.index, mean[sp], color=COLORS[sp], ls=STYLES[sp], lw=1.8, label=sp)
        ax.set_title(name, fontsize=10)
        ax.set_xlabel("epoch")
        ax.grid(alpha=0.2, lw=0.6)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    np.atleast_1d(axes)[0].set_ylabel("ROC-AUC (mean of seeds)")
    np.atleast_1d(axes)[0].legend(frameon=False, fontsize=8, loc="center right")
    fig.suptitle("Overfitting check: train vs val vs test AUC per epoch (epoch chosen on val only)", fontsize=10)
    fig.tight_layout()
    fig.savefig(fig_path, dpi=150)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--results-dir", required=True, type=Path)
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--seeds", nargs="+", type=int, required=True)
    ap.add_argument("--out-csv", required=True, type=Path)
    ap.add_argument("--fig", required=True, type=Path)
    a = ap.parse_args()
    pairs = pd.read_csv(a.pairs)

    rows = []
    for name in a.models:
        runs = [check_run(pairs, a.results_dir, name, s) for s in a.seeds]
        counts = {(r["n_train"], r["n_val"], r["n_test"]) for r in runs}
        assert len(counts) == 1, f"{name}: pair counts differ across seeds {counts}"
        # seed-averaged ensemble: mean logit over seeds, scored on the same test pairs
        ens = np.mean([r["_scores"] for r in runs], axis=0)
        m = ((pairs.main == 1) & (pairs.split == "test") & ~np.isnan(ens)).to_numpy()
        df = pd.DataFrame([{k: v for k, v in r.items() if k != "_scores"} for r in runs])
        n_tr, n_va, n_te = counts.pop()
        rows.append({"model": name, "seeds": len(runs), "n_train": n_tr, "n_val": n_va, "n_test": n_te,
                     "best_epoch_mean": df.best_epoch.mean(),
                     "train_auc": df.train_auc.mean(), "val_auc": df.val_auc.mean(),
                     "test_auc_mean": df.test_auc.mean(), "test_auc_sd": df.test_auc.std(),
                     "test_auc_ensemble": roc_auc_score(pairs.label[m], ens[m]),
                     "test_acc_at_logit0": df.test_acc0.mean(), "train_minus_val_auc": df.train_auc.mean() - df.val_auc.mean()})
    out = pd.DataFrame(rows)
    out.to_csv(a.out_csv, index=False, float_format="%.4f")
    print(out.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    plot_curves(a.results_dir, a.models, a.seeds, a.fig)
    print("ALL CHECKS PASSED, wrote", a.out_csv, a.fig)


if __name__ == "__main__":
    main()
