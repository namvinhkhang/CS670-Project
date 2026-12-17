#!/usr/bin/env python3
"""Shared pieces of the task 13 analyses (`scripts/further_*.py`): the model list, the pair table, val cutoffs, movie bootstrap.

Every further_* script takes `--root` (the project root) and reads the standard files below it, so paths are not hard-coded
in the analyses. Scores and cutoffs follow evaluate.py: a model is the mean logit of its seed files, the cutoff is max balanced
accuracy on VAL main pairs (`val_cutoff`), nothing is chosen on test.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path[:0] = [str(d) for d in Path(__file__).resolve().parents[1].iterdir() if d.is_dir()]  # python -I drops the script dir from sys.path
from evaluate import auc, bal_acc, load_model, val_cutoff  # noqa: E402

FAMILIES = ("dino", "clip", "dino_clip", "qwen", "place")
# The 17 models of the color-lure table (false_same_color.md) plus the histogram baseline, as evaluate.py specs relative to the root.
MODEL_SPECS = {"dino_cos": "results/preds_base_dino_cos.csv", "hist": "results/preds_base_hist.csv", "vlm": "results/preds_base_vlm.csv",
               **{f"{f}{v}": f"results/preds_{f}{v}_?.csv" for f in FAMILIES for v in ("", "_fb", "_fbc")},
               # cosine of the other families, written by make_baseline_preds.py --cos-families (task 13, A1 and A4)
               **{f"{f}_cos": f"results/task13/preds_base_{f}_cos.csv" for f in ("clip", "qwen", "place", "clip_full")}}
# models added after task 13; kept out of MODEL_SPECS so the scripts that loop over it (B3, D1) keep their outputs unless asked
EXTRA_SPECS = {"vlm4b": "results/preds_base_vlm4b.csv",
               # task 14: three keyframes per shot (MLP and cosine runs from task 11, VLM and histogram from task 14)
               "vlm4b_kf3": "results/task14/preds_base_vlm4b_kf3.csv", "hist_kf3": "results/task14/preds_base_hist.csv",
               "dino_cos_kf3": "results/task11/kf3/preds_base_dino_cos.csv", "clip_full_fb_kf3": "results/task14/preds_clip_full_kf3_fb_?.csv",
               **{f"{f}_fb_kf3": f"results/task11/preds_{f}_kf3_fb_?.csv" for f in ("dino", "dino_clip", "qwen")}}
CORE = ["dino_cos", "hist", "vlm", "dino", "dino_fb", "clip", "clip_fb", "dino_clip", "dino_clip_fb", "qwen", "qwen_fb"]
BOOT, SEED = 1000, 0


def load_pairs(root: Path, slices: bool = False) -> pd.DataFrame:
    """pairs.csv with hist_sim (and the detector-box slices if asked); pair_id is the row number."""
    d = pd.read_csv(root / "data/pairs.csv")
    h = pd.read_csv(root / "data/pair_hist.csv")
    assert (h.pair_id.to_numpy() == np.arange(len(d))).all(), "pair_hist.csv must follow pairs.csv row order"
    d["hist_sim"] = h.hist_sim.to_numpy()
    if slices:
        s = pd.read_csv(root / "data/pair_slices_det.csv")
        assert (s.pair_id.to_numpy() == np.arange(len(d))).all()
        d = pd.concat([d, s.drop(columns="pair_id")], axis=1)
    return d


def load_models(root: Path, names: list[str], n: int) -> dict[str, np.ndarray]:
    """Scores by pairs.csv row (NaN where a model did not score the pair)."""
    return {nm: load_model(f"{nm}={root / {**MODEL_SPECS, **EXTRA_SPECS}[nm]}", n)[1] for nm in names}


def cutoffs(models: dict[str, np.ndarray], d: pd.DataFrame) -> dict[str, float]:
    """Each model's cutoff from its VAL main pairs."""
    out = {}
    for nm, sc in models.items():
        v = ((d.split == "val") & (d.main == 1)).to_numpy() & ~np.isnan(sc)
        out[nm] = val_cutoff(sc[v], d.label.to_numpy()[v])
    return out


def movie_resamples(idx: np.ndarray, movie: np.ndarray, n_boot: int = BOOT, seed: int = SEED) -> list[np.ndarray]:
    """Row-index resamples that draw whole movies with replacement (one generator, so the draws differ)."""
    movies = np.unique(movie[idx])
    by = {m: idx[movie[idx] == m] for m in movies}
    rng = np.random.default_rng(seed)
    out = [np.concatenate([by[m] for m in rng.choice(movies, len(movies))]) for _ in range(n_boot)]
    assert n_boot < 2 or not np.array_equal(out[0], out[1]), "bootstrap resamples repeat"
    return out


def bal_auc(sc: np.ndarray, y: np.ndarray, cut: float) -> tuple[float, float]:
    """Balanced accuracy at the given cutoff and ROC-AUC, on the rows given (NaN scores dropped)."""
    ok = ~np.isnan(sc)
    return bal_acc(sc[ok], y[ok], cut), auc(sc[ok], y[ok])


def compare(a: np.ndarray, b: np.ndarray, cut_a: float, cut_b: float, y: np.ndarray, mask: np.ndarray,
            resamples: list[np.ndarray]) -> dict[str, float]:
    """Balanced accuracy and AUC of scores a and b on the same rows (mask, both scored), and a minus b with movie-bootstrap CIs."""
    m = mask & ~np.isnan(a) & ~np.isnan(b)

    def f(r: np.ndarray) -> np.ndarray:
        return np.array([*bal_auc(a[r], y[r], cut_a), *bal_auc(b[r], y[r], cut_b)])

    pt = f(np.flatnonzero(m))
    bs = np.array([f(r[m[r]]) for r in resamples])
    out = {"n": int(m.sum()), "a_bal": pt[0], "a_auc": pt[1], "b_bal": pt[2], "b_auc": pt[3]}
    for j, k in ((0, "bal"), (1, "auc")):
        out[f"d_{k}"] = pt[j] - pt[j + 2]
        out[f"d_{k}_lo"], out[f"d_{k}_hi"] = ci(bs[:, j] - bs[:, j + 2])
    return out


def readings(path: Path | None) -> list[str]:
    """Readings written after looking at the generated tables (quote their cells), inserted under the intro."""
    if path is None or not path.exists():
        return []
    return ["## Readings", "", path.read_text().strip(), ""]


def ci(vals: list[float] | np.ndarray) -> tuple[float, float]:
    v = np.asarray(vals, dtype=float)
    lo, hi = np.nanpercentile(v, [2.5, 97.5])
    return float(lo), float(hi)


def fmt(x: float, lo: float, hi: float, sign: bool = False) -> str:
    f = "{:+.3f}" if sign else "{:.3f}"
    return f"{f.format(x)} [{f.format(lo)}, {f.format(hi)}]"
