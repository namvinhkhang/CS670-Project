#!/usr/bin/env python3
"""Task 8 report: accuracy drop when people (or a same-size random region) are blacked out, with movie-bootstrap CIs.

Usage:
  python3 -I scripts/eval_blackout.py --pairs data/pairs.csv --slices data/pair_slices_det.csv --dir results/task8 \
      --out results/blackout.csv [--boot 1000 --seed 0]
  follow-up runs: --dir results/task8b --tag t8b --modes person person_shift largest largest_shift keep keep_shift \
      --controls person:person_shift largest:largest_shift keep:keep_shift --out results/blackout_b.csv

For every family and setting (names `<family>_<setting>_t8...` written by run_task8.sh) it compares five score sets on the same
test pairs, all 5-seed mean logits:
  orig            trained on original frames, scored on original frames (the reference)
  pre_person      the SAME trained model scored on person-blacked frames        (pretrained, no retraining)
  pre_random      the same model scored on random-region-blacked frames          (control)
  re_person       a model retrained on person-blacked frames, scored on them
  re_random       a model retrained on random-region-blacked frames              (control)
Rule as in evaluate.py: predict same scene when score >= cutoff, the cutoff maximizes balanced accuracy on VAL main pairs of the
SAME score set (nothing is picked on test). `bal_origcut` also applies the ORIGINAL model's val cutoff to the pretrained
variants, so a drop from a shifted score scale shows up separately from a drop in ranking (AUC).
Subsets (test, main pairs): all; `both` (both shots have a detected person, so both frames were altered); `one`; `none` (no frame
altered: the features are identical, so the pretrained scores must equal orig, a built-in check). A shot counts as altered when
the detector found a person at score >= 0.5 (pair_slices_det.csv has a share exactly then).
Columns: drop_* = variant minus orig on the same pairs (rows `pre_person_minus_random`, `re_person_minus_random`: person variant minus random variant), with 95% CIs from resampling the test MOVIES (same resamples for all).
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate import auc, bal_acc, load_model  # noqa: E402

DEFAULT_MODES, DEFAULT_CONTROLS = ["person", "random"], ["person:random"]


def variants(modes: list[str]) -> dict[str, str]:
    """variant name -> file name infix: orig, pre_<mode> (trained on orig, scored on the mode), re_<mode> (retrained on it)."""
    return {"orig": "", **{f"pre_{m}": f"_on_{m}" for m in modes}, **{f"re_{m}": f"_{m}" for m in modes}}


def val_cutoff(score: np.ndarray, d: pd.DataFrame) -> float:
    v = ((d.split == "val") & (d.main == 1)).to_numpy() & ~np.isnan(score)
    fpr, tpr, thr = roc_curve(d.label.to_numpy()[v], score[v])
    return float(thr[np.argmax(tpr - fpr)])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--slices", required=True)
    ap.add_argument("--dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="t8", help="run tag in the file names preds_<run>_<tag>[_on_<mode>|_<mode>]_<seed>.csv")
    ap.add_argument("--modes", nargs="+", default=DEFAULT_MODES, help="blackout modes present in the files")
    ap.add_argument("--controls", nargs="+", default=DEFAULT_CONTROLS, help="mode:control pairs for the minus rows")
    ap.add_argument("--tol", type=float, default=1e-3,
                    help="max |score change| allowed on unaltered pairs; Qwen bf16 embeddings move with batch composition (use 0.5)")
    a = ap.parse_args()
    variant_map = variants(a.modes)

    d = pd.read_csv(a.pairs)
    s = pd.read_csv(a.slices)
    n_altered = s.share_a.notna().astype(int) + s.share_b.notna().astype(int)
    subsets = {"all": np.ones(len(d), bool), "both": (n_altered == 2).to_numpy(), "one": (n_altered == 1).to_numpy(),
               "none": (n_altered == 0).to_numpy()}
    test = ((d.split == "test") & (d.main == 1)).to_numpy()
    y = d.label.to_numpy()
    movie = d.movie.to_numpy()
    movies = sorted(set(movie[test]))
    by_movie = {m: np.where(test & (movie == m))[0] for m in movies}
    rng = np.random.default_rng(a.seed)
    resamples = [np.concatenate([by_movie[m] for m in rng.choice(movies, len(movies))]) for _ in range(a.boot)]

    runs = sorted({p.name.split(f"_{a.tag}_")[0][len("preds_"):] for p in Path(a.dir).glob(f"preds_*_{a.tag}_?.csv")})
    rows = []
    for run in runs:  # e.g. dino_plain, dino_clip_fb
        sc = {v: load_model(f"{v}={a.dir}/preds_{run}_{a.tag}{suf}_?.csv", len(d))[1] for v, suf in variant_map.items()
              if sorted(Path(a.dir).glob(f"preds_{run}_{a.tag}{suf}_?.csv"))}
        if len(sc) < len(variant_map):
            print(f"{run}: only {sorted(sc)} so far, skipped")
            continue
        cut = {v: val_cutoff(x, d) for v, x in sc.items()}
        for sub, smask in subsets.items():
            m = test & smask
            if not m.any():
                continue
            if sub == "none":  # nothing was altered, so pretrained scores must match orig up to float noise
                for v in [v for v in sc if v.startswith("pre_")]:
                    assert np.nanmax(np.abs(sc[v][m] - sc["orig"][m])) < a.tol, f"{run} {v}: unaltered pairs changed"

            def stat(idx: np.ndarray, v: str) -> dict[str, float]:
                k = idx[smask[idx]]
                out = {"bal": bal_acc(sc[v][k], y[k], cut[v]), "auc": auc(sc[v][k], y[k])}
                if v.startswith("pre_"):
                    out["bal_origcut"] = bal_acc(sc[v][k], y[k], cut["orig"])
                return out

            point = {v: stat(np.where(m)[0], v) for v in sc}
            boots = [{v: stat(idx, v) for v in sc} for idx in resamples]
            for v in sc:
                row = {"run": run, "variant": v, "subset": sub, "n_pairs": int(m.sum()), "n_pos": int(y[m].sum())}
                for k, val in point[v].items():
                    row[k] = val
                    if v != "orig":
                        ref = "bal" if k == "bal_origcut" else k  # orig's own cutoff is the original cutoff
                        dv = np.array([b[v][k] - b["orig"][ref] for b in boots])
                        row[f"drop_{k}"] = val - point["orig"][ref]
                        row[f"drop_{k}_lo"], row[f"drop_{k}_hi"] = np.nanpercentile(dv, [2.5, 97.5])
                rows.append(row)
            for kind, ctl in ((k, c) for k in ("pre", "re") for c in a.controls):  # mode minus its control, same pairs and resamples
                mode, control = ctl.split(":")
                vp, vr = f"{kind}_{mode}", f"{kind}_{control}"
                row = {"run": run, "variant": f"{kind}_{mode}_minus_{control}", "subset": sub, "n_pairs": int(m.sum()), "n_pos": int(y[m].sum())}
                for k in ("bal", "auc"):
                    dv = np.array([b[vp][k] - b[vr][k] for b in boots])
                    row[f"drop_{k}"] = point[vp][k] - point[vr][k]
                    row[f"drop_{k}_lo"], row[f"drop_{k}_hi"] = np.nanpercentile(dv, [2.5, 97.5])
                rows.append(row)
        print(f"{run}: done", flush=True)
    pd.DataFrame(rows).to_csv(a.out, index=False, float_format="%.4f")
    print(f"wrote {a.out} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
