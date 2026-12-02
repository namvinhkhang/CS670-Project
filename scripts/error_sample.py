#!/usr/bin/env python3
"""Sample wrong test predictions of one model and render contact sheets for reading them by eye (task 10).

Usage:
  /home/jerry/miniconda3/envs/movienet/bin/python -I scripts/error_sample.py --pairs data/pairs.csv --frames frames \
      --slices data/pair_slices_det.csv --model "results/preds_qwen_fb_?.csv" --out-dir results/error_analysis [--n 50 --per-movie 3 --seed 0]

Model = mean logit over the seed files, cutoff = max balanced accuracy on VAL main pairs (the evaluate.py rule).
Errors are test main pairs predicted wrong; the sample is random (fixed seed), at most per-movie per movie so one film cannot
dominate. Writes sample.csv (item, pair_id, tier, label, score, cutoff, gap, scene length, paths) and sheet_<k>.jpg, 8 items each.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from sklearn.metrics import roc_curve

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate import load_model  # noqa: E402

PER_SHEET, COLS = 8, 2


def sample_errors(d: pd.DataFrame, score: np.ndarray, cut: float, n: int, per_movie: int, seed: int) -> pd.DataFrame:
    """Random n wrong test main pairs, at most per_movie per movie."""
    err = d[(d.split == "test") & (d.main == 1) & ((score >= cut) != (d.label == 1).to_numpy())].copy()
    err["score"] = score[err.index]
    err["pair_id"] = err.index  # pairs.csv has no id column, the row number is the pair id
    err = err.sample(frac=1, random_state=seed)  # shuffle, then cap per movie in shuffled order
    err = err[err.groupby("movie").cumcount() < per_movie].head(n).reset_index(drop=True)
    err.insert(0, "item", np.arange(1, len(err) + 1))
    return err


def render(row: pd.Series, frames: Path) -> Image.Image:
    """One item: both frames side by side with a header (item, tier, truth, score)."""
    ims = [Image.open(frames / p).convert("RGB") for p in (row.path_a, row.path_b)]
    w, h = ims[0].width, ims[0].height
    canvas = Image.new("RGB", (2 * w + 6, h + 18), "white")
    for k, im in enumerate(ims):
        canvas.paste(im.resize((w, h)), (k * (w + 6), 18))
    truth = "SAME scene" if row.label == 1 else "DIFFERENT"
    ImageDraw.Draw(canvas).text((4, 3), f"#{row.item}  {row.tier}  truth={truth}  pred={'same' if row.label == 0 else 'different'}  "
                                f"score={row.score:+.2f}", fill="black")
    return canvas


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--frames", required=True)
    ap.add_argument("--slices", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--per-movie", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    d = pd.read_csv(a.pairs)
    _, sc = load_model(f"m={a.model}", len(d))
    v = ((d.split == "val") & (d.main == 1)).to_numpy() & ~np.isnan(sc)
    fpr, tpr, thr = roc_curve(d.label[v], sc[v])
    cut = float(thr[np.argmax(tpr - fpr)])

    s = sample_errors(d, sc, cut, a.n, a.per_movie, a.seed)
    sl = pd.read_csv(a.slices).set_index("pair_id")
    s = s.join(sl[["gap_shots", "scene_len_a", "scene_len_b", "share_a", "share_b", "people_a", "people_b"]], on="pair_id")
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    print(f"cutoff {cut:.3f}; sampled {len(s)} errors "
          f"({int((s.label == 1).sum())} missed same-scene, {int((s.label == 0).sum())} false same: {dict(s.tier.value_counts())})")
    s.to_csv(out / "sample.csv", index=False)
    frames = Path(a.frames)
    for k in range(0, len(s), PER_SHEET):
        tiles = [render(r, frames) for r in s.iloc[k:k + PER_SHEET].itertuples()]
        w, h = tiles[0].size
        rows = -(-len(tiles) // COLS)
        sheet = Image.new("RGB", (COLS * (w + 10), rows * (h + 8)), "white")
        for j, t in enumerate(tiles):
            sheet.paste(t, ((j % COLS) * (w + 10), (j // COLS) * (h + 8)))
        sheet.save(out / f"sheet_{k // PER_SHEET + 1}.jpg", quality=88)


if __name__ == "__main__":
    main()
