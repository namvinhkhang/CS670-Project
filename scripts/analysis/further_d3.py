#!/usr/bin/env python3
"""Task 13 D3: which region type carries the same-scene signal? Black out people, structure, nature or objects (SegFormer ADE20K regions).

Usage:
  /home/jerry/miniconda3/envs/movienet/bin/python -I scripts/analysis/further_d3.py --root . --out results/further_d3.md \
      [--readings results/further_d3_readings.md]

Inputs from `scripts/pipelines/run_further_analysis.sh seg d3x d3`: region maps data/regions/<movie>.npz (segment_regions.py) and DINO `_fb` scores in
results/task13: `preds_dino_fb_d3_?` (trained and scored on original frames), `preds_dino_fb_d3_on_seg_<c>_?` (the same model scored on
frames of condition c, pretrained) and `preds_dino_fb_d3_seg_<c>_?` (retrained on condition c). Conditions per group g: `seg_g` (g blacked
out) and `seg_g_shift` (the same mask moved by a seeded wrap-around offset, exactly the same pixel count, the area-matched control).
Per group, test main pairs, 5-seed mean logits, each score set at its own val cutoff: g minus orig, shift minus orig and g minus shift
(balanced accuracy and AUC on identical pairs, 95% CI from 1,000 movie resamples), on all pairs and on pairs where g is present on both
shots (both frames altered). g minus shift below 0 means g's pixels carry more of the signal than the same area elsewhere in the frame.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path[:0] = [str(d) for d in Path(__file__).resolve().parents[1].iterdir() if d.is_dir()]  # python -I drops the script dir from sys.path
from evaluate import load_model, md, val_cutoff  # noqa: E402
from further_common import compare, fmt, load_pairs, movie_resamples, readings  # noqa: E402

GROUPS = ["person", "structure", "nature", "objects"]  # codes 0..3 in the region maps


def shot_shares(regions: Path, movies: list[str]) -> dict[tuple[str, int], np.ndarray]:
    """(movie, shot) -> share of the frame covered by each group (4 floats)."""
    out = {}
    for m in movies:
        z = np.load(regions / f"{m}.npz")
        g = z["groups"]
        shares = np.stack([(g == k).mean(axis=(1, 2)) for k in range(len(GROUPS))], 1)
        out.update({(m, int(s)): sh for s, sh in zip(z["shots"], shares)})
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--readings", type=Path, default=None)
    ap.add_argument("--preds", default="results/task13/preds_dino_fb_d3", help="prefix of the D3 prediction files (task 14: other families)")
    ap.add_argument("--label", default="DINO `_fb`", help="model name used in the report text")
    a = ap.parse_args()

    d = load_pairs(a.root)
    y = d.label.to_numpy()
    main_ = (d.main == 1).to_numpy()
    val, test = main_ & (d.split == "val").to_numpy(), main_ & (d.split == "test").to_numpy()
    res = movie_resamples(np.flatnonzero(test), d.movie.to_numpy())
    t = d[test]
    shares = shot_shares(a.root / "data/regions", sorted(set(t.movie)))
    key = lambda p: (p.split("/")[0], int(p.split("/")[1][5:9]))  # noqa: E731  (movie, shot) from the frame path
    sa = np.full((len(d), len(GROUPS)), np.nan)
    sb = np.full((len(d), len(GROUPS)), np.nan)
    sa[test] = np.stack([shares[key(p)] for p in t.path_a])
    sb[test] = np.stack([shares[key(p)] for p in t.path_b])

    pre = a.root / a.preds
    sc = {"orig": load_model(f"x={pre}_?.csv", len(d))[1]}
    for g in GROUPS:
        for c in (f"seg_{g}", f"seg_{g}_shift"):
            sc[f"pre_{c}"] = load_model(f"x={pre}_on_{c}_?.csv", len(d))[1]
            sc[f"re_{c}"] = load_model(f"x={pre}_{c}_?.csv", len(d))[1]
    cut = {k: val_cutoff(v[val], y[val]) for k, v in sc.items()}

    area_rows, rows = [], []
    test_shots = pd.concat([t.path_a, t.path_b]).drop_duplicates()
    for k, g in enumerate(GROUPS):
        sh = np.array([shares[key(p)][k] for p in test_shots])
        both = test & (sa[:, k] > 0) & (sb[:, k] > 0)
        area_rows.append({"group": g, "mean share of a test frame": f"{sh.mean():.3f}", "frames with the group": f"{(sh > 0).mean():.3f}",
                          "mean share where present": f"{sh[sh > 0].mean():.3f}", "test pairs with it on both shots": f"{both.sum() / test.sum():.3f}"})
        for kind in ("pre", "re"):
            for sub, m in (("all", test), ("both", both)):
                for lab, x, ref in ((f"{g} minus orig", f"{kind}_seg_{g}", "orig"), ("shift minus orig", f"{kind}_seg_{g}_shift", "orig"),
                                    (f"{g} minus shift", f"{kind}_seg_{g}", f"{kind}_seg_{g}_shift")):
                    r = compare(sc[x], sc[ref], cut[x], cut[ref], y, m, res)
                    rows.append({"group": g, "model": "pretrained" if kind == "pre" else "retrained", "pairs": sub, "contrast": lab, **r})
        print(f"{g}: share {sh.mean():.3f}; minus shift: " + ", ".join(
            f"{r['model']} {r['pairs']} {r['d_bal']:+.3f}" for r in rows[-12:] if "minus shift" in r["contrast"]))
    tab = pd.DataFrame(rows)
    tab.to_csv(a.out.with_suffix(".csv"), index=False, float_format="%.4f")

    show = pd.DataFrame({"n": tab.n, "bal": tab.a_bal.map("{:.3f}".format), "reference bal": tab.b_bal.map("{:.3f}".format),
                         "diff bal": [fmt(x, lo, hi, True) for x, lo, hi in zip(tab.d_bal, tab.d_bal_lo, tab.d_bal_hi)],
                         "diff AUC": [fmt(x, lo, hi, True) for x, lo, hi in zip(tab.d_auc, tab.d_auc_lo, tab.d_auc_hi)]})
    show.index = [f"{m}, {p}, {c}" for m, p, c in zip(tab.model, tab.pairs, tab.contrast)]
    show.index.name = "model, pairs, contrast"
    lines = [f"# D3: which region type carries the same-scene signal? ({a.label}, test main pairs, 64 movies)", "",
             "Planned in advance (tasks.md 13 D3, run at the user's request on 2026-12-03 although D1 and D2 were conclusive). Regions: SegFormer-B2 "
             "trained on ADE20K, groups person, structure (walls, floors, buildings, doors, windows, stairs, ...), nature (sky, trees, water, ...), "
             "objects (all other classes), fixed before any result (`segment_regions.py`). `g` = the group blacked out, `shift` = the same mask moved "
             f"(same pixel count). Pretrained = the {a.label} MLP trained on original frames, scored on masked frames; retrained = trained on masked "
             "frames. Each score set at its own val cutoff; differences on identical test pairs, 95% CI from 1,000 movie resamples. `both` = pairs "
             "with the group present on both shots.", ""]
    lines += readings(a.readings)
    lines += ["## Region area on test frames", "", md(pd.DataFrame(area_rows).set_index("group")), ""]
    for g in GROUPS:
        lines += [f"## {g}", "", md(show[tab.group.to_numpy() == g]), ""]
    a.out.write_text("\n".join(lines))
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
