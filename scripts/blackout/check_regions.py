#!/usr/bin/env python3
"""Task 13 D3 check: are the SegFormer region maps (segment_regions.py) good enough to read D3? MovieNet has no segmentation labels, so:

  1. person group against person boxes: Faster R-CNN v2 boxes (data/boxes/, score >= 0.5) and MovieNet img_1 cast boxes, on the shots of
     the test main pairs, all on the 120x200 region grid. Pixel precision = share of SegFormer person pixels inside a box (chance = what
     randomly placed pixels would get, i.e. the box share of the frame); box coverage = share of box pixels called person (boxes include
     background, so well below 1 is expected); shot-level agreement (person pixels >= `--min-share` of the frame vs a box present);
     per box, the share covered by person pixels (a box with < 0.1 covered counts as missed).
  2. structure, nature and objects have no reference anywhere: a contact sheet of `--n-sheet` random test shots (frame | colored overlay)
     is written for a by-eye check; the counts from looking go into the readings file.

Usage:
  /home/jerry/miniconda3/envs/movienet/bin/python -I scripts/blackout/check_regions.py --root . --out results/region_check.md \
      [--readings results/region_check_readings.md]
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

sys.path[:0] = [str(d) for d in Path(__file__).resolve().parents[1].iterdir() if d.is_dir()]  # python -I drops the script dir from sys.path
from compare_boxes import load_detector, movienet_boxes  # noqa: E402
from evaluate import md  # noqa: E402
from further_common import readings  # noqa: E402

H, W = 120, 200  # region grid of segment_regions.py
GROUPS = ["person", "structure", "nature", "objects"]
COLORS = np.array([[213, 94, 0], [0, 114, 178], [0, 158, 115], [240, 228, 66]], dtype=np.float32)  # Okabe-Ito, one per group


def union(boxes: np.ndarray) -> np.ndarray:
    """Boolean [H, W] union of boxes given as frame fractions x1, y1, x2, y2 (cells touched by a box count)."""
    m = np.zeros((H, W), bool)
    for x1, y1, x2, y2 in boxes[:, :4]:
        m[int(np.floor(y1 * H)):int(np.ceil(y2 * H)), int(np.floor(x1 * W)):int(np.ceil(x2 * W))] = True
    return m


def box_stats(person: np.ndarray, boxes: np.ndarray) -> list[float]:
    """Share of each box covered by person pixels."""
    return [float(person[union(b[None])].mean()) for b in boxes]


def compare(shots: list[tuple[str, int]], maps: dict, boxes: dict, min_share: float, negatives: bool) -> dict:
    """Pooled agreement of the person group with one box source; `negatives` = a shot without boxes means no person (detector only)."""
    inter = n_p = n_d = chance = 0.0
    hit, miss_box, false_pos, n_box_shots, n_empty, covers = 0, 0, 0, 0, 0, []
    for key in shots:
        p = maps[key] == 0
        b = boxes.get(key)
        if b is None or len(b) == 0:
            if negatives:
                n_empty += 1
                false_pos += p.mean() >= min_share
            continue
        d = union(b)
        n_box_shots += 1
        inter, n_p, n_d = inter + (p & d).sum(), n_p + p.sum(), n_d + d.sum()
        chance += p.sum() * d.mean()  # expected overlap if the person pixels were placed at random
        hit += p.mean() >= min_share
        cov = box_stats(p, b)
        covers += cov
        miss_box += any(c < 0.1 for c in cov)
    covers = np.array(covers)
    out = {"shots with boxes": n_box_shots, "pixel precision": inter / n_p, "precision by chance": chance / n_p,
           "box coverage": inter / n_d, "shots with person pixels": hit / n_box_shots, "boxes": len(covers),
           "median box covered": float(np.median(covers)), "boxes missed (< 0.1 covered)": float((covers < 0.1).mean())}
    if negatives:
        out |= {"shots without boxes": n_empty, "of those with person pixels": false_pos / max(n_empty, 1)}
    return out


def sheet(shots: list[tuple[str, int]], maps: dict, frames: Path, out: Path, cols: int = 4) -> None:
    """Numbered grid of (frame | group overlay) for the by-eye check."""
    cw, ch = 300, 182
    rows = -(-len(shots) // cols)
    canvas = Image.new("RGB", (cols * (2 * cw + 20), rows * (ch + 22)), "white")
    draw = ImageDraw.Draw(canvas)
    for i, (m, s) in enumerate(shots):
        img = Image.open(frames / m / f"shot_{s:04d}_img_1.jpg").convert("RGB").resize((cw, ch))
        g = np.asarray(Image.fromarray(maps[(m, s)]).resize((cw, ch), Image.NEAREST))
        over = (0.45 * np.asarray(img, np.float32) + 0.55 * COLORS[g]).astype(np.uint8)
        x, y = (i % cols) * (2 * cw + 20), (i // cols) * (ch + 22)
        canvas.paste(img, (x, y + 20))
        canvas.paste(Image.fromarray(over), (x + cw, y + 20))
        draw.text((x + 2, y + 4), f"{i + 1}  {m} shot {s}", fill="black")
    out.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out, quality=90)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--readings", type=Path, default=None)
    ap.add_argument("--min-share", type=float, default=0.005, help="person pixels needed to call a shot 'person' (share of the frame)")
    ap.add_argument("--n-sheet", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    assert union(np.array([[0.0, 0.0, 0.5, 0.5]])).sum() == 60 * 100  # quarter of the grid
    d = pd.read_csv(a.root / "data/pairs.csv")
    t = d[(d.split == "test") & (d.main == 1)]
    paths = sorted(set(t.path_a) | set(t.path_b))
    shots = [(p.split("/")[0], int(p.split("_")[1])) for p in paths]
    maps, det, mn = {}, {}, {}
    for m in sorted({k[0] for k in shots}):
        z = np.load(a.root / "data/regions" / f"{m}.npz")
        maps |= {(m, int(s)): g for s, g in zip(z["shots"], z["groups"])}
        det |= {(m, s): b[b[:, 4] >= 0.5] for s, b in load_detector(a.root / "data/boxes", m).items()}
        if (a.root / "annotation.v1/annotation" / f"{m}.json").exists():
            mn |= {(m, s): b for s, b in movienet_boxes(a.root / "annotation.v1/annotation", m).items()}
    res = {"detector (score >= 0.5)": compare(shots, maps, det, a.min_share, True),
           "MovieNet img_1 boxes": compare(shots, maps, mn, a.min_share, False)}
    tab = pd.DataFrame(res)
    tab.index.name = "measure"
    tab.reset_index().to_csv(a.out.with_suffix(".csv"), index=False, float_format="%.4f")
    rng = np.random.default_rng(a.seed)
    pick = [shots[i] for i in sorted(rng.choice(len(shots), a.n_sheet, replace=False))]
    sheet_path = a.out.parent / "region_check" / "sheet.jpg"
    sheet(pick, maps, a.root / "frames", sheet_path)
    fmt = lambda v: f"{v:,.0f}" if float(v).is_integer() and v > 1 else f"{v:.3f}"  # noqa: E731
    shown = pd.DataFrame({c: [fmt(res[c][k]) if k in res[c] else "" for k in res[next(iter(res))]] for c in res},
                         index=pd.Index(list(res[next(iter(res))]), name="measure"))
    lines = ["# D3 check: SegFormer region maps against person boxes (test main-pair shots)", "",
             f"{len(shots):,} test shots, 120x200 region grid, person group = ADE20K `person`. A shot counts as showing a person when person pixels "
             f"cover at least {a.min_share} of the frame. Precision by chance = the overlap randomly placed person pixels would get. MovieNet boxes "
             "exist only for some shots and their absence does not mean no person, so that column has no negatives. Structure, nature and objects "
             f"have no reference: by-eye sheet of {a.n_sheet} random shots (seed {a.seed}) in `{sheet_path.relative_to(a.out.parent)}` "
             "(left frame, right overlay: person vermilion, structure blue, nature green, objects yellow).", ""]
    lines += readings(a.readings)
    lines += ["## Person group against boxes", "", md(shown), ""]
    a.out.write_text("\n".join(lines))
    print(tab.to_string(float_format=lambda v: f"{v:.3f}"))
    print(f"wrote {a.out}, {sheet_path}")


if __name__ == "__main__":
    main()
