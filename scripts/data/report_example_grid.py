#!/usr/bin/env python3
"""Draw the report's Figure 1 (report/latex/figures/fig_examples_wide.png): the four example scenes of example_grid.py as a 2 x 2 block
that fills the page width, with Times-like text at the body size (10 pt at 1:1, so it matches the report text).

Usage:
  /home/jerry/miniconda3/envs/movienet/bin/python -I scripts/data/report_example_grid.py --ann annotation.v1/annotation --frames frames \
      --out report/latex/figures/fig_examples_wide.png

Same scenes as results/example_grid.png, but the returning-place row shows 2 + 2 shots (not 3 + 3) so every tile has the same size and
both rows span the full width. The script asserts that every shot lies in the scene it is labeled with and that the two returning-place
scenes carry the same place_tag, so a wrong pick fails loudly.
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

W = 6.875  # CVPR text width in inches: the figure is included at \textwidth, so font sizes are true
GAP, GUTTER, FONT = 0.06, 0.25, 10  # between tiles, between the two panels of a row, body text size (pt)
TILE_W = (W - GUTTER - 6 * GAP) / 8  # both rows hold 8 tiles (the gap slot counts as one) plus 6 tile gaps and one gutter
TILE_H = TILE_W * 240 / 397  # keyframes are about 397 x 240
LINE = 0.17  # height of one 10 pt text line
ROW_H = 2 * LINE + 0.04 + TILE_H + 0.03 + LINE  # two title lines, tiles, one caption line
ROW_GAP = 0.12
H = 2 * ROW_H + ROW_GAP

# (bold title, grey subtitle, movie, [(scene number, [shot ids])]); two groups in a panel mean two scenes with a gap slot between them
PANELS = [
    ("Easy: shots look alike", "tt0078788, scene 13, same scene", "tt0078788", [(13, [192, 193, 194, 195])]),
    ("Close-up and wide shot of one place", "tt0088944, scene 7, same scene", "tt0088944", [(7, [89, 90, 91, 92])]),
    ("A place that returns in a later scene", "tt0088247, scenes 14 and 34, different scenes", "tt0088247",
     [(14, [380, 381]), (34, [932, 933])]),
    ("Visually unrelated shots", "tt0047396, scene 1, same scene", "tt0047396", [(1, [1, 2, 3])]),
]
# slot index (0-7) of the first tile of each panel: row 1 holds panels 0 and 1 (4 + 4), row 2 panels 2 (2 + gap + 2) and 3 (3)
STARTS = [0, 4, 0, 5]


def check(ann_dir: Path) -> dict:
    """Return the scenes per movie; fail if a shot is outside its scene or the returning-place scenes differ in place_tag."""
    out = {}
    for _, _, movie, groups in PANELS:
        scenes = json.loads((ann_dir / f"{movie}.json").read_text())["scene"]
        for num, shots in groups:
            lo, hi = scenes[num]["shot"]
            assert all(lo <= s < hi for s in shots), f"{movie} scene {num} {scenes[num]['shot']} does not hold {shots}"
        if len(groups) == 2:
            tags = [scenes[num].get("place_tag") for num, _ in groups]
            assert tags[0] and tags[0] == tags[1], f"{movie} place tags differ: {tags}"
            out[movie] = groups[1][0] - groups[0][0] - 1  # scenes strictly between the two shown scenes
    return out


def slot_x(slot: int, row: int) -> float:
    """Left edge (inches) of a tile slot; the gutter sits after slot 3 in row 0 (4 + 4 tiles) and after slot 4 in row 1 (5 + 3)."""
    first_right = 4 if row == 0 else 5
    return slot * (TILE_W + GAP) + (GUTTER - GAP if slot >= first_right else 0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ann", required=True, type=Path)
    ap.add_argument("--frames", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()
    between = check(a.ann)

    plt.rcParams["font.family"] = ["Liberation Serif", "Nimbus Roman", "DejaVu Serif"]  # Times metrics, like the report body
    fig = plt.figure(figsize=(W, H))
    for i, ((title, sub, movie, groups), start) in enumerate(zip(PANELS, STARTS)):
        row_top = H - (i // 2) * (ROW_H + ROW_GAP)
        row = i // 2
        x0 = slot_x(start, row)
        fig.text(x0 / W, (row_top - LINE * 0.9) / H, title, fontsize=FONT, fontweight="bold", va="center")
        fig.text(x0 / W, (row_top - LINE * 1.9) / H, sub, fontsize=FONT, color="#555555", va="center")
        tile_top = row_top - 2 * LINE - 0.04
        slot = start
        for g, (num, shots) in enumerate(groups):
            if g == 1:  # gap slot between the two scenes of the returning-place panel
                fig.text((slot_x(slot, row) + TILE_W / 2) / W, (tile_top - TILE_H / 2) / H, f"{between[movie]} scenes\nlater",
                         fontsize=FONT, color="gray", ha="center", va="center")
                slot += 1
            for shot in shots:
                ax = fig.add_axes([slot_x(slot, row) / W, (tile_top - TILE_H) / H, TILE_W / W, TILE_H / H])
                ax.imshow(Image.open(a.frames / movie / f"shot_{shot:04d}_img_1.jpg").convert("RGB"))
                ax.axis("off")
                fig.text((slot_x(slot, row) + TILE_W / 2) / W, (tile_top - TILE_H - 0.03 - LINE / 2) / H, f"shot {shot}",
                         fontsize=FONT, ha="center", va="center")
                slot += 1
    a.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, dpi=300)
    print("wrote", a.out, f"({W:.3f} x {H:.2f} in, tile {TILE_W:.3f} in wide)")


if __name__ == "__main__":
    main()
