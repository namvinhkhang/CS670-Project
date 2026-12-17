#!/usr/bin/env python3
"""Draw results/example_grid.png: four hand-picked scenes that show what the same-scene task looks like.

Usage:
  python3 -I scripts/data/example_grid.py --ann annotation.v1/annotation --frames frames --out results/example_grid.png

The scenes were picked by eye from candidate lists (see results/NOTES.md). Scene numbers are 0-based positions in the
annotation's `scene` list. The script asserts that every shot lies in the scene it is labeled with and that the
returning-place scenes carry the same place_tag, so a wrong pick fails loudly.
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

# (row title, movie, [(scene number, [shot ids]), ...]). Two groups in one row means two scenes, shown side by side.
ROWS = [
    ("Easy: shots of one scene look alike (same scene, label 1)", "tt0078788", [(13, [192, 193, 194, 195])]),
    ("Close-up and wide shot of one place (same scene, label 1)", "tt0088944", [(7, [89, 90, 91, 92])]),
    ("A place that returns in a later scene (different scenes, label 0, tag 'police station (inside)')",
     "tt0088247", [(14, [380, 381, 382]), (34, [932, 933, 934])]),
    ("Visually unrelated shots in one scene (same scene, label 1)", "tt0047396", [(1, [1, 2, 3])]),
]
N_COLS = 7  # equal-width columns: 4 shots in a row, or 3 + gap + 3 for the two-scene row


def check_rows(ann_dir: Path) -> None:
    """Fail if a shot is outside its scene or the returning-place scenes do not share a place_tag."""
    for _, movie, groups in ROWS:
        scenes = json.loads((ann_dir / f"{movie}.json").read_text())["scene"]
        for num, shots in groups:
            lo, hi = scenes[num]["shot"]
            assert all(lo <= s < hi for s in shots), f"{movie} scene {num} {scenes[num]['shot']} does not hold {shots}"
        if len(groups) == 2:
            tags = [scenes[num].get("place_tag") for num, _ in groups]
            assert tags[0] and tags[0] == tags[1], f"{movie} place tags differ: {tags}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ann", required=True, type=Path)
    ap.add_argument("--frames", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()
    check_rows(a.ann)

    fig, axes = plt.subplots(len(ROWS), N_COLS, figsize=(15, 2.55 * len(ROWS)))
    for r, (title, movie, groups) in enumerate(ROWS):
        for ax in axes[r]:
            ax.axis("off")
        # first group starts at column 0; a second group starts at column 4, leaving column 3 as the gap
        starts = [0, 4] if len(groups) == 2 else [0]
        if len(groups) == 2:
            between = groups[1][0] - groups[0][0] - 1  # scenes strictly between the two shown scenes
            axes[r][3].text(0.5, 0.5, f"{between} scenes\nlater", ha="center", va="center", fontsize=10, color="gray")
        for (num, shots), c0 in zip(groups, starts):
            for k, shot in enumerate(shots):
                ax = axes[r][c0 + k]
                ax.imshow(Image.open(a.frames / movie / f"shot_{shot:04d}_img_1.jpg").convert("RGB"))
                ax.set_title(f"{movie}  scene {num}  shot {shot}", fontsize=8, pad=2)
        axes[r][0].text(0, 1.28, title, transform=axes[r][0].transAxes, fontsize=11, fontweight="bold", va="bottom")
    fig.subplots_adjust(left=0.01, right=0.99, top=0.93, bottom=0.01, hspace=0.55, wspace=0.04)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, dpi=110)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
