#!/usr/bin/env python3
"""Task 14 step 3: build a symlink "shadow root" in which every DINO v1 input is the DINOv3 one, so the task 13 scripts
(`further_*.py --root <shadow>`) rerun unchanged with DINOv3 in place of DINO v1 and DINOv3+CLIP in place of DINO+CLIP.

Usage:
  python -I scripts/pipelines/v3_shadow.py --root . --out results/task14/v3/root

Layout of the shadow (all links are absolute):
  data, annotation.v1, meta.v1.zip  links to the real directories / file (read only)
  results/<file>, results/<dir> links, EXCEPT the dirs with DINO files (results/, task8b, task11, task11/kf3, task13, task13/gray), which
                                are real directories holding links: every v1 file whose name starts with preds_dino / curves_dino /
                                model_dino is left out, and the DINOv3 file (name with dinov3 -> dino, tag t8v3 -> t8b) takes its place
  features*/<family>            real directories holding links, `dino` -> features*/dinov3
Files that scripts write into the root (further_a1.py: results/task13/preds_lr_*.csv) are never linked, so a write lands in the shadow
and can never pass through a link into the real results. In the tables, `dino` means DINOv3 for everything read through the shadow.
"""
import argparse
import os
import re
from pathlib import Path

V1 = re.compile(r"^(preds|curves|model)_dino")  # v1 DINO files (dino_*, dino_clip_*, base_dino_* are matched below too)
WRITTEN = re.compile(r"^preds_lr_")  # written by further_a1.py into results/task13
# shadow dir (relative to results/) -> real DINOv3 source dirs (relative to the root) whose dinov3 files take the v1 names
SOURCES = {
    ".": ["results/task14/v3/main", "results/task14"],
    "task8b": ["results/task14/v3/blackout"],
    "task11": ["results/task14/v3/task11"],
    "task11/kf3": ["results/task14/v3/task11/kf3"],
    "task13": ["results/task14/v3/task13"],  # D3 runs further_d3.py --preds on the real files, no shadow needed
    "task13/gray": ["results/task14/v3/task11/gray"],
}


def is_v1_dino(name: str) -> bool:
    return bool(V1.match(name)) or name.startswith("preds_base_dino_")


def v1_name(name: str) -> str:
    """DINOv3 file name -> the name the v1 scripts read (dinov3 -> dino, blackout tag t8v3 -> t8b, D3 dinov3_fb_d3 -> dino_fb_d3)."""
    return name.replace("dinov3", "dino").replace("_t8v3", "_t8b")


def link(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_symlink() or dst.exists():
        assert dst.is_symlink(), f"refusing to replace a real file: {dst}"
        dst.unlink()
    os.symlink(src.resolve(), dst)


def build_results(root: Path, out: Path) -> dict[str, int]:
    counts = {}
    for rel, sources in SOURCES.items():
        real, shadow = root / "results" / rel, out / "results" / rel
        shadow.mkdir(parents=True, exist_ok=True)
        done: set[str] = set()
        for p in sorted(real.iterdir()):  # v1 files, minus DINO and minus files that scripts write
            if (rel + "/" + p.name).lstrip("./") in SOURCES or is_v1_dino(p.name) or WRITTEN.match(p.name):
                continue
            link(p, shadow / p.name)
        for s in sources:  # DINOv3 files under the v1 names (files only, the first source wins on a clash)
            for p in sorted((root / s).glob("*")):
                if p.is_file() and "dinov3" in p.name and v1_name(p.name) not in done:  # rebuilds relink, so counts stay right
                    link(p, shadow / v1_name(p.name))
                    done.add(v1_name(p.name))
        counts[rel] = len(done)
    return counts


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()
    root, out = a.root.resolve(), a.out.resolve()
    assert out != root and root in out.parents, "the shadow must live inside the project, never be the project"
    for d in ("data", "annotation.v1", "meta.v1.zip"):
        link(root / d, out / d)
    counts = build_results(root, out)
    feats = 0
    for fd in sorted(root.glob("features*")):  # features dirs: dino -> dinov3, other families linked as they are
        if fd.is_dir() and (fd / "dinov3").is_dir():
            for fam in fd.iterdir():
                if fam.name != "dino":
                    link(fam, out / fd.name / ("dino" if fam.name == "dinov3" else fam.name))
            feats += 1
    # self-check: no shadow link points at a v1 DINO file or at a file a script writes
    for d, _, files in os.walk(out):  # does not descend into linked dirs (results/task14 links back to the shadow)
        for f in files:
            p = Path(d) / f
            if not (p.is_symlink() and p.resolve().is_file()):
                continue
            t = p.resolve()
            assert not (is_v1_dino(t.name) and "dinov3" not in t.name), f"v1 DINO file leaked: {p} -> {t}"
            assert not WRITTEN.match(p.name), f"written file linked: {p}"
    print(f"shadow {out}: DINOv3 files per results dir {counts}, {feats} features dirs with dino -> dinov3")


if __name__ == "__main__":
    main()
