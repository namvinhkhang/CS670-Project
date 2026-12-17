#!/usr/bin/env python3
"""Audit the scene-labeled MovieNet movies: scene sizes, keyframes on disk, near-black frames, boxes, tags, pair counts.

Usage:
  python3 -I scripts/data/audit.py --ann annotation.v1/annotation --frames frames --list list.v1.txt \
      --split-json movie1K.split.v1.json --out-csv data/audit_movies.csv --out-md results/data_audit.md [--limit N]

One CSV row per scene-labeled movie, plus a markdown report. "Usable" matches scripts/data/build_pairs.py run with
--drop-dark: scene labels, keyframes on disk, and at least one scene with 2+ non-black shots. The positive-pair
counts come from build_pairs.sample_movie itself (default caps), so they equal what task 3 will produce.
"""
import argparse
import csv
import importlib.util
import json
import os
import random
import statistics
import time
from concurrent.futures import ThreadPoolExecutor
from math import comb
from pathlib import Path

EXPECTED = {"labeled": 318, "train": 190, "val": 64, "test": 64}  # from the proposal and CLAUDE.md
EXPECTED_BOXES = {"all": 247, "train": 146, "val": 51, "test": 50}


def load_build_pairs():
    """Import build_pairs.py by path so the audit reuses its frame_path, brightness and sampling code."""
    path = Path(__file__).with_name("build_pairs.py")
    spec = importlib.util.spec_from_file_location("build_pairs", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def audit_movie(imd: str, ann: dict, frames_dir: str, bp, pool: ThreadPoolExecutor, a: argparse.Namespace) -> dict:
    """Return one audit row plus the per-scene shot counts (annotated and after the dark drop)."""
    scenes = ann["scene"]
    ranges = [tuple(sc["shot"]) for sc in scenes]
    sizes = [e - s for s, e in ranges]
    covered = {i for s, e in ranges for i in range(s, e)}
    cast = ann.get("cast") or []
    has_frames = os.path.isdir(os.path.join(frames_dir, imd))

    kept: list[list[int]] = [[] for _ in ranges]  # non-dark shots with a middle keyframe, per scene
    n_on_disk = n_dark = 0
    dark_shot0 = False
    if has_frames:
        paths = {i: os.path.join(frames_dir, bp.frame_path(imd, i)) for i in sorted(covered)}
        paths = {i: p for i, p in paths.items() if os.path.exists(p)}
        bright = dict(zip(paths, pool.map(bp.mean_brightness, paths.values())))  # same 32x18 gray mean as build_pairs
        n_on_disk = len(paths)
        n_dark = sum(b < a.dark_thr for b in bright.values())
        dark_shot0 = bright.get(0, 255.0) < a.dark_thr
        for k, (s, e) in enumerate(ranges):
            kept[k] = [i for i in range(s, e) if i in bright and bright[i] >= a.dark_thr]

    multi_kept = sum(len(k) >= 2 for k in kept)
    usable = has_frames and multi_kept > 0
    # group count per movie is fixed by scene sizes (the rng only picks which pairs), so seed 0 gives the exact count
    n_pos = len(bp.sample_movie(kept, random.Random(0), a.max_scene, a.max_movie)) if usable else 0
    row = {
        "imdb_id": imd, "frames_on_disk": has_frames, "n_scenes": len(ranges), "n_scene_shots": len(covered),
        "n_mid_on_disk": n_on_disk, "shots_per_scene_median": statistics.median(sizes),
        "shots_per_scene_mean": round(statistics.mean(sizes), 2), "shots_per_scene_max": max(sizes),
        "n_single_shot_scenes": sum(s == 1 for s in sizes), "n_multi_shot_scenes": sum(s >= 2 for s in sizes),
        "n_dark_mid": n_dark, "dark_shot0": dark_shot0, "n_multi_after_drop": multi_kept,
        "has_boxes": bool(cast), "n_boxes": len(cast),
        "n_place_tag": sum(bool(sc.get("place_tag")) for sc in scenes),
        "n_action_tag": sum(bool(sc.get("action_tag")) for sc in scenes),
        "usable": usable, "n_pos_all": sum(comb(len(k), 2) for k in kept if len(k) >= 2), "n_pos_capped": n_pos,
    }
    return {"row": row, "sizes": sizes, "kept_sizes": [len(k) for k in kept]}


def fmt(x: float) -> str:
    return f"{x:.1f}" if isinstance(x, float) else str(x)


def build_md(rows: list[dict], pooled: dict, split_of: dict[str, str], a: argparse.Namespace, n_list: int) -> str:
    """Markdown report. Numbers only, interpretation goes in results/NOTES.md."""
    out = ["# Data audit", "", f"Scene-labeled movies in the 1,100 list: {len(rows)} of {n_list} "
           f"(expected {EXPECTED['labeled']}). Dark threshold: mean gray < {a.dark_thr} on a 32x18 resize. "
           f"Caps: {a.max_scene} pairs per scene, {a.max_movie} groups per movie.", ""]
    head = ("| split | labeled | frames on disk | usable | with boxes | scenes | scenes 2+ shots (after dark drop) "
            "| positives, all possible | positives, capped |")
    out += [head, "|" + "---|" * 9]
    for name in ("train", "val", "test", "all"):
        r = [x for x in rows if name == "all" or split_of[x["imdb_id"]] == name]
        out.append(f"| {name} | {len(r)} | {sum(x['frames_on_disk'] for x in r)} | {sum(x['usable'] for x in r)} "
                   f"| {sum(x['has_boxes'] for x in r)} | {sum(x['n_scenes'] for x in r)} "
                   f"| {sum(x['n_multi_after_drop'] for x in r)} | {sum(x['n_pos_all'] for x in r)} "
                   f"| {sum(x['n_pos_capped'] for x in r)} |")
    spm = [x["n_scenes"] for x in rows]
    sz, kz = pooled["sizes"], pooled["kept_sizes"]
    out += ["", "## Scenes and shots", "",
            f"- Scenes per movie: median {statistics.median(spm)}, mean {statistics.mean(spm):.1f}, "
            f"min {min(spm)}, max {max(spm)}; {sum(spm)} scenes in total.",
            f"- Shots per scene (annotated, all movies pooled): median {statistics.median(sz)}, "
            f"mean {statistics.mean(sz):.2f}, max {max(sz)}.",
            f"- Single-shot scenes: {sum(s == 1 for s in sz)} ({100 * sum(s == 1 for s in sz) / len(sz):.1f}%). "
            f"Scenes with 2+ shots: {sum(s >= 2 for s in sz)} ({100 * sum(s >= 2 for s in sz) / len(sz):.1f}%).",
            f"- After dropping near-black shots, scenes with 2+ shots: {sum(s >= 2 for s in kz)}.", "",
            "## Keyframes and near-black frames", "",
            f"- Movies with a keyframe folder: {sum(x['frames_on_disk'] for x in rows)} of {len(rows)}.",
            f"- Scene shots with a middle keyframe on disk: {sum(x['n_mid_on_disk'] for x in rows)} of "
            f"{sum(x['n_scene_shots'] for x in rows)}.",
            f"- Near-black middle keyframes: {sum(x['n_dark_mid'] for x in rows)} "
            f"({100 * sum(x['n_dark_mid'] for x in rows) / max(1, sum(x['n_mid_on_disk'] for x in rows)):.2f}% of shots "
            f"on disk); movies whose shot 0 is near black: {sum(x['dark_shot0'] for x in rows)}.",
            f"- Movies with a scene of 2+ shots before the dark drop: {sum(x['n_multi_shot_scenes'] > 0 for x in rows)}; "
            f"usable after it: {sum(x['usable'] for x in rows)}.", "",
            "## Boxes and tags", "",
            f"- Movies with character boxes: {sum(x['has_boxes'] for x in rows)} (expected {EXPECTED_BOXES['all']}).",
            f"- Movies with any non-null `place_tag`: {sum(x['n_place_tag'] > 0 for x in rows)}; scenes with one: "
            f"{sum(x['n_place_tag'] for x in rows)} of {sum(spm)}.",
            f"- Movies with any non-null `action_tag`: {sum(x['n_action_tag'] > 0 for x in rows)}; scenes with one: "
            f"{sum(x['n_action_tag'] for x in rows)}.", ""]
    unusable = [x["imdb_id"] for x in rows if not x["usable"]]
    out.append(f"Unusable movies ({len(unusable)}): {', '.join(unusable) if unusable else 'none'}.")
    return "\n".join(out) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ann", required=True)
    ap.add_argument("--frames", required=True)
    ap.add_argument("--list", required=True)
    ap.add_argument("--split-json", required=True)
    ap.add_argument("--out-csv", required=True)
    ap.add_argument("--out-md", required=True)
    ap.add_argument("--dark-thr", type=float, default=12.0)
    ap.add_argument("--max-scene", type=int, default=4)
    ap.add_argument("--max-movie", type=int, default=300)
    ap.add_argument("--limit", type=int, default=0, help="audit only the first N labeled movies (pilot run)")
    a = ap.parse_args()

    bp = load_build_pairs()
    ids = [line.strip() for line in open(a.list) if line.strip()]
    sj = json.load(open(a.split_json))
    split_of = {m: k for k in ("train", "val", "test") for m in sj[k]}
    anns = {}
    for imd in ids:
        d = json.load(open(os.path.join(a.ann, imd + ".json")))
        if d.get("scene"):
            anns[imd] = d
    n_per = {k: sum(split_of[m] == k for m in anns) for k in ("train", "val", "test")}
    print(f"{len(ids)} listed, {len(anns)} scene-labeled, per split {n_per}")
    if not a.limit:  # self-check on the full run: these counts are fixed by the dataset
        assert len(anns) == EXPECTED["labeled"] and all(n_per[k] == EXPECTED[k] for k in n_per), "labeled counts differ"
    if a.limit:
        anns = dict(list(anns.items())[: a.limit])

    results, t0 = [], time.time()
    with ThreadPoolExecutor(max_workers=os.cpu_count() or 4) as pool:
        for n, (imd, d) in enumerate(anns.items(), 1):
            results.append(audit_movie(imd, d, a.frames, bp, pool, a))
            if n % 25 == 0 or n == len(anns):
                print(f"  {n}/{len(anns)} movies, {time.time() - t0:.0f}s")

    rows = [r["row"] for r in results]
    pooled = {"sizes": [s for r in results for s in r["sizes"]], "kept_sizes": [s for r in results for s in r["kept_sizes"]]}
    for r in rows:
        r["split"] = split_of[r["imdb_id"]]
    with open(a.out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["imdb_id", "split"] + [k for k in rows[0] if k not in ("imdb_id", "split")])
        w.writeheader()
        w.writerows(rows)
    md = build_md(rows, pooled, split_of, a, len(ids))
    Path(a.out_md).write_text(md)
    print(md)


if __name__ == "__main__":
    main()
