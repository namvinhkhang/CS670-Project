#!/usr/bin/env python3
"""Build same-scene shot pairs from MovieNet annotations and keyframes.

Usage:
  python3 -I build_pairs.py --ann <annotation dir> --frames <frames dir> \
      --list movie1K.list.txt --out pairs.csv [--drop-dark] [--seed 0]

Each shot is represented by its middle keyframe: <frames>/<imdb_id>/shot_XXXX_img_1.jpg.
Positive: two different shots of one scene (any gap, any order).
Negative (main set, same movie): the positive's anchor plus a shot from the
  neighboring scene ("neighbor") or a non-adjacent scene ("far"), balanced 1:1.
Reference set (main=0): anchor plus a shot from another movie in the same split.
Splits are by whole movie (official MovieNet split with --split-json, else a seeded 70/15/15 split).
"""
import argparse, csv, json, os, random
from collections import Counter


def frame_path(imd, shot):
    return f"{imd}/shot_{shot:04d}_img_1.jpg"


def mean_brightness(path):
    from PIL import Image
    im = Image.open(path).convert("L").resize((32, 18))
    px = list(im.getdata())
    return sum(px) / len(px)


def load_movie(ann_dir, frames_dir, imd, drop_dark, dark_thr):
    p = os.path.join(ann_dir, imd + ".json")
    fdir = os.path.join(frames_dir, imd)
    if not os.path.exists(p) or not os.path.isdir(fdir):
        return None
    scenes = json.load(open(p)).get("scene") or []
    if not scenes:
        return None
    out = []
    for sc in scenes:
        start, end = sc["shot"]
        shots = []
        for i in range(start, end):
            fp = os.path.join(frames_dir, frame_path(imd, i))
            if not os.path.exists(fp):
                continue
            if drop_dark and mean_brightness(fp) < dark_thr:
                continue
            shots.append(i)
        out.append(shots)
    return out


def sample_movie(scenes, rng, max_scene, max_movie):
    """Return (scene_a, shot_a, scene_b, shot_b, label, tier) groups: one positive plus one negative each."""
    groups = []
    for i, shots in enumerate(scenes):
        if len(shots) < 2:
            continue
        allp = [(a, b) for a in shots for b in shots if a < b]
        for a, b in rng.sample(allp, min(max_scene, len(allp))):
            if rng.random() < 0.5:
                a, b = b, a
            near = [(j, s) for j in (i - 1, i + 1) if 0 <= j < len(scenes) for s in scenes[j]]
            far = [(j, s) for j, sh in enumerate(scenes) if abs(j - i) > 1 for s in sh]
            first, second = ("neighbor", "far") if rng.random() < 0.5 else ("far", "neighbor")
            pools = {"neighbor": near, "far": far}
            tier = first if pools[first] else second
            if not pools[tier]:
                continue
            j, c = rng.choice(pools[tier])
            groups.append(((i, a, i, b, 1, "same_scene"), (i, a, j, c, 0, tier)))
    rng.shuffle(groups)
    return groups[:max_movie]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ann", required=True)
    ap.add_argument("--frames", required=True)
    ap.add_argument("--list", required=True)
    ap.add_argument("--out", default="pairs.csv")
    ap.add_argument("--split-json", default=None,
                    help="MovieNet movie1K.split.v1.json with train/val/test lists; if omitted, a seeded 70/15/15 split is used")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-scene", type=int, default=4, help="max positive pairs per scene")
    ap.add_argument("--max-movie", type=int, default=300, help="max positive/negative groups per movie")
    ap.add_argument("--ref-per-movie", type=int, default=50, help="other-movie reference pairs per movie")
    ap.add_argument("--drop-dark", action="store_true", help="skip shots whose middle keyframe is near black (needs Pillow)")
    ap.add_argument("--dark-thr", type=float, default=12.0)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    ids = [l.split()[-1] for l in open(args.list) if l.strip()]
    movies = {}
    for imd in ids:
        sc = load_movie(args.ann, args.frames, imd, args.drop_dark, args.dark_thr)
        if sc and sum(len(s) >= 2 for s in sc) > 0:
            movies[imd] = sc
    print(f"{len(movies)} usable movies (scene labels, keyframes on disk, a scene with 2+ shots)")

    if args.split_json:
        sj = json.load(open(args.split_json))
        split_of = {m: k for k in ("train", "val", "test") for m in sj[k] if m in movies}
        names = sorted(split_of)
        movies = {m: movies[m] for m in names}
    else:
        names = sorted(movies)
        rng.shuffle(names)
        n = len(names)
        split_of = {m: ("train" if k < 0.7 * n else "val" if k < 0.85 * n else "test") for k, m in enumerate(names)}

    rows, ref_pool = [], {}
    for imd in names:
        sc = movies[imd]
        groups = sample_movie(sc, rng, args.max_scene, args.max_movie)
        ref_pool[imd] = groups
        for pos, neg in groups:
            for (sa, a, sb, b, label, tier) in (pos, neg):
                rows.append([split_of[imd], imd, label, tier, 1, sa, a, sb, b, imd, frame_path(imd, a), frame_path(imd, b)])

    for imd in names:
        others = [m for m in names if split_of[m] == split_of[imd] and m != imd]
        if not others:
            continue
        for pos, _ in ref_pool[imd][: args.ref_per_movie]:
            sa, a = pos[0], pos[1]
            m2 = rng.choice(others)
            sb = rng.choice([k for k, s in enumerate(movies[m2]) if s])
            b = rng.choice(movies[m2][sb])
            rows.append([split_of[imd], imd, 0, "other_movie", 0, sa, a, sb, b, m2, frame_path(imd, a), frame_path(m2, b)])

    cols = ["split", "movie", "label", "tier", "main", "scene_a", "shot_a", "scene_b", "shot_b", "movie_b", "path_a", "path_b"]
    with open(args.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        w.writerows(rows)

    print("movies per split:", dict(Counter(split_of.values())))
    print("pairs per split/tier:")
    for k, v in sorted(Counter((r[0], r[3]) for r in rows).items()):
        print("  ", k, v)
    print("wrote", args.out, len(rows), "pairs")


if __name__ == "__main__":
    main()
