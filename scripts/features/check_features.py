#!/usr/bin/env python3
"""Check a features/<name>/ directory against data/pairs.csv, and optionally against a second extraction of the same movies.

Usage:
  python3 -I scripts/features/check_features.py --features-dir features/dino --pairs data/pairs.csv [--compare-dir <other run>] [--all]

For every movie present (or every movie in pairs.csv with --all, which then fails on missing ones): the feature matrix and
the shot index have the same length, shots are sorted and unique, values are finite, no vector is all zeros, and every shot
used by pairs.csv has a row. With --compare-dir it also compares the same movies from a second run (different batch size or
a rerun): reports the max absolute difference and the minimum cosine similarity per movie and fails below --min-cos.
Prints the dimension, counts, raw norm range, and the mean cosine of random vector pairs (a collapse check: it should be
well below 1).
"""
import argparse
import csv
import random
from collections import defaultdict
from pathlib import Path

import numpy as np


def needed_shots(pairs_csv: str) -> dict[str, set[int]]:
    shots: dict[str, set[int]] = defaultdict(set)
    for r in csv.DictReader(open(pairs_csv)):
        for key in ("path_a", "path_b"):
            movie, name = r[key].split("/")
            shots[movie].add(int(name[5:9]))
    return shots


def load(d: Path, movie: str) -> tuple[np.ndarray, np.ndarray]:
    return np.load(d / f"{movie}.npy"), np.load(d / f"{movie}.shots.npy")


def cosine_rows(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    return (x * y).sum(1) / (np.linalg.norm(x, axis=1) * np.linalg.norm(y, axis=1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--features-dir", required=True, type=Path)
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--compare-dir", type=Path, default=None)
    ap.add_argument("--all", action="store_true", help="require every movie of pairs.csv to be present")
    ap.add_argument("--min-cos", type=float, default=0.999)
    a = ap.parse_args()

    need = needed_shots(a.pairs)
    present = sorted(p.name[: -len(".shots.npy")] for p in a.features_dir.glob("*.shots.npy"))
    if a.all:
        missing = sorted(set(need) - set(present))
        assert not missing, f"{len(missing)} movies missing, e.g. {missing[:3]}"
    assert present, "no features found"

    n_vec, norms, sample, worst_cos, worst_abs = 0, [], [], 1.0, 0.0
    for m in present:
        f, s = load(a.features_dir, m)
        assert f.ndim == 2 and f.shape[0] == len(s), f"{m}: {f.shape} rows vs {len(s)} shots"
        assert np.all(np.diff(s) > 0), f"{m}: shot index not sorted and unique"
        assert np.isfinite(f).all(), f"{m}: non-finite values"
        nrm = np.linalg.norm(f, axis=1)
        assert (nrm > 0).all(), f"{m}: zero vector"
        assert need[m] <= set(s.tolist()), f"{m}: shots used by pairs.csv without a row: {sorted(need[m] - set(s.tolist()))[:5]}"
        n_vec += len(s)
        norms += [nrm.min(), nrm.max()]
        sample += [f[i] for i in random.Random(0).sample(range(len(s)), min(40, len(s)))]
        if a.compare_dir is not None:
            g, s2 = load(a.compare_dir, m)
            assert np.array_equal(s, s2), f"{m}: shot index differs between runs"
            worst_cos = min(worst_cos, float(cosine_rows(f, g).min()))
            worst_abs = max(worst_abs, float(np.abs(f - g).max()))

    x = np.stack(sample)
    rng = random.Random(1)
    idx = [(rng.randrange(len(x)), rng.randrange(len(x))) for _ in range(5000)]
    rand_cos = np.mean([cosine_rows(x[i][None], x[j][None])[0] for i, j in idx if i != j])
    print(f"OK: {len(present)} movies, {n_vec} vectors, dim {f.shape[1]}, raw norm {min(norms):.3f} to {max(norms):.3f}, "
          f"mean cosine of random pairs {rand_cos:.3f}")
    if a.compare_dir is not None:
        print(f"second run: min cosine {worst_cos:.6f}, max abs diff {worst_abs:.2e}")
        assert worst_cos >= a.min_cos, f"runs differ: min cosine {worst_cos} < {a.min_cos}"


if __name__ == "__main__":
    main()
