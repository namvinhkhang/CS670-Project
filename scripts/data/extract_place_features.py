#!/usr/bin/env python3
"""Copy the provided MovieNet place features (2048-d) for the shots in data/pairs.csv into features/place/, same format as
extract_features.py: <imdb_id>.npy (float32 [n, d], raw, not normalized) and <imdb_id>.shots.npy (int32 shot ids, sorted).

Usage:
  python3 -I scripts/data/extract_place_features.py --pairs data/pairs.csv --place-dir place_feature/place_feat --out-dir features/place

The pickles come from a third-party zip, so they are loaded with a restricted unpickler that allows only numpy array
reconstruction (anything else raises). A movie is kept only if its pickle loads and has a vector for EVERY shot that
pairs.csv uses from that movie; otherwise it is reported and skipped, so pairs never see half a movie. Prints coverage
per split: movies with place features, main-set positive groups fully covered, other_movie rows covered (both movies needed).
"""
import argparse
import csv
import os
import pickle
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ALLOWED = {("numpy._core.multiarray", "_reconstruct"), ("numpy.core.multiarray", "_reconstruct"),
           ("numpy", "ndarray"), ("numpy", "dtype")}


class NumpyOnlyUnpickler(pickle.Unpickler):
    """Allows only the numpy classes needed to rebuild arrays; any other global raises UnpicklingError."""

    def find_class(self, module: str, name: str):
        if (module, name) in ALLOWED:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"blocked {module}.{name}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--place-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args()

    rows = list(csv.DictReader(open(a.pairs)))
    need: dict[str, set[int]] = defaultdict(set)
    split_of: dict[str, str] = {}
    for r in rows:
        split_of[r["movie"]] = r["split"]
        for key in ("path_a", "path_b"):
            movie, name = r[key].split("/")
            need[movie].add(int(name[5:9]))

    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    kept, problems = set(), {}
    for movie in sorted(need):
        pkl = os.path.join(a.place_dir, movie + ".pkl")
        if not os.path.exists(pkl):
            problems[movie] = "no pickle"
            continue
        try:
            with open(pkl, "rb") as f:
                data = NumpyOnlyUnpickler(f).load()
        except (pickle.UnpicklingError, EOFError, ValueError) as e:  # truncated or unexpected pickle
            problems[movie] = f"unreadable: {str(e)[:40]}"
            continue
        shots = sorted(need[movie])
        absent = [s for s in shots if f"{s:04d}" not in data]
        if absent:
            problems[movie] = f"{len(absent)} needed shots missing, e.g. {absent[:3]}"
            continue
        feats = np.stack([np.asarray(data[f"{s:04d}"], dtype=np.float32) for s in shots])
        assert feats.shape == (len(shots), 2048) and np.isfinite(feats).all(), f"{movie}: bad place features {feats.shape}"
        np.save(out / f"{movie}.shots.npy", np.asarray(shots, dtype=np.int32))
        np.save(out / f"{movie}.npy", feats)
        kept.add(movie)

    main_pos = Counter(r["split"] for r in rows if r["main"] == "1" and r["label"] == "1" and r["movie"] in kept)
    all_pos = Counter(r["split"] for r in rows if r["main"] == "1" and r["label"] == "1")
    ref_ok = Counter(r["split"] for r in rows if r["main"] == "0" and r["movie"] in kept and r["movie_b"] in kept)
    ref_all = Counter(r["split"] for r in rows if r["main"] == "0")
    print(f"place features for {len(kept)} of {len(need)} movies; problems: {Counter(problems.values()).most_common(4)}")
    for sp in ("train", "val", "test"):
        n_m = sum(1 for m in kept if split_of[m] == sp)
        n_all = sum(1 for m in need if split_of.get(m) == sp)
        print(f"  {sp:5s} movies {n_m}/{n_all}, positive groups {main_pos[sp]}/{all_pos[sp]}, "
              f"other_movie rows {ref_ok[sp]}/{ref_all[sp]}")
    if problems:
        print("skipped:", {m: p for m, p in list(problems.items())[:5]}, "..." if len(problems) > 5 else "")


if __name__ == "__main__":
    main()
