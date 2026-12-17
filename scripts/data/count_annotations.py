"""Count which MovieNet movies have which annotations.

Usage:
    python3 -I count_annotations.py /path/to/unzipped/annotation  [out.csv]

Reads every per-movie .json file under the given folder. For each movie it records
whether the 'scene', 'cast' (character boxes) and 'cinematic_style' sections are
present, and how many boxes / shots with boxes the movie has. It prints a summary,
the structure of the first non-empty 'scene' section (so we can write the loader),
and writes one row per movie to a CSV.
"""
import csv
import json
import os
import sys


def main():
    root = sys.argv[1]
    out_csv = sys.argv[2] if len(sys.argv) > 2 else "movie_overview.csv"

    rows = []
    first_scene = None
    first_style = None
    bad = []

    for dirpath, _dirs, files in os.walk(root):
        for name in sorted(files):
            if not name.endswith(".json"):
                continue
            path = os.path.join(dirpath, name)
            try:
                with open(path, encoding="utf-8") as f:
                    d = json.load(f)
            except Exception as e:  # keep going if one file is odd
                bad.append((path, str(e)))
                continue
            if not isinstance(d, dict):
                continue

            cast = d.get("cast") or []
            scene = d.get("scene")
            style = d.get("cinematic_style")
            shots_with_boxes = {c.get("shot_idx") for c in cast if isinstance(c, dict)}

            if scene and first_scene is None:
                first_scene = (name, scene)
            if style and first_style is None:
                first_style = (name, style)

            rows.append({
                "file": name,
                "imdb_id": d.get("imdb_id"),
                "has_scene": bool(scene),
                "has_cast_boxes": bool(cast),
                "has_cinematic_style": bool(style),
                "n_boxes": len(cast),
                "n_shots_with_boxes": len(shots_with_boxes),
            })

    n = len(rows)
    print(f"movie files read: {n}  (unreadable: {len(bad)})")
    for key in ("has_scene", "has_cast_boxes", "has_cinematic_style"):
        print(f"{key}: {sum(r[key] for r in rows)}")
    print("has scene AND cast boxes:",
          sum(r["has_scene"] and r["has_cast_boxes"] for r in rows))
    print("has scene AND cast boxes AND cinematic style:",
          sum(r["has_scene"] and r["has_cast_boxes"] and r["has_cinematic_style"] for r in rows))

    def show(label, item):
        if item is None:
            print(f"\n{label}: none found")
            return
        name, obj = item
        text = json.dumps(obj)
        print(f"\n{label} (from {name}): type={type(obj).__name__}")
        print(text[:800] + (" ..." if len(text) > 800 else ""))

    show("first non-empty 'scene' section", first_scene)
    show("first non-empty 'cinematic_style' section", first_style)

    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else ["file"])
        w.writeheader()
        w.writerows(rows)
    print(f"\nwrote {out_csv}")
    for path, err in bad[:5]:
        print("could not read:", path, err)


if __name__ == "__main__":
    main()
