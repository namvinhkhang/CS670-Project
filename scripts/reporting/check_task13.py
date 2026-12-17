#!/usr/bin/env python3
"""Checks for the task 13 write-ups: every number quoted in prose must come from a generated table. Exits non-zero on failure.

Usage:
  /home/jerry/miniconda3/envs/movienet/bin/python -I scripts/reporting/check_task13.py --root .

1. The readings of each `results/further_<id>.md` (the `## Readings` section inside it, or a sibling `further_<id>_readings.md` when one exists):
   every number with 3 or 4 decimals appears in the tables of `further_<id>.md` (its own readings section removed, so a reading cannot be
   its own source) or, for cross references, in another generated results markdown.
2. The task 13 section of results/NOTES.md and of tasks.md (skipped when a file is absent; both are kept out of git): every such number
   appears in a generated results markdown.
Generated sources never include their readings sections, so the check is not circular. The eval_report.py outputs in INLINE
(readings inline under each table) count with their table rows only, and their `<name>_readings.md` files are checked like task 13 readings.
"""
import argparse
import re
from pathlib import Path

INLINE = ("ensemble.md", "vlm4b.md", "vlm4b_val.md", "vlm4b_ensembles.md")  # follow-up reports rendered by eval_report.py
NUM = re.compile(r"(?<![\d.])\d\.\d{3,4}(?!\d)")


def strip_readings(text: str) -> str:
    """Drop the `## Readings` section (up to the next level-2 heading)."""
    return re.sub(r"## Readings\n.*?(?=\n## |\Z)", "", text, flags=re.S)


def readings_text(parent: Path) -> str:
    """Readings of a table file: the sibling `<name>_readings.md` if there is one, else the `## Readings` section inside the file."""
    sibling = parent.with_name(parent.stem + "_readings.md")
    if sibling.exists():
        return sibling.read_text()
    m = re.search(r"## Readings\n(.*?)(?=\n## |\Z)", parent.read_text(), flags=re.S)
    return m.group(1) if m else ""


def section(text: str, start: str) -> str:
    """Text from the heading line starting with `start` to the next heading of the same level."""
    i = text.index(start)
    level = start.split(" ")[0]
    m = re.search(rf"\n{level} ", text[i + 1:])
    return text[i: i + 1 + m.start()] if m else text[i:]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, type=Path)
    a = ap.parse_args()
    res = a.root / "results"
    sources = {p: strip_readings(p.read_text()) for p in res.rglob("*.md") if not p.name.endswith("_readings.md") and p.name != "NOTES.md"}
    for name in INLINE:  # eval_report.py outputs carry their readings inline: keep only the table rows
        if (res / name).exists():
            sources[res / name] = "\n".join(ln for ln in sources[res / name].splitlines() if ln.startswith("|"))
    corpus = "\n".join(sources.values())
    failed = []
    parents = [p for p in sorted(res.glob("further_*.md")) if not p.name.endswith("_readings.md")] + [res / n for n in INLINE if (res / n).exists()]
    for r in parents:
        text = readings_text(r)
        if not text.strip():
            continue  # tables without readings (the vlm4b follow-ups of B3, C1, C2, D1)
        own = sources[r]
        nums = set(NUM.findall(text))
        cross = sorted(n for n in nums if n not in own and n in corpus)
        missing = sorted(n for n in nums if n not in corpus)
        print(f"{r.name} readings: {len(nums)} numbers, {len(cross)} from other files {cross if cross else ''}")
        failed += [(r.name, n) for n in missing]
    for path, start in ((res / "NOTES.md", "## Task 13"), (a.root / "tasks.md", "## 13.")):
        if not path.exists():
            continue
        nums = set(NUM.findall(section(path.read_text(), start)))
        missing = sorted(n for n in nums if n not in corpus)
        print(f"{path.name} task 13 section: {len(nums)} numbers")
        failed += [(path.name, n) for n in missing]
    assert not failed, f"numbers with no generated source: {failed}"
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
