#!/usr/bin/env python3
"""Unit-style checks for the task 12 write-up inputs. Exits non-zero on the first failure.

Usage:
  /home/jerry/miniconda3/envs/movienet/bin/python -I scripts/reporting/check_task12.py --root . --report report/report.md

1. helpers: make_figures.cell finds exactly one row, proposal_numbers.tbl and ci format as intended.
2. proposal_numbers.md is reproducible (regenerated to a temp file, byte-identical).
3. its cells agree with tables written by OTHER scripts: eval_after.md (eval_report.py), retrieval.md (retrieval.py),
   blackout_b.md / blackout_q.md (blackout_report.py), eval_det_slices.md (box coverage), recheck/scores.md (error figure).
4. the figures exist and open as images.
5. the report: every image link resolves, and every number with 3 or 4 decimals also appears in a generated results file,
   tasks.md or NOTES, so no number in the report is typed in without a source.
"""
import argparse
import re
import sys
import tempfile
from pathlib import Path

import pandas as pd
from PIL import Image

sys.path[:0] = [str(d) for d in Path(__file__).resolve().parents[1].iterdir() if d.is_dir()]  # python -I drops the script dir from sys.path
import proposal_numbers as pn  # noqa: E402
from make_figures import cell  # noqa: E402
from score_recheck import ORDER  # noqa: E402

FIGS = ["fig_examples.png", "fig_tier.png", "fig_slices.png", "fig_blackout.png", "fig_errors.png"]
# proposal_numbers name -> row label in eval_after.md (eval_report.py)
EVAL_NAMES = {"color histogram": "histogram", "DINO cosine": "DINO cosine", "zero-shot Qwen3-VL-2B": "zero-shot VLM",
              "MLP DINO": "MLP DINO", "MLP CLIP": "MLP CLIP", "MLP DINO+CLIP": "MLP DINO+CLIP",
              "MLP Qwen3-VL-Embedding": "MLP Qwen emb.", "MLP place features (98 movies)": "MLP place (98 movies)"}
BLACKOUT_NAMES = {"dino_fb": "DINO fallback (_fb)", "clip_fb": "CLIP fallback (_fb)", "dino_clip_fb": "DINO+CLIP fallback (_fb)"}


def md_rows(text: str, heading: str) -> dict[str, list[str]]:
    """Rows of the first markdown table after `heading`, keyed by the first cell."""
    part = text[text.index(heading):]
    rows: dict[str, list[str]] = {}
    for line in part.splitlines()[1:]:
        if line.startswith("#"):
            break
        if line.startswith("|") and not line.startswith("|---"):
            cells = [c.strip() for c in line.strip("|").split("|")]
            rows.setdefault(cells[0], cells[1:])
    assert rows, heading
    return rows


def check_helpers() -> None:
    df = pd.DataFrame({"model": ["a", "a", "b"], "kind": ["two", "pos", "two"], "slice": ["all", "all", "all"], "bal": [1, 2, 3]})
    assert cell(df, "a", "pos", "all").bal == 2
    for bad in (("c", "two", "all"), ):
        try:
            cell(df, *bad)
        except AssertionError:
            pass
        else:
            raise AssertionError("cell() accepted a missing row")
    try:
        cell(pd.concat([df, df]), "a", "pos", "all")
    except AssertionError:
        pass
    else:
        raise AssertionError("cell() accepted a duplicate row")
    assert pn.tbl(pd.DataFrame({"a": ["x"], "b": [1]})) == "| a | b |\n|---|---|\n| x | 1 |", pn.tbl(pd.DataFrame({"a": ["x"], "b": [1]}))
    r = pd.Series({"bal": 0.73651, "bal_lo": 0.72, "bal_hi": 0.75})
    assert pn.ci(r, "bal") == "0.737 [0.720, 0.750]", pn.ci(r, "bal")
    print("helpers: ok")


def check_reproducible(root: Path) -> str:
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "p.md"
        sys.argv = ["proposal_numbers.py", "--root", str(root), "--out", str(out)]
        pn.main()
        new = out.read_text()
    assert new == (root / "results/proposal_numbers.md").read_text(), "proposal_numbers.md is stale, rerun the script"
    print("proposal_numbers.md: reproducible")
    return new


def check_cross_files(root: Path, prop: str) -> None:
    r = root / "results"
    p = md_rows(prop, "## Test accuracy")
    e = md_rows((r / "eval_after.md").read_text(), "## Overall and negative tier, balanced accuracy")
    for name, lab in EVAL_NAMES.items():
        assert p[name][0][:5] == e[lab][0][:5], (name, p[name][0], e[lab][0])  # point value of the `all` column
    ea = md_rows((r / "eval_after.md").read_text(), "## Overall and negative tier, ROC-AUC")
    for name, lab in EVAL_NAMES.items():
        assert p[name][1][:5] == ea[lab][0][:5], (name, p[name][1], ea[lab][0])
    pr = md_rows(prop, "## Retrieval")
    rr = md_rows((r / "retrieval.md").read_text(), "## Overall")
    keys = {v: k for k, v in pn.RETR.items()}
    for name, cells in pr.items():
        if name == "method":
            continue
        assert cells[0] == rr[keys[name]][0][:5] and cells[1] == rr[keys[name]][1][:5], (name, cells, rr[keys[name]])
    pb = md_rows(prop, "## Person blackout")
    bb = md_rows((r / "blackout_b.md").read_text(), "## Pretrained model on altered frames: balanced accuracy drop")
    for run, lab in BLACKOUT_NAMES.items():
        assert pb[run][1] == bb[lab][1], (run, pb[run][1], bb[lab][1])  # pre_person drop with CI
    det = md_rows((r / "eval_det_slices.md").read_text(), "## Shot scale of the two shots, detector boxes")
    cov = md_rows(prop, "| pairs |")["test main pairs with a person box on both shots"]
    assert cov[1].startswith(det["boxes_both"][0]), (cov, det["boxes_both"])
    rc = r / "error_analysis/recheck"
    counts = pd.read_csv(rc / "derived_categories.csv").derived.value_counts()
    sc = md_rows((rc / "scores.md").read_text(), "## Categories of the 50 errors")
    for cat in ORDER:  # the first table under the heading holds first pass and recheck counts per category
        assert int(sc[cat][1]) == counts.get(cat, 0), (cat, sc[cat], counts.get(cat, 0))
    print("cross-file cells: ok (eval_after, retrieval, blackout_b, eval_det_slices, recheck)")


def check_figures(fig_dir: Path) -> None:
    for f in FIGS:
        with Image.open(fig_dir / f) as im:
            assert im.width >= 1000 and im.height >= 300, (f, im.size)
    print(f"figures: {len(FIGS)} ok in {fig_dir}")


def check_report(root: Path, report: Path) -> None:
    text = report.read_text()
    for link in re.findall(r"!\[[^\]]*\]\(([^)]+)\)", text):
        assert (report.parent / link).exists(), f"broken image link {link}"
    sources = [p for p in (root / "results").rglob("*.md")] + [root / "tasks.md"]
    corpus = "\n".join(p.read_text() for p in sources if p.resolve() != report.resolve())
    nums = set(re.findall(r"(?<![\d.])\d\.\d{3,4}(?!\d)", text))
    missing = sorted(n for n in nums if n not in corpus)
    assert not missing, f"numbers in the report with no source: {missing}"
    print(f"report: {len(nums)} distinct 3-4 decimal numbers, all found in results/*.md or tasks.md; image links ok")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, type=Path)
    ap.add_argument("--report", type=Path)
    a = ap.parse_args()
    check_helpers()
    prop = check_reproducible(a.root)
    check_cross_files(a.root, prop)
    check_figures(a.root / "report/figures")
    if a.report:
        check_report(a.root, a.report)
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
