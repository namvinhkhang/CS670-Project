#!/usr/bin/env python3
"""Task 13 G2: score the blind retrieval review (make_retrieval_review.py) and correct the person-judged hit@1 with the controls.

Usage:
  /home/jerry/miniconda3/envs/movienet/bin/python -I scripts/analysis/score_retrieval_review.py --key results/retrieval_review/key.csv \
      --labels results/retrieval_review/labels.csv --failures results/retrieval_failures/failures.csv --out results/retrieval_review/scores.md

Per kind: share of `same` answers (unsure counts as not same; a second row drops unsure), Wilson 95% CIs.
Uncontrolled estimate (task 9): person-judged hit@1 = h + (1 - h) * p_failure, h = label hit@1 of DINO+CLIP `_fb` on the 6,400 anchors.
Controlled estimate: the rater's `same` rate on failures mixes real same-scene top-1 shots with the rater's own false-same rate (p_far, random
different-scene shots) and misses (p_hit < 1 on true same-scene shots). Solving p_failure = s * p_hit + (1 - s) * p_far for the share s of
failures a person would truly call the same scene (the Rogan-Gladen correction), clipped to [0, 1], gives hit@1 = h + (1 - h) * s.
95% CIs by resampling items within each kind (2,000 resamples, seed 0).
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path[:0] = [str(d) for d in Path(__file__).resolve().parents[1].iterdir() if d.is_dir()]  # python -I drops the script dir from sys.path
from evaluate import md  # noqa: E402
from score_recheck import wilson  # noqa: E402

N_BOOT, SEED = 2000, 0


def estimates(same: dict[str, np.ndarray], h: float) -> dict[str, float]:
    """Shares per kind, the corrected share s and both hit@1 estimates from 0/1 'same' vectors per kind."""
    p = {k: v.mean() for k, v in same.items()}
    s = float(np.clip((p["failure"] - p["far"]) / (p["hit"] - p["far"]), 0, 1)) if p["hit"] > p["far"] else np.nan
    return {**{f"p_{k}": v for k, v in p.items()}, "s": s, "hit1_raw": h + (1 - h) * p["failure"], "hit1_corr": h + (1 - h) * s}


def boot(same: dict[str, np.ndarray], h: float) -> dict[str, tuple[float, float]]:
    rng = np.random.default_rng(SEED)  # one generator before the loop (lesson: a fresh one per draw repeats the same resample)
    draws = [estimates({k: v[rng.integers(0, len(v), len(v))] for k, v in same.items()}, h) for _ in range(N_BOOT)]
    assert draws[0] != draws[1], "two resamples are identical"
    return {k: tuple(np.nanpercentile([d[k] for d in draws], [2.5, 97.5])) for k in draws[0]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--key", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--failures", required=True)
    ap.add_argument("--model", default="mlp_dino_clip_fb")
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()

    k = pd.read_csv(a.key).merge(pd.read_csv(a.labels), on="item", how="left")
    k["human"] = k.human.fillna("")
    assert k.human.isin(["same", "different", "unsure", ""]).all(), f"unexpected answers {set(k.human)}"
    h = float(pd.read_csv(a.failures)[f"{a.model}__hit1"].mean())
    answered = k[k.human != ""]

    rows, ests = [], {}
    for name, d in (("unsure = not same", answered), ("unsure dropped", answered[answered.human != "unsure"])):
        same = {kind: (d.human[d.kind == kind] == "same").to_numpy(float) for kind in ("failure", "hit", "far")}
        e, ci = estimates(same, h), boot(same, h)
        ests[name] = (e, ci)
        for kind, v in same.items():
            lo, hi = wilson(int(v.sum()), len(v))
            rows.append({"rule, kind": f"{name}, {kind}", "answered": len(v), "same": int(v.sum()),
                         "share same": f"{v.mean():.3f} [{max(lo, 0):.3f}, {min(hi, 1):.3f}]"})
    per_kind = pd.DataFrame(rows).set_index("rule, kind")
    unsure = answered.groupby("kind").human.apply(lambda x: f"{(x == 'unsure').mean():.3f}")

    est_rows = []
    for name, (e, ci) in ests.items():
        f = lambda key: f"{e[key]:.3f} [{ci[key][0]:.3f}, {ci[key][1]:.3f}]"  # noqa: E731
        est_rows.append({"rule": name, "corrected share of failures that are the same scene (s)": f("s"),
                         "hit@1 uncontrolled": f("hit1_raw"), "hit@1 corrected": f("hit1_corr")})
    fail = answered[answered.kind == "failure"]
    by_dist = fail.assign(dist=np.where(fail.scene_dist == 1, "adjacent scene", "2+ scenes away")).groupby("dist").human.agg(
        answered="size", same=lambda x: int((x == "same").sum()))
    by_dist["share same"] = (by_dist.same / by_dist.answered).map("{:.3f}".format)

    lines = ["# G2: blind retrieval review with controls (task 13)", "",
             f"Planned in advance (tasks.md 13 G2). {len(k)} items, {len(answered)} answered, one rater, kinds hidden and shuffled: `failure` = anchor + the "
             f"wrong top-1 of DINO+CLIP `_fb`, `hit` = anchor + a correct top-1, `far` = anchor + a random shot 2+ scenes away in the same movie. "
             f"Label hit@1 of DINO+CLIP `_fb` on the 6,400 anchors: {h:.3f}. Corrected share s solves p_failure = s * p_hit + (1 - s) * p_far "
             "(clipped to [0, 1]); CIs: Wilson for shares, 2,000 item resamples within kind for the estimates.", "",
             "## Share answered same, by kind", "", md(per_kind), "", f"Unsure share by kind: {', '.join(f'{i} {v}' for i, v in unsure.items())}.", "",
             "## Person-judged hit@1", "", md(pd.DataFrame(est_rows).set_index("rule")), "",
             "## Failures by scene distance", "", md(by_dist[["answered", "same", "share same"]]), ""]
    a.out.write_text("\n".join(lines))
    print("\n".join(lines[6:]))


if __name__ == "__main__":
    main()
