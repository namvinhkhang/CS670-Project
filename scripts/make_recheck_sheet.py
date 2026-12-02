#!/usr/bin/env python3
"""Blind recheck sheet for the task 10 error analysis: the 50 sampled errors of qwen_fb mixed with correct control pairs.

Usage:
  /home/jerry/miniconda3/envs/movienet/bin/python -I scripts/make_recheck_sheet.py --pairs data/pairs.csv --frames frames \
      --sample results/error_analysis/sample.csv --model "results/preds_qwen_fb_?.csv" --out-dir results/error_analysis/recheck

Why: the first sheets (`sheet_*.jpg`) print the truth in the header and the categories were set by one rater who knew it. Here the rater sees only
two frames per item, errors and correct controls shuffled together (controls: same tier mix, half as many, correct at the val cutoff, <= 3 per movie).
Per item two truth-free answers:
  scene  same / different / cant_tell      (is it one scene?)
  place  no_place / same_place / diff_place (a frame with no place in view, both show the same place or set, both show different places)
The categories are derived afterwards from these answers plus the key (score_recheck, not written yet), with the rules:
  place == no_place                                  -> close_up
  key label 0 (model said same):  place == diff_place -> true_miss
                                  place == same_place -> label_doubt if scene == same and tier == neighbor, else returning_place
  key label 1 (model said different): place == diff_place -> unrelated_in_scene ; place == same_place -> true_miss
Writes sheet_recheck.html, img/ and key_recheck.csv (item, pair_id, kind error|control, orig_item, label, tier): DO NOT open the key before labeling.
"""
import argparse
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate import load_model  # noqa: E402  (python -I drops the script dir from sys.path)

SEED, PER_MOVIE = 1, 3  # seed differs from the error sample (0) so controls are not tied to it

PAGE = """<!doctype html><meta charset="utf-8"><title>Same scene? Second look</title>
<style>
body{font:16px system-ui,sans-serif;max-width:900px;margin:0 auto;padding:16px;background:#fafafa;color:#222}
.item{background:#fff;border:1px solid #ddd;border-radius:8px;padding:12px;margin:14px 0}
.imgs{display:flex;gap:8px}.imgs img{width:49%;border-radius:4px}
.q{margin-top:6px}.q label{margin-right:16px;cursor:pointer}.bar{position:sticky;top:0;background:#fafafa;padding:8px 0;border-bottom:1px solid #ddd}
button{font-size:16px;padding:6px 12px}
</style>
<h2>Same scene? Second look</h2>
<p>Each item shows two frames from one movie. A <b>scene</b> is one continuous stretch of the story in one place and time. Answer both questions
with your first impression. Do not search for the movie.</p>
<ol><li><b>Scene:</b> could both frames come from one scene? Same / Different / Can't tell.</li>
<li><b>Place:</b> <i>No place</i> if at least one frame shows no place (close-up, a hand or object, a face on a blank background, blurred or near-black);
<i>Same place</i> if both show a place and it looks like the same place or set (even if it may be a different scene);
<i>Different places</i> if both show a place and the places or sets differ.</li></ol>
<div class="bar"><span id="count"></span> <button onclick="save()">Download labels_recheck.csv</button></div>
%ITEMS%
<script>
const N=%N%, KEY="recheck_labels";
const st=JSON.parse(localStorage.getItem(KEY)||"{}");
function upd(){document.getElementById("count").textContent=Object.keys(st).filter(k=>k.startsWith("s")&&st["p"+k.slice(1)]).length+" / "+N+" complete  ";}
document.querySelectorAll("input[type=radio]").forEach(r=>{
  if(st[r.name]===r.value)r.checked=true;
  r.onchange=()=>{st[r.name]=r.value;localStorage.setItem(KEY,JSON.stringify(st));upd();};
});
function save(){
  let rows=["item,scene,place"];for(let i=1;i<=N;i++)rows.push(i+","+(st["s"+i]||"")+","+(st["p"+i]||""));
  const a=document.createElement("a");a.href=URL.createObjectURL(new Blob([rows.join("\\n")+"\\n"],{type:"text/csv"}));
  a.download="labels_recheck.csv";a.click();
}
upd();
</script>"""

ITEM = """<div class="item"><b>Item {i}</b><div class="imgs"><img src="img/item_{i:03d}_a.jpg"><img src="img/item_{i:03d}_b.jpg"></div>
<div class="q">Scene: <label><input type="radio" name="s{i}" value="same"> Same</label>
<label><input type="radio" name="s{i}" value="different"> Different</label>
<label><input type="radio" name="s{i}" value="cant_tell"> Can't tell</label></div>
<div class="q">Place: <label><input type="radio" name="p{i}" value="no_place"> No place</label>
<label><input type="radio" name="p{i}" value="same_place"> Same place</label>
<label><input type="radio" name="p{i}" value="diff_place"> Different places</label></div></div>"""


def tier_of(d: pd.DataFrame) -> pd.Series:
    """Tier as the first sheets name it: same_scene for positives, else neighbor or far."""
    return d.tier.where(d.label == 0, "same_scene")


def controls(d: pd.DataFrame, correct: np.ndarray, errs: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Correctly predicted test main pairs, half the error count per tier, at most PER_MOVIE per movie, never a sampled error."""
    pool = d[correct & ~d.index.isin(errs.pair_id)].assign(tier=lambda x: tier_of(x))
    per: dict[str, int] = {}
    taken: list[int] = []
    for tier, n_err in errs.tier.value_counts().items():
        quota, got = -(-n_err // 2), 0  # ceil(n/2)
        for idx in rng.permutation(pool.index[pool.tier == tier].to_numpy()):
            m = pool.loc[idx, "movie"]
            if per.get(m, 0) >= PER_MOVIE:
                continue
            per[m] = per.get(m, 0) + 1
            taken.append(idx)
            got += 1
            if got == quota:
                break
        assert got == quota, f"not enough correct {tier} pairs"
    return pool.loc[taken]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--frames", required=True)
    ap.add_argument("--sample", required=True, help="results/error_analysis/sample.csv (the 50 errors)")
    ap.add_argument("--model", required=True)
    ap.add_argument("--out-dir", required=True, type=Path)
    a = ap.parse_args()

    d = pd.read_csv(a.pairs)
    errs = pd.read_csv(a.sample)
    _, sc = load_model(f"m={a.model}", len(d))
    v = ((d.split == "val") & (d.main == 1)).to_numpy() & ~np.isnan(sc)
    fpr, tpr, thr = roc_curve(d.label[v], sc[v])
    cut = float(thr[np.argmax(tpr - fpr)])
    test_main = ((d.split == "test") & (d.main == 1)).to_numpy() & ~np.isnan(sc)
    pred_same = sc >= cut
    wrong = pred_same != (d.label == 1).to_numpy()
    assert set(errs.pair_id) <= set(d.index[test_main & wrong]), "sample.csv has pairs that are not errors at this cutoff"

    ctl = controls(d, test_main & ~wrong, errs, np.random.default_rng(SEED))
    rows = pd.concat([
        pd.DataFrame({"pair_id": errs.pair_id, "kind": "error", "orig_item": errs["item"], "label": errs.label, "tier": errs.tier,
                      "path_a": errs.path_a, "path_b": errs.path_b}),
        pd.DataFrame({"pair_id": ctl.index, "kind": "control", "orig_item": 0, "label": ctl.label, "tier": ctl.tier,
                      "path_a": ctl.path_a.to_numpy(), "path_b": ctl.path_b.to_numpy()}),
    ]).sample(frac=1, random_state=SEED).reset_index(drop=True)  # shuffle: the order says nothing about error or control
    rows.insert(0, "item", np.arange(1, len(rows) + 1))

    img = a.out_dir / "img"
    img.mkdir(parents=True, exist_ok=True)
    for r in rows.itertuples():
        for side, p in (("a", r.path_a), ("b", r.path_b)):
            shutil.copyfile(Path(a.frames) / p, img / f"item_{r.item:03d}_{side}.jpg")
    page = PAGE.replace("%ITEMS%", "\n".join(ITEM.format(i=i) for i in rows["item"])).replace("%N%", str(len(rows)))
    (a.out_dir / "sheet_recheck.html").write_text(page)
    rows[["item", "pair_id", "kind", "orig_item", "label", "tier"]].to_csv(a.out_dir / "key_recheck.csv", index=False)
    print(f"cutoff {cut:.3f}; {len(rows)} items ({int((rows.kind == 'error').sum())} errors, {int((rows.kind == 'control').sum())} controls) "
          f"from {len(set(d.movie[rows.pair_id]))} movies; tiers {rows.tier.value_counts().to_dict()}; wrote sheet_recheck.html to {a.out_dir}")


if __name__ == "__main__":
    main()
