#!/usr/bin/env python3
"""Build the 100-pair human labeling sheet (task 10): a self-contained HTML page plus a hidden answer key.

Usage:
  python3 -I scripts/analysis/make_human_sheet.py --pairs data/pairs.csv --frames frames --out-dir results/human_check [--n 100 --seed 0 --annotators a b]

Picks n test main pairs: half same-scene, half different-scene (a quarter neighbor-scene, a quarter far), at most 3 per movie,
fixed seed. Items are shuffled and numbered 1..n, so the order says nothing about the label. Writes
  <out-dir>/sheet_<id>.html  one page per annotator id (default a and b), the SAME items in the same order so two people can be
                         compared (agreement). Open in a browser; Same / Different / Can't tell per item, answers are kept in the
                         browser (a separate key per id) and "Download labels_<id>.csv" saves item,answer (same, different, cant_tell)
  <out-dir>/img/         copies of the two img_1 frames of every item (named item_XXX_a.jpg / _b.jpg)
  <out-dir>/key.csv      item, pair_id (row of pairs.csv), label, tier: the answer key, DO NOT open it before labeling
The frames are MovieNet images (research license), so check it before making the repo public.
"""
import argparse
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

PAGE = """<!doctype html><meta charset="utf-8"><title>Same scene or not? (annotator %WHO%)</title>
<style>
body{font:16px system-ui,sans-serif;max-width:900px;margin:0 auto;padding:16px;background:#fafafa;color:#222}
.item{background:#fff;border:1px solid #ddd;border-radius:8px;padding:12px;margin:14px 0}
.imgs{display:flex;gap:8px}.imgs img{width:49%;border-radius:4px}
.opts label{margin-right:18px;cursor:pointer}.bar{position:sticky;top:0;background:#fafafa;padding:8px 0;border-bottom:1px solid #ddd}
button{font-size:16px;padding:6px 12px}
</style>
<h2>Same scene or not? <small>annotator %WHO%</small></h2>
<p>Each item shows two frames from one movie. A <b>scene</b> is one continuous stretch of the story in one place and time (as a film editor
would cut it). Choose <b>Same scene</b> if both frames could come from that stretch, <b>Different scene</b> if not, and
<b>Can't tell</b> if you honestly cannot decide from the two frames. Go with your first impression; do not search for the movie.</p>
<div class="bar"><span id="count"></span> <button onclick="save()">Download labels_%ID%.csv</button></div>
%ITEMS%
<script>
const N=%N%, KEY="%KEY%";
const st=JSON.parse(localStorage.getItem(KEY)||"{}");
function upd(){document.getElementById("count").textContent=Object.keys(st).length+" / "+N+" answered  ";}
document.querySelectorAll("input[type=radio]").forEach(r=>{
  if(st[r.name]===r.value)r.checked=true;
  r.onchange=()=>{st[r.name]=r.value;localStorage.setItem(KEY,JSON.stringify(st));upd();};
});
function save(){
  let rows=["item,answer"];for(let i=1;i<=N;i++)rows.push(i+","+(st[i]||""));
  const a=document.createElement("a");a.href=URL.createObjectURL(new Blob([rows.join("\\n")+"\\n"],{type:"text/csv"}));
  a.download="labels_%ID%.csv";a.click();
}
upd();
</script>"""

ITEM = """<div class="item"><b>Item {i}</b><div class="imgs"><img src="img/item_{i:03d}_a.jpg"><img src="img/item_{i:03d}_b.jpg"></div>
<div class="opts"><label><input type="radio" name="{i}" value="same"> Same scene</label>
<label><input type="radio" name="{i}" value="different"> Different scene</label>
<label><input type="radio" name="{i}" value="cant_tell"> Can't tell</label></div></div>"""


def pick(d: pd.DataFrame, n: int, rng: np.random.Generator, per_movie: int = 3) -> pd.DataFrame:
    """n/2 positives, n/4 neighbor negatives, n/4 far negatives, random, at most per_movie pairs per movie over the whole sheet."""
    quota = {"pos": n // 2, "neighbor": n // 4, "far": n - n // 2 - n // 4}
    taken: list[int] = []
    per: dict[str, int] = {}
    for kind, q in quota.items():
        sub = d[(d.label == 1)] if kind == "pos" else d[(d.label == 0) & (d.tier == kind)]
        got = 0
        for idx in rng.permutation(sub.index.to_numpy()):
            m = d.loc[idx, "movie"]
            if per.get(m, 0) >= per_movie:
                continue
            per[m] = per.get(m, 0) + 1
            taken.append(idx)
            got += 1
            if got == q:
                break
        assert got == q, f"not enough {kind} pairs under the per-movie cap"
    return d.loc[taken]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--frames", required=True)
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--annotators", nargs="+", default=["a", "b"], help="one sheet per id, same items")
    a = ap.parse_args()

    d = pd.read_csv(a.pairs)
    d = d[(d.split == "test") & (d.main == 1)]
    rng = np.random.default_rng(a.seed)
    chosen = pick(d, a.n, rng).sample(frac=1, random_state=a.seed)  # shuffle so the order carries no label
    img = a.out_dir / "img"
    img.mkdir(parents=True, exist_ok=True)
    key, items = [], []
    for i, (pid, r) in enumerate(chosen.iterrows(), 1):
        for side, col in (("a", "path_a"), ("b", "path_b")):
            shutil.copyfile(Path(a.frames) / r[col], img / f"item_{i:03d}_{side}.jpg")
        key.append({"item": i, "pair_id": pid, "label": int(r.label), "tier": "same_scene" if r.label == 1 else r.tier})
        items.append(ITEM.format(i=i))
    page = PAGE.replace("%ITEMS%", "\n".join(items)).replace("%N%", str(len(items)))
    for who in a.annotators:
        # the browser shares localStorage between local files, so every annotator needs a key of their own
        (a.out_dir / f"sheet_{who}.html").write_text(
            page.replace("%ID%", who).replace("%WHO%", who.upper()).replace("%KEY%", f"same_scene_labels_{who}"))
    pd.DataFrame(key).to_csv(a.out_dir / "key.csv", index=False)
    k = pd.DataFrame(key)
    print(f"{len(k)} items from {chosen.movie.nunique()} movies; {k.tier.value_counts().to_dict()}; wrote {", ".join(f"sheet_{w}.html" for w in a.annotators)} to {a.out_dir}")


if __name__ == "__main__":
    main()
