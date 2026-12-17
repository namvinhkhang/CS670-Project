#!/usr/bin/env python3
"""Task 13 G2: blind human review of retrieval top-1 shots, with controls.

Usage:
  /home/jerry/miniconda3/envs/movienet/bin/python -I scripts/analysis/make_retrieval_review.py --failures results/retrieval_failures/failures.csv \
      --pool data/retrieval_shots.csv --exclude results/retrieval_failures/sample_first.csv --frames frames --out-dir results/retrieval_review

Why: the task 9 review showed only hit@1 failures, with the truth on the sheet, so its `same` share (19 of 40) has no reference: a lenient
rater says `same` to many pairs anyway. Here the rater sees anchor + candidate pairs of three hidden kinds, shuffled together:
  failure  anchor + the wrong top-1 shot of DINO+CLIP `_fb` (another scene by the labels), new anchors (the 40 reviewed ones excluded)
  hit      anchor + a correct top-1 shot (same scene by the labels): how often a person confirms a true same-scene pair
  far      anchor + a random pool shot from a scene at least 2 scenes away in the same movie: how often a person says `same` to a random
           different-scene shot
Per kind at most PER_MOVIE items per movie; anchors are the 6,400 of results/retrieval.md. One question per item (same / different / unsure).
Writes sheet.html, img/ and key.csv (item, kind, movie, anchor and candidate shot, scene distance): DO NOT open the key before labeling.
"""
import argparse
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

SEED, PER_MOVIE = 2, 2  # seed differs from the task 9 sample (0) and the recheck (1)
N_KIND = {"failure": 40, "hit": 20, "far": 20}
MODEL = "mlp_dino_clip_fb"

PAGE = """<!doctype html><meta charset="utf-8"><title>Same scene? Retrieval review</title>
<style>
body{font:16px system-ui,sans-serif;max-width:900px;margin:0 auto;padding:16px;background:#fafafa;color:#222}
.item{background:#fff;border:1px solid #ddd;border-radius:8px;padding:12px;margin:14px 0}
.imgs{display:flex;gap:8px}.imgs img{width:49%;border-radius:4px}
.q{margin-top:6px}.q label{margin-right:16px;cursor:pointer}.bar{position:sticky;top:0;background:#fafafa;padding:8px 0;border-bottom:1px solid #ddd}
button{font-size:16px;padding:6px 12px}
</style>
<h2>Same scene? Retrieval review</h2>
<p>Each item shows two frames from one movie: a query frame (left) and a frame a search returned for it (right). A <b>scene</b> is one continuous
stretch of the story in one place and time. Would you call the right frame the same scene as the left one? Answer with your first impression,
<i>Unsure</i> if you cannot tell. Do not search for the movie. Answers are kept in this browser until you download them.</p>
<div class="bar"><span id="count"></span> <button onclick="save()">Download labels.csv</button></div>
%ITEMS%
<script>
const N=%N%, KEY="retrieval_review_labels";
const st=JSON.parse(localStorage.getItem(KEY)||"{}");
function upd(){document.getElementById("count").textContent=Object.keys(st).length+" / "+N+" answered  ";}
document.querySelectorAll("input[type=radio]").forEach(r=>{
  if(st[r.name]===r.value)r.checked=true;
  r.onchange=()=>{st[r.name]=r.value;localStorage.setItem(KEY,JSON.stringify(st));upd();};
});
function save(){
  let rows=["item,human"];for(let i=1;i<=N;i++)rows.push(i+","+(st["s"+i]||""));
  const a=document.createElement("a");a.href=URL.createObjectURL(new Blob([rows.join("\\n")+"\\n"],{type:"text/csv"}));
  a.download="labels.csv";a.click();
}
upd();
</script>"""

ITEM = """<div class="item"><b>Item {i}</b><div class="imgs"><img src="img/item_{i:03d}_a.jpg"><img src="img/item_{i:03d}_b.jpg"></div>
<div class="q"><label><input type="radio" name="s{i}" value="same"> Same scene</label>
<label><input type="radio" name="s{i}" value="different"> Different scene</label>
<label><input type="radio" name="s{i}" value="unsure"> Unsure</label></div></div>"""


def take(cands: pd.DataFrame, n: int, rng: np.random.Generator) -> pd.DataFrame:
    """n random rows, at most PER_MOVIE per movie."""
    per: dict[str, int] = {}
    idx: list[int] = []
    for i in rng.permutation(cands.index.to_numpy()):
        m = cands.at[i, "movie"]
        if per.get(m, 0) < PER_MOVIE:
            per[m] = per.get(m, 0) + 1
            idx.append(i)
            if len(idx) == n:
                return cands.loc[idx]
    raise AssertionError(f"only {len(idx)} candidates for {n} items")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--failures", required=True, help="results/retrieval_failures/failures.csv (one row per anchor)")
    ap.add_argument("--pool", required=True, help="data/retrieval_shots.csv")
    ap.add_argument("--exclude", required=True, help="anchors already reviewed (sample_first.csv)")
    ap.add_argument("--frames", required=True)
    ap.add_argument("--out-dir", required=True, type=Path)
    a = ap.parse_args()

    f = pd.read_csv(a.failures)
    pool = pd.read_csv(a.pool)
    seen = pd.read_csv(a.exclude)
    rng = np.random.default_rng(SEED)
    fresh = f[~f.set_index(["movie", "shot"]).index.isin(seen.set_index(["movie", "shot"]).index)]
    assert len(f) - len(fresh) == len(seen), "every excluded anchor must be one of the anchors"

    fail = take(fresh[fresh[f"{MODEL}__hit1"] == 0], N_KIND["failure"], rng).assign(kind="failure", cand_shot=lambda x: x.top1_shot)
    hit = take(fresh[fresh[f"{MODEL}__hit1"] == 1], N_KIND["hit"], rng).assign(kind="hit", cand_shot=lambda x: x.top1_shot)
    assert (fail.top1_scene != fail.scene).all() and (hit.top1_scene == hit.scene).all(), "hit1 flag disagrees with the top-1 scene"
    # far control: random anchors (not already used), one random pool shot at least 2 scenes away in the same movie
    used = set(zip(fail.movie, fail.shot)) | set(zip(hit.movie, hit.shot))
    far = take(fresh[[(m, s) not in used for m, s in zip(fresh.movie, fresh.shot)]], N_KIND["far"], rng).assign(kind="far")
    far["cand_shot"] = [rng.choice(pool.shot[(pool.movie == m) & ((pool.scene - sc).abs() >= 2)].to_numpy()) for m, sc in zip(far.movie, far.scene)]

    rows = pd.concat([fail, hit, far])[["kind", "movie", "shot", "scene", "cand_shot"]]
    scene_of = pool.set_index(["movie", "shot"]).scene
    rows["cand_scene"] = scene_of.loc[list(zip(rows.movie, rows.cand_shot))].to_numpy()
    rows["scene_dist"] = (rows.cand_scene - rows.scene).abs()
    rows = rows.sample(frac=1, random_state=SEED).reset_index(drop=True)  # shuffle: the order says nothing about the kind
    rows.insert(0, "item", np.arange(1, len(rows) + 1))

    path_of = pool.set_index(["movie", "shot"]).path_a
    img = a.out_dir / "img"
    img.mkdir(parents=True, exist_ok=True)
    for r in rows.itertuples():
        for side, shot in (("a", r.shot), ("b", r.cand_shot)):
            shutil.copyfile(Path(a.frames) / path_of.loc[(r.movie, shot)], img / f"item_{r.item:03d}_{side}.jpg")
    page = PAGE.replace("%ITEMS%", "\n".join(ITEM.format(i=i) for i in rows["item"])).replace("%N%", str(len(rows)))
    (a.out_dir / "sheet.html").write_text(page)
    rows.to_csv(a.out_dir / "key.csv", index=False)
    print(f"{len(rows)} items {rows.kind.value_counts().to_dict()} from {rows.movie.nunique()} movies; "
          f"scene distance of failures: adjacent {int((rows.scene_dist[rows.kind == 'failure'] == 1).sum())}; wrote {a.out_dir / 'sheet.html'}")


if __name__ == "__main__":
    main()
