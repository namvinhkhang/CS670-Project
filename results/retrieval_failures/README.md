# Retrieval failures: what to look at (for the human reviewer)

Model: DINO+CLIP `_fb` (headline of retrieval). Same 6,400 anchors as `results/retrieval.md`. Numbers and my own reading: `failures.md`.

**Sheets of hit@1 failures** (`sheet_first_1.jpg` to `sheet_first_7.jpg`, 40 items, random, seed 0): each row is
blue = the anchor shot, red = the shot the model ranked first (wrong: another scene by the MovieNet labels), green = the best-ranked shot
that IS in the anchor's scene (rank in the caption). Header: scene length, shot gap to the wrong top-1. `sample_first.csv` lists the same
items (item number = `#k` on the sheet). My own categories are in `my_categories.csv`: do not open it until you have labeled all 40.

**What only a person can settle** (fill the `human` column of `sample_first.csv` for ALL 40 items, not only the ones I marked):
- `same` if you would call the red frame the same scene as the blue anchor (the MovieNet label would then be arguable), `different` if not, `unsure` if you cannot tell.
The `same` share is the part of these failures that is label noise, not model error. I found 8 of 40 (`label_doubt`, see `my_categories.csv` after you finish), you may count more or fewer.

**Sheets of low-AP anchors** (`sheet_deep_1.jpg`, `sheet_deep_2.jpg`, 16 anchors with a correct top-1 and AP below 0.3): blue = anchor, then ranks 1 to 6,
green border = in the anchor's scene, red = another scene (`d` = scene distance, `gap` = shots apart). `sample_deep.csv` lists them. Only for reading, no labels needed.
