# Retrieval failures of `mlp_dino_clip_fb` (task 9 follow-up)

Same 6400 anchors as `results/retrieval.md`. hit@1 failures: 1612 (0.252). Scene distance: 0 = same scene, 1 = adjacent scene (index +-1), 2+ = far. `chance` is the share of the anchor's own pool in that class.

## Where the top-1 comes from, all anchors

| class | top-1 share | chance |
|---|---|---|
| same scene | 0.748 | 0.034 |
| adjacent scene | 0.037 | 0.023 |
| far scene | 0.215 | 0.943 |

## Composition of the top 10 (mean over anchors)

| class | top 10 | chance |
|---|---|---|
| same scene | 0.492 | 0.034 |
| adjacent scene | 0.044 | 0.023 |
| far scene | 0.464 | 0.943 |

Distinct scenes in the top 10: mean 4.14, median 4.

## hit@1 failures only

- top-1 from an adjacent scene: 0.148, from a far scene: 0.852
- shot gap between anchor and wrong top-1: median 157, share within 10 shots 0.115, share over 100 shots 0.583
- rank of the first scene mate: median 5, in the top 10 0.633, in the top 100 0.921

## hit@1 failure rate by number of scene mates

| scene mates | anchors | hit@1 failure rate |
|---|---|---|
| 1 | 120 | 0.858 |
| 2-4 | 339 | 0.637 |
| 5-9 | 625 | 0.429 |
| 10+ | 5316 | 0.193 |

## By eye: 40 random hit@1 failures (one rater, `sample_first.csv`, sheets `sheet_first_*.jpg`)

Categories, by what explains why the wrong shot beat the scene mates (primary only): `recurring_element` = the same character, prop, set or reused footage appears in another scene; `label_doubt` = the wrong top-1 would plausibly be the same scene to a person (same place and moment, close in time); `lookalike` = similar color, light or composition but a different subject; `no_place` = the anchor itself shows no place (dark frame, title card, object close-up); `scene_diverse` = the first scene mate ranks 35 or worse (35, 275, 524, 1,253) and looks nothing like the anchor (the scene's own shots are visually unrelated).

| category | n | adjacent scene | far scene | median gap | median rank of first scene mate |
|---|---|---|---|---|---|
| recurring_element | 14 | 1 | 13 | 192 | 3 |
| label_doubt | 8 | 4 | 4 | 10 | 7 |
| lookalike | 9 | 1 | 8 | 545 | 4 |
| no_place | 5 | 0 | 5 | 1265 | 3 |
| scene_diverse | 4 | 0 | 4 | 268 | 399 |

- hit@1 failures with the wrong top-1 within 20 shots of the anchor: 0.203; within 20 shots and at most 3 scenes away: 0.182

## Human second look at the same 40 items (answers in `sample_first.csv`, one annotator, blind to my categories)

Question per item: is the red frame the same scene as the blue anchor? Answers: same 19, different 11, unsure 10 of 40.
Share `same`: 0.475 (95% CI 0.315 to 0.639, Clopper-Pearson); same or unsure: 0.725 (0.561 to 0.854).

| category (mine) | different | same | unsure | n |
|---|---|---|---|---|
| recurring_element | 3 | 7 | 4 | 14 |
| label_doubt | 1 | 6 | 1 | 8 |
| lookalike | 3 | 4 | 2 | 9 |
| no_place | 2 | 1 | 2 | 5 |
| scene_diverse | 2 | 1 | 1 | 4 |

- I called 8 items label in doubt, the annotator called 6 of them `same`. Of my other 32 items the annotator called 13 `same`, so my by-eye count missed most of what a person reads as the same scene. Kappa between my label-in-doubt call and the annotator's `same`: 0.227.
- The `same` calls are not limited to adjacent scenes: 16 of the 34 far-scene items were called `same` against 3 of 6 adjacent-scene items. Median shot gap to the wrong top-1: same 106, different 295, unsure 445.
- Rough effect on the retrieval headline, top-1 only: hit@1 is 0.748 by the MovieNet labels (DINO+CLIP `_fb`, shot-weighted). If the share of failures a person calls the same scene were 0.475, a person-judged hit@1 would be about 0.868 (0.827 to 0.909 from the interval above; 0.931 if every `unsure` also counted). One annotator, 40 items, top-1 only, no statement about mAP.
- Reading: many wrong top-1 shots are frames of the same place or set that the annotator accepts as the same scene, including three `same` calls more than 1,000 shots away (items 12, 22, 26). This touches the open instructor question (same scene segment or same physical place): the calls are consistent with judging by place, the labels judge by segment. I did not ask the annotator which they used.
