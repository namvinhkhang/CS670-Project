# Error analysis (task 10)

> Read the section "Recheck, blind" first. The sections "Categories", "Counts", "Readings" and "Examples" are the first pass (one rater who knew the truth). The recheck contradicts its main reading (close-ups as the largest group, 0.46), so quote the recheck numbers, not the first-pass shares.

50 wrong test predictions of the MLP on Qwen3-VL-Embedding features with the fallbacks (`qwen_fb`, 5-seed mean logit, val cutoff), drawn at random (seed 0, at most 3 per movie) from all errors on the 64 test movies, by `scripts/analysis/error_sample.py`. One rater (Claude) sorted them by looking at the two frames, with `results/error_analysis/sheet_*.jpg` open; labels in `results/error_analysis/categories.csv`. A category is a judgment, not a measurement, and the sample is small: a share of 0.10 is 5 items.

## Categories (first pass)

- `close_up`: close-up or detail with no place in view (hands, objects, faces on blank background, blurred or near-black frames)
- `returning_place`: false same: a different scene in the same place or set (or the same character in similar light)
- `label_doubt`: false same between neighbor scenes that look like one continuous scene, so the label itself is arguable
- `unrelated_in_scene`: missed same: one scene label covers frames of different places or subjects (establishing shot, insert, cutaway)
- `true_miss`: none of the above: the frames show what a person would use, and the model is still wrong

## Counts (first pass)

| category | n | share | false same | missed same | far | neighbor | same_scene |
|---|---|---|---|---|---|---|---|
| close_up | 23 | 0.46 | 11 | 12 | 8 | 3 | 12 |
| returning_place | 7 | 0.14 | 7 | 0 | 7 | 0 | 0 |
| label_doubt | 5 | 0.10 | 5 | 0 | 0 | 5 | 0 |
| unrelated_in_scene | 9 | 0.18 | 0 | 9 | 0 | 0 | 9 |
| true_miss | 6 | 0.12 | 4 | 2 | 2 | 2 | 2 |

## Readings (first pass, superseded by the recheck below)

- Close-ups with no place in view are the largest group: 23 of 50 (0.46), split 11 false same and 12 missed same, so they hurt in both directions.
  Within the 23, 8 are far negatives, 3 neighbor negatives and 12 same-scene pairs. Near-black or blurred frames are in this group (items 12, 27, 28, 47, 50).
- Missed same-scene pairs with unrelated content (establishing shot, insert, cutaway inside one scene label) are 9 of 50 (0.18). Together with the 12 same-scene
  close-ups, 21 of the 23 missed same-scene pairs in the sample come from frames that show no shared place at all. Only 2 of the 23 are `true_miss` (items 15, 39).
- False same: 7 returning places (0.14, all far negatives) and 5 label-in-doubt neighbor pairs (0.10, all neighbor). These two categories are defined partly
  by the tier, so their tier columns are by construction, not a finding. The model matches set, light and costume across scenes.
- `true_miss` is 6 of 50 (0.12): 4 false same, 2 missed same. Only about an eighth of the errors are cases where the frames carry the usable evidence and the model still fails.
- The sample is one rater and 50 items: 6 versus 7 items is not a difference. The category shares say what kinds of frames cause errors, not how often each kind
  occurs among all frames (a close-up frame may be just as common among correct calls).

## Recheck, blind (second pass)

The first pass above was one rater who knew the truth. A blind recheck (`results/error_analysis/recheck/scores.md`, `scripts/analysis/score_recheck.py`) showed the same 50 errors mixed with 26 correct controls, two frames per item, and asked scene (same, different, can't tell) and place (no place, same place, different places). Descriptive, one rater.

| category | first pass | recheck | recheck share |
|---|---|---|---|
| close_up | 23 | 9 | 0.18 |
| returning_place | 7 | 2 | 0.04 |
| label_doubt | 5 | 2 | 0.04 |
| unrelated_in_scene | 9 | 10 | 0.20 |
| true_miss | 6 | 27 | 0.54 |

- Agreement with the first pass 23/50 = 0.460, Cohen's kappa 0.331. The first pass should not be quoted as the category split.
- No place in view: errors 9/50 = 0.180, controls 4/26 = 0.154. No gap between errors and correct calls was detected (p = 1.000, 26 controls), so "close-ups cause the errors" is not supported.
- Label doubt, measured by the rater's scene answer opposite to the label: errors 16/40 = 0.400 [0.263, 0.554] against controls 2/23 = 0.087 [0.024, 0.268] (p = 0.009).
  The gap is in missed-same errors (12/18 = 0.667, controls with label 1: 0/11). False-same errors are 4/22 = 0.182, level with controls (2/12 = 0.167). The derived `label_doubt` category (2) misses this, it is defined only for false same on neighbor pairs.
- True_miss 27 is 20 false same on frames the rater called different places (16 also a different scene) and 7 missed same. The rater saw different places on 20 of the 27 false-same errors, and different places plus a different scene on 16 of them (16/50 = 0.32 of all errors), so for these the label holds and the model is wrong.
- Why the rater answered "different" on the 12 missed-same errors (own account): 5 guesses on frames with no usable evidence (blur, close-up, "cannot imagine a sequence"), 6 a visible change read as a scene change (indoor to outside, walls, clothing, characters), 1 toss-up. The 16/40 rate is therefore an upper bound on label doubt.
- Place against scene: the scene answer follows the place answer on 46/54 = 0.852 items, the place answer matches the label on 47/63 = 0.746. The label disagrees with the place answer on 16 items (same scene in different places 11, different scene in the same place 5).
  The errors sit where place and scene come apart, and a person judging by place fails there too. Errors plus controls, so a mechanism, not a rate.
- Color lure on all test errors (`results/false_same_color.md`, `scripts/evaluation/false_same_color.py`): false-same errors have somewhat higher histogram similarity than correct negatives (AUC 0.645 [0.627, 0.665] neighbor, 0.606 [0.585, 0.629] far), and the histogram baseline gets 0.507 (neighbor) and 0.631 (far) of them right. Of the 20 sampled false-same errors the rater called different places, 6 are above the histogram cutoff (median color similarity 0.310). Color explains part of the false-same errors, not most. Across all 17 models the lure is weakest for CLIP and Qwen (neighbor 0.623 to 0.645) and strongest for DINO and DINO cosine (0.704 to 0.717); see `results/false_same_color.md`.

## Examples (first pass categories and item numbers)

### close_up (items 36, 13, 37)

![close_up](error_analysis/examples_close_up.jpg)

### returning_place (items 10, 7, 9)

![returning_place](error_analysis/examples_returning_place.jpg)

### label_doubt (items 18, 1, 2)

![label_doubt](error_analysis/examples_label_doubt.jpg)

### unrelated_in_scene (items 31, 24, 20)

![unrelated_in_scene](error_analysis/examples_unrelated_in_scene.jpg)

### true_miss (items 3, 15, 39)

![true_miss](error_analysis/examples_true_miss.jpg)
