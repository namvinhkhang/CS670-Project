# Error analysis (task 10)

50 wrong test predictions of the MLP on Qwen3-VL-Embedding features with the fallbacks (`qwen_fb`, 5-seed mean logit, val cutoff), drawn at random (seed 0, at most 3 per movie) from all errors on the 64 test movies, by `scripts/error_sample.py`. One rater (Claude) sorted them by looking at the two frames, with `results/error_analysis/sheet_*.jpg` open; labels in `results/error_analysis/categories.csv`. A category is a judgment, not a measurement, and the sample is small: a share of 0.10 is 5 items.

## Categories

- `close_up`: close-up or detail with no place in view (hands, objects, faces on blank background, blurred or near-black frames)
- `returning_place`: false same: a different scene in the same place or set (or the same character in similar light)
- `label_doubt`: false same between neighbor scenes that look like one continuous scene, so the label itself is arguable
- `unrelated_in_scene`: missed same: one scene label covers frames of different places or subjects (establishing shot, insert, cutaway)
- `true_miss`: none of the above: the frames show what a person would use, and the model is still wrong

## Counts

| category | n | share | false same | missed same | far | neighbor | same_scene |
|---|---|---|---|---|---|---|---|
| close_up | 23 | 0.46 | 11 | 12 | 8 | 3 | 12 |
| returning_place | 7 | 0.14 | 7 | 0 | 7 | 0 | 0 |
| label_doubt | 5 | 0.10 | 5 | 0 | 0 | 5 | 0 |
| unrelated_in_scene | 9 | 0.18 | 0 | 9 | 0 | 0 | 9 |
| true_miss | 6 | 0.12 | 4 | 2 | 2 | 2 | 2 |

## Readings

- Close-ups with no place in view are the largest group: 23 of 50 (0.46), split 11 false same and 12 missed same, so they hurt in both directions.
  Within the 23, 8 are far negatives, 3 neighbor negatives and 12 same-scene pairs. Near-black or blurred frames are in this group (items 12, 27, 28, 47, 50).
- Missed same-scene pairs with unrelated content (establishing shot, insert, cutaway inside one scene label) are 9 of 50 (0.18). Together with the 12 same-scene
  close-ups, 21 of the 23 missed same-scene pairs in the sample come from frames that show no shared place at all. Only 2 of the 23 are `true_miss` (items 15, 39).
- False same: 7 returning places (0.14, all far negatives) and 5 label-in-doubt neighbor pairs (0.10, all neighbor). These two categories are defined partly
  by the tier, so their tier columns are by construction, not a finding. The model matches set, light and costume across scenes.
- `true_miss` is 6 of 50 (0.12): 4 false same, 2 missed same. Only about an eighth of the errors are cases where the frames carry the usable evidence and the model still fails.
- The sample is one rater and 50 items: 6 versus 7 items is not a difference. The category shares say what kinds of frames cause errors, not how often each kind
  occurs among all frames (a close-up frame may be just as common among correct calls).

## Examples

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
