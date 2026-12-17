# Task 10 recheck (blind second look)

76 items: the 50 sampled errors of `qwen8b_fb` and 26 correct controls, shuffled, one rater who saw only the two frames (`scripts/analysis/make_recheck_sheet.py`, scored by `scripts/analysis/score_recheck.py`). Intervals are 95% Wilson, p values two-sided Fisher exact. Cells are small, so only large gaps count.

## Scene answer against the label

Disagreement = the rater answered same where the label says different, or different where it says same. Can't tell is left out of that rate.

| group | items | can't tell | disagrees with label |
|---|---|---|---|
| errors | 50 | 8/50 = 0.160 [0.083, 0.285] | 23/42 = 0.548 [0.399, 0.688] |
| controls | 26 | 2/26 = 0.077 [0.021, 0.241] | 2/24 = 0.083 [0.023, 0.258] |
| errors, false same (label 0) | 25 | 6/25 = 0.240 [0.115, 0.434] | 8/19 = 0.421 [0.231, 0.637] |
| errors, missed same (label 1) | 25 | 2/25 = 0.080 [0.022, 0.250] | 15/23 = 0.652 [0.449, 0.812] |
| controls, label 0 | 13 | 0/13 = 0.000 [0.000, 0.228] | 0/13 = 0.000 [0.000, 0.228] |
| controls, label 1 | 13 | 2/13 = 0.154 [0.043, 0.422] | 2/11 = 0.182 [0.051, 0.477] |

Disagreement, errors against controls: 23/42 against 2/24, p = < 0.001. Can't tell, errors against controls: p = 0.479.

## Place answer, errors against controls

| kind | n | no_place | same_place | diff_place |
|---|---|---|---|---|
| control | 26 | 2 | 9 | 15 |
| error | 50 | 5 | 16 | 29 |

No place in view: errors 5/50 = 0.100 [0.043, 0.214], controls 2/26 = 0.077 [0.021, 0.241], p = 1.000. A gap means close-ups are over-represented among errors, not just common among all pairs.

## Place against scene

The rater's scene answer follows the place answer (same place and same scene, or different places and different scene) on 51/65 = 0.785 [0.670, 0.867] of the items where both were answered. The place answer matches the label (same place with label same, different places with label different) on 40/69 = 0.580 [0.462, 0.689] of the items with a same or different place answer. The mismatches are the cases where place and scene come apart (the sample is errors plus controls, so these are mechanisms, not population rates):

| place answer | label different | label same |
|---|---|---|
| same_place | 9 | 16 |
| diff_place | 24 | 20 |

## Categories of the 50 errors, derived from the blind answers

Derived from the rater's answers plus the key (rules in the script docstring). There was no first by-eye pass for these errors.

| category | recheck | recheck share |
|---|---|---|
| close_up | 5 | 0.10 |
| returning_place | 7 | 0.14 |
| label_doubt | 2 | 0.04 |
| unrelated_in_scene | 17 | 0.34 |
| true_miss | 19 | 0.38 |

Recheck categories by tier (returning_place and label_doubt are tier-defined, so their tier cells are by construction):

| recheck category | n | far | neighbor | same_scene |
|---|---|---|---|---|
| close_up | 5 | 0 | 4 | 1 |
| returning_place | 7 | 3 | 4 | 0 |
| label_doubt | 2 | 0 | 2 | 0 |
| unrelated_in_scene | 17 | 0 | 0 | 17 |
| true_miss | 19 | 5 | 7 | 7 |
