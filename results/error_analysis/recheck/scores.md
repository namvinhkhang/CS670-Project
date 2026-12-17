# Task 10 recheck (blind second look)

76 items: the 50 sampled errors of `qwen_fb` and 26 correct controls, shuffled, one rater who saw only the two frames (`scripts/analysis/make_recheck_sheet.py`, scored by `scripts/analysis/score_recheck.py`). Intervals are 95% Wilson, p values two-sided Fisher exact. Cells are small, so only large gaps count.

## Scene answer against the label

Disagreement = the rater answered same where the label says different, or different where it says same. Can't tell is left out of that rate.

| group | items | can't tell | disagrees with label |
|---|---|---|---|
| errors | 50 | 10/50 = 0.200 [0.112, 0.330] | 16/40 = 0.400 [0.263, 0.554] |
| controls | 26 | 3/26 = 0.115 [0.040, 0.290] | 2/23 = 0.087 [0.024, 0.268] |
| errors, false same (label 0) | 27 | 5/27 = 0.185 [0.082, 0.367] | 4/22 = 0.182 [0.073, 0.385] |
| errors, missed same (label 1) | 23 | 5/23 = 0.217 [0.097, 0.419] | 12/18 = 0.667 [0.437, 0.837] |
| controls, label 0 | 14 | 2/14 = 0.143 [0.040, 0.399] | 2/12 = 0.167 [0.047, 0.448] |
| controls, label 1 | 12 | 1/12 = 0.083 [0.015, 0.354] | 0/11 = 0.000 [0.000, 0.259] |

Disagreement, errors against controls: 16/40 against 2/23, p = 0.009. Can't tell, errors against controls: p = 0.524.

## Place answer, errors against controls

| kind | n | no_place | same_place | diff_place |
|---|---|---|---|---|
| control | 26 | 4 | 11 | 11 |
| error | 50 | 9 | 11 | 30 |

No place in view: errors 9/50 = 0.180 [0.098, 0.308], controls 4/26 = 0.154 [0.061, 0.335], p = 1.000. A gap means close-ups are over-represented among errors, not just common among all pairs.

## Place against scene

The rater's scene answer follows the place answer (same place and same scene, or different places and different scene) on 46/54 = 0.852 [0.734, 0.923] of the items where both were answered. The place answer matches the label (same place with label same, different places with label different) on 47/63 = 0.746 [0.627, 0.837] of the items with a same or different place answer. The mismatches are the cases where place and scene come apart (the sample is errors plus controls, so these are mechanisms, not population rates):

| place answer | label different | label same |
|---|---|---|
| same_place | 5 | 17 |
| diff_place | 30 | 11 |

## Categories of the 50 errors: recheck against the first by-eye pass

Derived from the rater's answers plus the key (rules in the script docstring). Agreement 23/50 = 0.460 [0.330, 0.596], Cohen's kappa 0.331 (the category set is the same five, but the first pass was one rater who knew the truth, this one is blind).

| category | first pass | recheck | recheck share |
|---|---|---|---|
| close_up | 23 | 9 | 0.18 |
| returning_place | 7 | 2 | 0.04 |
| label_doubt | 5 | 2 | 0.04 |
| unrelated_in_scene | 9 | 10 | 0.20 |
| true_miss | 6 | 27 | 0.54 |

Confusion (rows first pass, columns recheck):

| first pass \ recheck | close_up | returning_place | label_doubt | unrelated_in_scene | true_miss |
|---|---|---|---|---|---|
| close_up | 7 | 0 | 0 | 4 | 12 |
| returning_place | 0 | 2 | 0 | 0 | 5 |
| label_doubt | 0 | 0 | 2 | 0 | 3 |
| unrelated_in_scene | 2 | 0 | 0 | 6 | 1 |
| true_miss | 0 | 0 | 0 | 0 | 6 |

Recheck categories by tier (returning_place and label_doubt are tier-defined, so their tier cells are by construction):

| recheck category | n | far | neighbor | same_scene |
|---|---|---|---|---|
| close_up | 9 | 0 | 3 | 6 |
| returning_place | 2 | 2 | 0 | 0 |
| label_doubt | 2 | 0 | 2 | 0 |
| unrelated_in_scene | 10 | 0 | 0 | 10 |
| true_miss | 27 | 15 | 5 | 7 |
