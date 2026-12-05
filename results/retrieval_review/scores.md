# G2: blind retrieval review with controls (task 13)

Planned in advance (tasks.md 13 G2). 80 items, 80 answered, one rater, kinds hidden and shuffled: `failure` = anchor + the wrong top-1 of DINO+CLIP `_fb`, `hit` = anchor + a correct top-1, `far` = anchor + a random shot 2+ scenes away in the same movie. Label hit@1 of DINO+CLIP `_fb` on the 6,400 anchors: 0.748. Corrected share s solves p_failure = s * p_hit + (1 - s) * p_far (clipped to [0, 1]); CIs: Wilson for shares, 2,000 item resamples within kind for the estimates.

## Share answered same, by kind

| rule, kind | answered | same | share same |
|---|---|---|---|
| unsure = not same, failure | 40 | 23 | 0.575 [0.422, 0.715] |
| unsure = not same, hit | 20 | 19 | 0.950 [0.764, 0.991] |
| unsure = not same, far | 20 | 1 | 0.050 [0.009, 0.236] |
| unsure dropped, failure | 31 | 23 | 0.742 [0.568, 0.863] |
| unsure dropped, hit | 19 | 19 | 1.000 [0.832, 1.000] |
| unsure dropped, far | 18 | 1 | 0.056 [0.010, 0.258] |

Unsure share by kind: failure 0.225, far 0.100, hit 0.050.

## Person-judged hit@1

| rule | corrected share of failures that are the same scene (s) | hit@1 uncontrolled | hit@1 corrected |
|---|---|---|---|
| unsure = not same | 0.583 [0.389, 0.778] | 0.893 [0.855, 0.931] | 0.895 [0.846, 0.944] |
| unsure dropped | 0.727 [0.548, 0.884] | 0.935 [0.894, 0.976] | 0.931 [0.886, 0.971] |

## Failures by scene distance

| dist | answered | same | share same |
|---|---|---|---|
| 2+ scenes away | 33 | 17 | 0.515 |
| adjacent scene | 7 | 6 | 0.857 |
