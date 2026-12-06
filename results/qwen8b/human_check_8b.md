# Human check (task 10)

100 test pairs: same_scene 50, far 25, neighbor 25

## Accuracy against the key

`answered` = can't-tell items dropped, `strict` = can't tell counts as wrong, `both` = only the 75 items both annotators answered (same items for humans and models).

| who | cant_tell | all_answered | all_strict | same_scene_answered | neighbor_answered | far_answered | both_answered_all |
|---|---|---|---|---|---|---|---|
| annotator a | 0.120 | 0.750 | 0.660 | 0.689 | 0.810 | 0.818 | 0.747 |
| annotator b | 0.180 | 0.793 | 0.650 | 0.721 | 0.850 | 0.895 | 0.813 |
| model qwen8b_fb |  | 0.680 | 0.680 | 0.660 | 0.800 | 0.600 | 0.720 |
| model qwen_fb |  | 0.710 | 0.710 | 0.680 | 0.760 | 0.720 | 0.760 |
| model dinov3_clip_fb |  | 0.710 | 0.710 | 0.700 | 0.760 | 0.680 | 0.747 |
| model preds_base_vlm |  | 0.670 | 0.670 | 0.600 | 0.760 | 0.720 | 0.707 |
| model preds_base_vlm4b |  | 0.680 | 0.680 | 0.500 | 0.920 | 0.800 | 0.733 |

## Agreement between the annotators

- exact agreement on 3 answers: 0.710; Cohen's kappa (3 answers) 0.527
- items both answered same/different: 75; kappa on those 0.757, raw agreement 0.880
- can't tell: A 12, B 18, either 25, both 5

## Can't-tell rate by tier

| tier | a | b | n |
|---|---|---|---|
| far | 0.120 | 0.240 | 25 |
| neighbor | 0.160 | 0.200 | 25 |
| same_scene | 0.100 | 0.140 | 50 |

Model cutoffs (val): qwen8b_fb -0.196, qwen_fb -0.077, dinov3_clip_fb -0.189, preds_base_vlm -3.562, preds_base_vlm4b -8.875

Per-tier cells hold 25 to 50 items, so one item moves a cell by 2 to 4 points: ties inside about 0.10 are noise.
