# Task 14: person blackout with DINOv3 (test)

33,268 test main pairs, 64 movies, 5-seed mean logits, drops are variant minus original on the same pairs, 95% CIs resample the test movies (1,000 resamples). Person boxes come from torchvision Faster R-CNN (COCO, score >= 0.5, run at 480 px on `img_1`). `pre_*`: the model trained on original frames, scored on altered frames. `re_*`: a model retrained (same frozen setting) on altered frames. Modes: `person` all detected people black; `largest` only the largest person black; `keep` only the people kept, the background black; `*_shift` is the area-matched control of the mode before it: the same mask moved by a random wrap-around offset (it can still land on people). Frames without a detected person are identical in all conditions.

On the 64 test movies, 33021 of 37430 shots (88.2%) have at least one detected person at score >= 0.5. On those shots the fraction of the frame that is black (removed) is, per mode, person: mean 55.9%, median 58.0%, 90th percentile 91.1%; random: mean 51.0%, median 53.0%, 90th percentile 80.6%; person_shift: mean 55.9%, median 58.0%, 90th percentile 91.1%; largest: mean 43.3%, median 43.2%, 90th percentile 75.0%; largest_shift: mean 43.3%, median 43.2%, 90th percentile 75.0%; keep: mean 44.1%, median 42.0%, 90th percentile 83.7%; keep_shift: mean 44.1%, median 42.0%, 90th percentile 83.7%. (`random` boxes can overlap each other, so their union is smaller than the person boxes; the `_shift` controls move the same mask and keep the area exactly. For `keep*` modes the black part is the background.)

## Pretrained model on altered frames: balanced accuracy drop, all test pairs

| model | original bal | pre_person | pre_random | pre_person_shift | pre_largest | pre_largest_shift | pre_keep | pre_keep_shift |
|---|---|---|---|---|---|---|---|---|
| DINOv3 plain | 0.750 | -0.067 [-0.073, -0.060] | -0.040 [-0.045, -0.035] | -0.065 [-0.071, -0.058] | -0.037 [-0.043, -0.031] | -0.034 [-0.038, -0.029] | -0.037 [-0.042, -0.033] | -0.038 [-0.044, -0.033] |
| DINOv3 fallback (_fb) | 0.763 | -0.066 [-0.073, -0.059] | -0.041 [-0.047, -0.035] | -0.064 [-0.070, -0.057] | -0.038 [-0.042, -0.033] | -0.033 [-0.038, -0.029] | -0.037 [-0.042, -0.032] | -0.041 [-0.046, -0.035] |
| DINOv3+CLIP plain | 0.752 | -0.069 [-0.075, -0.062] | -0.047 [-0.052, -0.042] | -0.068 [-0.074, -0.061] | -0.045 [-0.050, -0.040] | -0.036 [-0.041, -0.031] | -0.037 [-0.043, -0.032] | -0.041 [-0.046, -0.035] |
| DINOv3+CLIP fallback (_fb) | 0.767 | -0.083 [-0.090, -0.077] | -0.061 [-0.066, -0.055] | -0.076 [-0.082, -0.069] | -0.054 [-0.060, -0.048] | -0.045 [-0.050, -0.041] | -0.040 [-0.045, -0.035] | -0.051 [-0.058, -0.045] |

## Pretrained model on altered frames: ROC-AUC drop, all test pairs

| model | original auc | pre_person | pre_random | pre_person_shift | pre_largest | pre_largest_shift | pre_keep | pre_keep_shift |
|---|---|---|---|---|---|---|---|---|
| DINOv3 plain | 0.828 | -0.078 [-0.085, -0.071] | -0.045 [-0.051, -0.040] | -0.076 [-0.083, -0.069] | -0.043 [-0.049, -0.038] | -0.040 [-0.044, -0.036] | -0.042 [-0.045, -0.038] | -0.042 [-0.046, -0.038] |
| DINOv3 fallback (_fb) | 0.840 | -0.073 [-0.080, -0.067] | -0.042 [-0.047, -0.037] | -0.071 [-0.078, -0.065] | -0.039 [-0.044, -0.034] | -0.037 [-0.041, -0.033] | -0.040 [-0.043, -0.036] | -0.041 [-0.045, -0.037] |
| DINOv3+CLIP plain | 0.833 | -0.086 [-0.093, -0.079] | -0.059 [-0.064, -0.053] | -0.082 [-0.089, -0.076] | -0.052 [-0.057, -0.046] | -0.045 [-0.050, -0.042] | -0.045 [-0.049, -0.041] | -0.048 [-0.053, -0.043] |
| DINOv3+CLIP fallback (_fb) | 0.845 | -0.096 [-0.103, -0.089] | -0.067 [-0.072, -0.062] | -0.087 [-0.094, -0.081] | -0.058 [-0.063, -0.053] | -0.047 [-0.051, -0.043] | -0.042 [-0.046, -0.038] | -0.053 [-0.058, -0.048] |

## Model retrained on altered frames: balanced accuracy drop, all test pairs

| model | original bal | re_person | re_random | re_person_shift | re_largest | re_largest_shift | re_keep | re_keep_shift |
|---|---|---|---|---|---|---|---|---|
| DINOv3 plain | 0.750 | -0.036 [-0.041, -0.030] | -0.021 [-0.026, -0.016] | -0.042 [-0.048, -0.037] | -0.019 [-0.024, -0.014] | -0.024 [-0.028, -0.020] | -0.025 [-0.029, -0.020] | -0.027 [-0.031, -0.022] |
| DINOv3 fallback (_fb) | 0.763 | -0.039 [-0.045, -0.033] | -0.024 [-0.029, -0.019] | -0.044 [-0.050, -0.038] | -0.023 [-0.028, -0.018] | -0.025 [-0.030, -0.019] | -0.023 [-0.028, -0.018] | -0.028 [-0.032, -0.023] |
| DINOv3+CLIP plain | 0.752 | -0.037 [-0.043, -0.031] | -0.023 [-0.027, -0.018] | -0.047 [-0.052, -0.041] | -0.022 [-0.027, -0.017] | -0.027 [-0.032, -0.023] | -0.025 [-0.029, -0.020] | -0.026 [-0.031, -0.021] |
| DINOv3+CLIP fallback (_fb) | 0.767 | -0.039 [-0.045, -0.034] | -0.028 [-0.033, -0.023] | -0.046 [-0.052, -0.041] | -0.025 [-0.030, -0.020] | -0.026 [-0.030, -0.022] | -0.024 [-0.029, -0.020] | -0.027 [-0.033, -0.022] |

## Model retrained on altered frames: ROC-AUC drop, all test pairs

| model | original auc | re_person | re_random | re_person_shift | re_largest | re_largest_shift | re_keep | re_keep_shift |
|---|---|---|---|---|---|---|---|---|
| DINOv3 plain | 0.828 | -0.040 [-0.045, -0.034] | -0.024 [-0.028, -0.020] | -0.051 [-0.056, -0.046] | -0.024 [-0.027, -0.020] | -0.029 [-0.032, -0.026] | -0.025 [-0.028, -0.022] | -0.027 [-0.030, -0.023] |
| DINOv3 fallback (_fb) | 0.840 | -0.040 [-0.045, -0.035] | -0.025 [-0.029, -0.021] | -0.048 [-0.052, -0.043] | -0.023 [-0.027, -0.019] | -0.028 [-0.031, -0.025] | -0.024 [-0.026, -0.021] | -0.026 [-0.029, -0.023] |
| DINOv3+CLIP plain | 0.833 | -0.042 [-0.048, -0.037] | -0.027 [-0.032, -0.023] | -0.054 [-0.059, -0.049] | -0.026 [-0.030, -0.022] | -0.032 [-0.035, -0.029] | -0.027 [-0.030, -0.023] | -0.030 [-0.034, -0.026] |
| DINOv3+CLIP fallback (_fb) | 0.845 | -0.042 [-0.048, -0.037] | -0.029 [-0.033, -0.025] | -0.050 [-0.055, -0.045] | -0.026 [-0.030, -0.022] | -0.029 [-0.032, -0.026] | -0.024 [-0.027, -0.022] | -0.028 [-0.031, -0.025] |

## Mode minus its control (positive = the mode scores higher than its control), all test pairs, ROC-AUC

| model | original auc | pre_person_minus_random | pre_person_minus_person_shift | pre_largest_minus_largest_shift | pre_keep_minus_keep_shift | re_person_minus_random | re_person_minus_person_shift | re_largest_minus_largest_shift | re_keep_minus_keep_shift |
|---|---|---|---|---|---|---|---|---|---|
| DINOv3 plain | 0.828 | -0.033 [-0.037, -0.029] | -0.003 [-0.007, +0.002] | -0.003 [-0.007, +0.000] | +0.000 [-0.004, +0.004] | -0.016 [-0.019, -0.012] | +0.011 [+0.007, +0.016] | +0.006 [+0.003, +0.009] | +0.002 [-0.002, +0.006] |
| DINOv3 fallback (_fb) | 0.840 | -0.031 [-0.035, -0.027] | -0.002 [-0.006, +0.002] | -0.002 [-0.005, +0.001] | +0.001 [-0.003, +0.004] | -0.015 [-0.018, -0.011] | +0.008 [+0.004, +0.012] | +0.004 [+0.001, +0.008] | +0.003 [-0.001, +0.005] |
| DINOv3+CLIP plain | 0.833 | -0.028 [-0.032, -0.024] | -0.004 [-0.009, +0.001] | -0.006 [-0.010, -0.003] | +0.004 [-0.001, +0.008] | -0.015 [-0.019, -0.011] | +0.012 [+0.007, +0.016] | +0.006 [+0.003, +0.009] | +0.004 [-0.000, +0.007] |
| DINOv3+CLIP fallback (_fb) | 0.845 | -0.029 [-0.033, -0.025] | -0.009 [-0.013, -0.004] | -0.011 [-0.014, -0.008] | +0.011 [+0.007, +0.015] | -0.014 [-0.017, -0.010] | +0.007 [+0.003, +0.012] | +0.003 [-0.001, +0.006] | +0.004 [+0.000, +0.007] |

## Mode minus its control, all test pairs, balanced accuracy

| model | original bal | pre_person_minus_random | pre_person_minus_person_shift | pre_largest_minus_largest_shift | pre_keep_minus_keep_shift | re_person_minus_random | re_person_minus_person_shift | re_largest_minus_largest_shift | re_keep_minus_keep_shift |
|---|---|---|---|---|---|---|---|---|---|
| DINOv3 plain | 0.750 | -0.027 [-0.032, -0.021] | -0.002 [-0.007, +0.002] | -0.003 [-0.008, +0.001] | +0.001 [-0.004, +0.005] | -0.015 [-0.019, -0.009] | +0.007 [+0.001, +0.012] | +0.005 [+0.001, +0.009] | +0.002 [-0.002, +0.007] |
| DINOv3 fallback (_fb) | 0.763 | -0.025 [-0.030, -0.020] | -0.002 [-0.007, +0.003] | -0.005 [-0.009, -0.000] | +0.004 [-0.001, +0.008] | -0.015 [-0.020, -0.011] | +0.005 [+0.000, +0.010] | +0.002 [-0.003, +0.006] | +0.004 [-0.000, +0.009] |
| DINOv3+CLIP plain | 0.752 | -0.021 [-0.027, -0.017] | -0.001 [-0.007, +0.004] | -0.009 [-0.013, -0.005] | +0.003 [-0.002, +0.008] | -0.014 [-0.019, -0.009] | +0.010 [+0.004, +0.015] | +0.005 [+0.001, +0.009] | +0.001 [-0.004, +0.006] |
| DINOv3+CLIP fallback (_fb) | 0.767 | -0.022 [-0.027, -0.018] | -0.008 [-0.012, -0.003] | -0.008 [-0.013, -0.004] | +0.011 [+0.007, +0.017] | -0.011 [-0.016, -0.007] | +0.007 [+0.003, +0.012] | +0.001 [-0.003, +0.005] | +0.003 [-0.002, +0.008] |

## Sanity: pairs where no frame was altered

1,049 test pairs have no detected person in either shot, so their features are identical in every condition. The largest absolute AUC change of a pretrained model on them is 0.0000 (0 for deterministic extractors such as DINO and CLIP, small but nonzero for Qwen bf16 embeddings). Retrained models differ there only by retraining noise: ROC-AUC change -0.011 to +0.006.
