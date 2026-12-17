# Task 8 follow-up: area-matched controls, largest person only, background only (test)

33,268 test main pairs, 64 movies, 5-seed mean logits, drops are variant minus original on the same pairs, 95% CIs resample the test movies (1,000 resamples). Person boxes come from torchvision Faster R-CNN (COCO, score >= 0.5, run at 480 px on `img_1`). `pre_*`: the model trained on original frames, scored on altered frames. `re_*`: a model retrained (same frozen setting) on altered frames. Modes: `person` all detected people black; `largest` only the largest person black; `keep` only the people kept, the background black; `*_shift` is the area-matched control of the mode before it: the same mask moved by a random wrap-around offset (it can still land on people). Frames without a detected person are identical in all conditions.

On the 64 test movies, 33021 of 37430 shots (88.2%) have at least one detected person at score >= 0.5. On those shots the fraction of the frame that is black (removed) is, per mode, person: mean 55.9%, median 58.0%, 90th percentile 91.1%; person_shift: mean 55.9%, median 58.0%, 90th percentile 91.1%; largest: mean 43.3%, median 43.2%, 90th percentile 75.0%; largest_shift: mean 43.3%, median 43.2%, 90th percentile 75.0%; keep: mean 44.1%, median 42.0%, 90th percentile 83.7%; keep_shift: mean 44.1%, median 42.0%, 90th percentile 83.7%. (`random` boxes can overlap each other, so their union is smaller than the person boxes; the `_shift` controls move the same mask and keep the area exactly. For `keep*` modes the black part is the background.)

## Pretrained model on altered frames: balanced accuracy drop, all test pairs

| model | original bal | pre_person | pre_person_shift | pre_largest | pre_largest_shift | pre_keep | pre_keep_shift |
|---|---|---|---|---|---|---|---|
| CLIP plain | 0.685 | -0.108 [-0.116, -0.101] | -0.090 [-0.098, -0.081] | -0.091 [-0.099, -0.085] | -0.067 [-0.073, -0.060] | -0.034 [-0.037, -0.030] | -0.071 [-0.078, -0.064] |
| CLIP fallback (_fb) | 0.700 | -0.122 [-0.130, -0.113] | -0.103 [-0.112, -0.095] | -0.108 [-0.116, -0.101] | -0.079 [-0.085, -0.071] | -0.037 [-0.042, -0.033] | -0.080 [-0.087, -0.071] |
| DINO plain | 0.727 | -0.089 [-0.097, -0.081] | -0.096 [-0.104, -0.088] | -0.059 [-0.065, -0.052] | -0.067 [-0.074, -0.060] | -0.059 [-0.066, -0.054] | -0.069 [-0.075, -0.063] |
| DINO fallback (_fb) | 0.737 | -0.102 [-0.110, -0.093] | -0.108 [-0.117, -0.100] | -0.067 [-0.074, -0.060] | -0.071 [-0.078, -0.066] | -0.064 [-0.070, -0.058] | -0.074 [-0.081, -0.067] |
| DINO+CLIP plain | 0.735 | -0.103 [-0.110, -0.095] | -0.104 [-0.112, -0.095] | -0.077 [-0.084, -0.069] | -0.070 [-0.076, -0.063] | -0.059 [-0.065, -0.054] | -0.071 [-0.077, -0.064] |
| DINO+CLIP fallback (_fb) | 0.746 | -0.126 [-0.134, -0.118] | -0.120 [-0.129, -0.110] | -0.091 [-0.100, -0.083] | -0.080 [-0.087, -0.072] | -0.063 [-0.068, -0.057] | -0.083 [-0.090, -0.076] |

## Pretrained model on altered frames: ROC-AUC drop, all test pairs

| model | original auc | pre_person | pre_person_shift | pre_largest | pre_largest_shift | pre_keep | pre_keep_shift |
|---|---|---|---|---|---|---|---|
| CLIP plain | 0.757 | -0.142 [-0.151, -0.133] | -0.121 [-0.130, -0.112] | -0.124 [-0.133, -0.115] | -0.092 [-0.099, -0.085] | -0.049 [-0.052, -0.045] | -0.096 [-0.104, -0.088] |
| CLIP fallback (_fb) | 0.773 | -0.161 [-0.170, -0.151] | -0.135 [-0.144, -0.126] | -0.140 [-0.149, -0.131] | -0.101 [-0.108, -0.093] | -0.049 [-0.053, -0.045] | -0.103 [-0.110, -0.095] |
| DINO plain | 0.803 | -0.111 [-0.119, -0.102] | -0.124 [-0.133, -0.115] | -0.073 [-0.079, -0.066] | -0.081 [-0.087, -0.074] | -0.073 [-0.079, -0.067] | -0.085 [-0.091, -0.079] |
| DINO fallback (_fb) | 0.815 | -0.125 [-0.134, -0.116] | -0.135 [-0.145, -0.125] | -0.081 [-0.088, -0.073] | -0.086 [-0.092, -0.079] | -0.078 [-0.084, -0.072] | -0.091 [-0.098, -0.085] |
| DINO+CLIP plain | 0.813 | -0.130 [-0.137, -0.121] | -0.131 [-0.140, -0.121] | -0.094 [-0.101, -0.086] | -0.087 [-0.094, -0.081] | -0.072 [-0.077, -0.066] | -0.092 [-0.098, -0.085] |
| DINO+CLIP fallback (_fb) | 0.826 | -0.154 [-0.163, -0.145] | -0.148 [-0.158, -0.138] | -0.113 [-0.121, -0.105] | -0.096 [-0.104, -0.089] | -0.074 [-0.080, -0.069] | -0.101 [-0.107, -0.094] |

Before retraining the picture is mixed and mostly a distribution-shift effect: DINO fallback loses -0.125 [-0.134, -0.116] AUC when people are blacked out and -0.135 [-0.145, -0.125] when the same mask is moved elsewhere, CLIP fallback the other way round (-0.161 [-0.170, -0.151] against -0.135 [-0.144, -0.126]).
The same models cope far better with frames that keep only the people than with a kept region elsewhere (CLIP fallback `pre_keep` -0.049 [-0.053, -0.045] against `pre_keep_shift` -0.103 [-0.110, -0.095]) (not tested here why: a people-only frame may simply look more like a natural image).

## Model retrained on altered frames: balanced accuracy drop, all test pairs

| model | original bal | re_person | re_person_shift | re_largest | re_largest_shift | re_keep | re_keep_shift |
|---|---|---|---|---|---|---|---|
| CLIP plain | 0.685 | -0.053 [-0.060, -0.047] | -0.059 [-0.065, -0.052] | -0.047 [-0.054, -0.040] | -0.044 [-0.051, -0.038] | -0.025 [-0.029, -0.021] | -0.048 [-0.054, -0.042] |
| CLIP fallback (_fb) | 0.700 | -0.055 [-0.062, -0.048] | -0.058 [-0.065, -0.052] | -0.046 [-0.053, -0.040] | -0.041 [-0.046, -0.035] | -0.024 [-0.029, -0.020] | -0.050 [-0.056, -0.043] |
| DINO plain | 0.727 | -0.035 [-0.041, -0.029] | -0.056 [-0.064, -0.049] | -0.026 [-0.031, -0.021] | -0.038 [-0.044, -0.032] | -0.036 [-0.042, -0.031] | -0.038 [-0.044, -0.032] |
| DINO fallback (_fb) | 0.737 | -0.036 [-0.042, -0.030] | -0.057 [-0.064, -0.050] | -0.027 [-0.031, -0.023] | -0.035 [-0.041, -0.030] | -0.033 [-0.038, -0.029] | -0.035 [-0.040, -0.030] |
| DINO+CLIP plain | 0.735 | -0.040 [-0.046, -0.034] | -0.060 [-0.067, -0.053] | -0.032 [-0.038, -0.026] | -0.039 [-0.045, -0.034] | -0.033 [-0.039, -0.029] | -0.040 [-0.046, -0.034] |
| DINO+CLIP fallback (_fb) | 0.746 | -0.041 [-0.047, -0.034] | -0.057 [-0.065, -0.051] | -0.033 [-0.039, -0.028] | -0.037 [-0.043, -0.032] | -0.029 [-0.034, -0.025] | -0.035 [-0.041, -0.030] |

## Model retrained on altered frames: ROC-AUC drop, all test pairs

| model | original auc | re_person | re_person_shift | re_largest | re_largest_shift | re_keep | re_keep_shift |
|---|---|---|---|---|---|---|---|
| CLIP plain | 0.757 | -0.070 [-0.078, -0.062] | -0.076 [-0.084, -0.070] | -0.060 [-0.067, -0.053] | -0.055 [-0.061, -0.049] | -0.033 [-0.036, -0.030] | -0.061 [-0.068, -0.055] |
| CLIP fallback (_fb) | 0.773 | -0.067 [-0.075, -0.060] | -0.072 [-0.079, -0.065] | -0.056 [-0.064, -0.050] | -0.051 [-0.056, -0.045] | -0.030 [-0.034, -0.027] | -0.058 [-0.064, -0.052] |
| DINO plain | 0.803 | -0.042 [-0.047, -0.036] | -0.067 [-0.074, -0.059] | -0.030 [-0.035, -0.027] | -0.045 [-0.050, -0.040] | -0.038 [-0.043, -0.035] | -0.043 [-0.047, -0.039] |
| DINO fallback (_fb) | 0.815 | -0.041 [-0.047, -0.036] | -0.063 [-0.071, -0.057] | -0.029 [-0.034, -0.025] | -0.042 [-0.046, -0.037] | -0.035 [-0.039, -0.032] | -0.039 [-0.043, -0.036] |
| DINO+CLIP plain | 0.813 | -0.048 [-0.054, -0.042] | -0.070 [-0.076, -0.063] | -0.036 [-0.041, -0.032] | -0.047 [-0.051, -0.042] | -0.037 [-0.042, -0.033] | -0.047 [-0.051, -0.042] |
| DINO+CLIP fallback (_fb) | 0.826 | -0.046 [-0.053, -0.041] | -0.064 [-0.071, -0.058] | -0.034 [-0.039, -0.030] | -0.041 [-0.045, -0.037] | -0.031 [-0.035, -0.028] | -0.040 [-0.044, -0.036] |

After retraining, the areas matter more than where they are. Removing all people (a mean 55.9% of the frame) costs DINO fallback -0.041 [-0.047, -0.036] AUC, removing the same mask moved elsewhere costs -0.063 [-0.071, -0.057]; only the largest person (43.3%) costs -0.029 [-0.034, -0.025] against -0.042 [-0.046, -0.037] for its moved mask.
Keeping only the people and blacking out the background (44.1% black) costs DINO fallback -0.035 [-0.039, -0.032], keeping a moved mask of the same area -0.039 [-0.043, -0.036]. CLIP fallback is the exception: `re_keep` -0.030 [-0.034, -0.027] against `re_keep_shift` -0.058 [-0.064, -0.052], `re_person` -0.067 [-0.075, -0.060] against `re_person_shift` -0.072 [-0.079, -0.065].

## Mode minus its control (positive = the mode scores higher than its control), all test pairs, ROC-AUC

| model | original auc | pre_person_minus_person_shift | pre_largest_minus_largest_shift | pre_keep_minus_keep_shift | re_person_minus_person_shift | re_largest_minus_largest_shift | re_keep_minus_keep_shift |
|---|---|---|---|---|---|---|---|
| CLIP plain | 0.757 | -0.021 [-0.027, -0.016] | -0.032 [-0.036, -0.026] | +0.047 [+0.041, +0.054] | +0.006 [+0.000, +0.012] | -0.005 [-0.010, +0.000] | +0.028 [+0.022, +0.034] |
| CLIP fallback (_fb) | 0.773 | -0.025 [-0.030, -0.020] | -0.039 [-0.044, -0.034] | +0.054 [+0.047, +0.060] | +0.005 [-0.000, +0.010] | -0.005 [-0.011, -0.001] | +0.028 [+0.022, +0.034] |
| DINO plain | 0.803 | +0.013 [+0.009, +0.018] | +0.008 [+0.004, +0.012] | +0.012 [+0.009, +0.015] | +0.025 [+0.019, +0.030] | +0.014 [+0.011, +0.019] | +0.004 [+0.001, +0.008] |
| DINO fallback (_fb) | 0.815 | +0.010 [+0.006, +0.014] | +0.005 [+0.001, +0.009] | +0.013 [+0.010, +0.017] | +0.022 [+0.017, +0.027] | +0.013 [+0.009, +0.017] | +0.004 [+0.000, +0.007] |
| DINO+CLIP plain | 0.813 | +0.001 [-0.003, +0.005] | -0.007 [-0.011, -0.003] | +0.020 [+0.017, +0.023] | +0.021 [+0.016, +0.026] | +0.011 [+0.007, +0.015] | +0.010 [+0.005, +0.014] |
| DINO+CLIP fallback (_fb) | 0.826 | -0.006 [-0.010, -0.002] | -0.017 [-0.021, -0.013] | +0.027 [+0.023, +0.030] | +0.018 [+0.013, +0.022] | +0.007 [+0.003, +0.011] | +0.009 [+0.005, +0.012] |

This revises the task 8 reading. With the area-matched control (`*_shift` keeps the area exactly, the first random control covered 5 points less), a retrained DINO or DINO+CLIP model loses LESS when people are removed than when the same mask is moved elsewhere: person minus person_shift AUC +0.025 [+0.019, +0.030] DINO plain, +0.022 [+0.017, +0.027] DINO fallback, +0.021 [+0.016, +0.026] and +0.018 [+0.013, +0.022] DINO+CLIP; largest-only +0.014 [+0.011, +0.019] and +0.013 [+0.009, +0.017] for DINO. For the DINO-based models the people regions carry less same-scene signal than a region of equal size elsewhere, so the background carries more.
CLIP shows no such effect after retraining (person +0.006 [+0.000, +0.012] plain, +0.005 [-0.000, +0.010] fallback; largest-only -0.005 [-0.010, +0.000] and -0.005 [-0.011, -0.001]). Keeping only the people against keeping a moved region is about a tie for DINO (+0.004 [+0.001, +0.008], +0.004 [+0.000, +0.007]), +0.009 to +0.010 for DINO+CLIP and +0.028 [+0.022, +0.034] for CLIP, so a people-only frame is at least as informative as a kept region of equal area (the larger CLIP gap is a crop artifact, see the CLIP caveat below).
CLIP caveat (audit 2026-12-02, `scripts/blackout/clip_crop_area.py`, `results/clip_crop_area.csv`): CLIP center-crops the frame and sees only its middle 60% of the width, where people sit, so the moved masks are NOT area-matched for CLIP. Inside CLIP's crop, `person` blacks out 68.3% against 56.0% for `person_shift`, `largest` 57.7% against 43.3%, and `keep` leaves 31.7% black against 44.0% for `keep_shift` (full frame: 55.9%, 43.3%, 44.1% in both). CLIP's `keep` advantage (+0.028) is what the crop predicts (its `keep` hides less of what CLIP sees), so it is not evidence about people. For `person` the crop works the other way (person hides MORE of CLIP's view), so CLIP's person tie and the DINO+CLIP person advantage are, if anything, conservative. DINO and Qwen see the full frame and are unaffected. A full-frame CLIP rerun (task 11) would settle the CLIP rows.
Limits: person boxes contain background around the person, so `keep` is not "people only", and a moved mask can land on people or on the frame border (people sit near the centre, the moved mask lands anywhere), which this control does not separate. 36 contrasts are read without correction, and the pretrained rows mix in the shift to black boxes, so the retrained rows are the cleaner test.

## Mode minus its control, all test pairs, balanced accuracy

| model | original bal | pre_person_minus_person_shift | pre_largest_minus_largest_shift | pre_keep_minus_keep_shift | re_person_minus_person_shift | re_largest_minus_largest_shift | re_keep_minus_keep_shift |
|---|---|---|---|---|---|---|---|
| CLIP plain | 0.685 | -0.019 [-0.025, -0.013] | -0.025 [-0.029, -0.020] | +0.037 [+0.030, +0.043] | +0.005 [-0.001, +0.011] | -0.002 [-0.007, +0.003] | +0.024 [+0.018, +0.029] |
| CLIP fallback (_fb) | 0.700 | -0.019 [-0.024, -0.013] | -0.030 [-0.035, -0.025] | +0.042 [+0.036, +0.049] | +0.003 [-0.002, +0.009] | -0.005 [-0.011, +0.000] | +0.026 [+0.020, +0.031] |
| DINO plain | 0.727 | +0.007 [+0.003, +0.011] | +0.008 [+0.004, +0.014] | +0.010 [+0.005, +0.014] | +0.021 [+0.015, +0.026] | +0.012 [+0.007, +0.017] | +0.002 [-0.004, +0.007] |
| DINO fallback (_fb) | 0.737 | +0.007 [+0.003, +0.011] | +0.004 [-0.000, +0.008] | +0.011 [+0.006, +0.015] | +0.021 [+0.015, +0.027] | +0.009 [+0.003, +0.014] | +0.002 [-0.003, +0.007] |
| DINO+CLIP plain | 0.735 | +0.001 [-0.005, +0.006] | -0.007 [-0.012, -0.001] | +0.012 [+0.007, +0.016] | +0.020 [+0.015, +0.025] | +0.007 [+0.002, +0.012] | +0.007 [+0.001, +0.012] |
| DINO+CLIP fallback (_fb) | 0.746 | -0.006 [-0.011, -0.001] | -0.012 [-0.017, -0.007] | +0.021 [+0.016, +0.025] | +0.016 [+0.012, +0.021] | +0.004 [-0.000, +0.008] | +0.006 [+0.001, +0.010] |

## Sanity: pairs where no frame was altered

1,049 test pairs have no detected person in either shot, so their features are identical in every condition. The largest absolute AUC change of a pretrained model on them is 0.0000 (it must be 0). Retrained models differ there only by retraining noise: ROC-AUC change -0.012 to +0.004.
