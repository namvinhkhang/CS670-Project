# Task 8: person blackout ablation (test)

33,268 test main pairs, 64 movies, 5-seed mean logits, drops are variant minus original on the same pairs, 95% CIs resample the test movies (1,000 resamples). Person boxes come from torchvision Faster R-CNN (COCO, score >= 0.5, run at 480 px on `img_1`). `pre_*`: the model trained on original frames, scored on altered frames. `re_*`: a model retrained (same frozen setting) on altered frames. `*_person`: detected people filled black. `*_random`: the control, black boxes of the same sizes at random places. Frames without a detected person are identical in all conditions.

On the 64 test movies, 33021 of 37430 shots (88.2%) have at least one detected person at score >= 0.5. On those shots the fraction of the frame that is black (removed) is, per mode, person: mean 55.9%, median 58.0%, 90th percentile 91.1%; random: mean 51.0%, median 53.0%, 90th percentile 80.6%. (`random` boxes can overlap each other, so their union is smaller than the person boxes; the `_shift` controls move the same mask and keep the area exactly. For `keep*` modes the black part is the background.)

## Balanced accuracy drop, all test pairs

| model | original bal | pre_person | pre_random | re_person | re_random |
|---|---|---|---|---|---|
| CLIP plain | 0.685 | -0.108 [-0.116, -0.101] | -0.106 [-0.113, -0.099] | -0.053 [-0.060, -0.047] | -0.062 [-0.069, -0.055] |
| CLIP fallback (_fb) | 0.700 | -0.122 [-0.130, -0.113] | -0.125 [-0.133, -0.116] | -0.055 [-0.062, -0.048] | -0.063 [-0.071, -0.055] |
| DINO plain | 0.727 | -0.089 [-0.097, -0.081] | -0.086 [-0.092, -0.079] | -0.035 [-0.041, -0.029] | -0.037 [-0.042, -0.032] |
| DINO fallback (_fb) | 0.737 | -0.102 [-0.110, -0.093] | -0.096 [-0.102, -0.089] | -0.036 [-0.042, -0.030] | -0.034 [-0.039, -0.029] |
| DINO+CLIP plain | 0.735 | -0.103 [-0.110, -0.095] | -0.103 [-0.110, -0.095] | -0.040 [-0.046, -0.034] | -0.042 [-0.047, -0.036] |
| DINO+CLIP fallback (_fb) | 0.746 | -0.126 [-0.134, -0.118] | -0.122 [-0.129, -0.114] | -0.041 [-0.047, -0.034] | -0.040 [-0.045, -0.034] |

Blacking out detected people costs a model that never saw altered frames 0.089 to 0.126 balanced accuracy (`pre_person`, e.g. DINO+CLIP fallback -0.126 [-0.134, -0.118]), and a retrained model 0.035 to 0.055 (`re_person`, DINO+CLIP fallback -0.041 [-0.047, -0.034], CLIP fallback -0.055 [-0.062, -0.048]).
The control costs almost the same: `pre_random` -0.086 to -0.125, `re_random` -0.034 to -0.063. Retraining recovers about half or more of the pretrained person drop in every row (51% to 67%), so much of that drop is the model meeting black boxes it never saw, not missing information.
The blackout is heavy: on shots with a detected person it removes a mean 55.9% of the frame (see the area line above), which limits what any row can say about people alone.

## ROC-AUC drop, all test pairs

| model | original auc | pre_person | pre_random | re_person | re_random |
|---|---|---|---|---|---|
| CLIP plain | 0.757 | -0.142 [-0.151, -0.133] | -0.146 [-0.154, -0.137] | -0.070 [-0.078, -0.062] | -0.083 [-0.090, -0.076] |
| CLIP fallback (_fb) | 0.773 | -0.161 [-0.170, -0.151] | -0.165 [-0.174, -0.156] | -0.067 [-0.075, -0.060] | -0.080 [-0.087, -0.072] |
| DINO plain | 0.803 | -0.111 [-0.119, -0.102] | -0.105 [-0.112, -0.098] | -0.042 [-0.047, -0.036] | -0.041 [-0.045, -0.036] |
| DINO fallback (_fb) | 0.815 | -0.125 [-0.134, -0.116] | -0.116 [-0.123, -0.108] | -0.041 [-0.047, -0.036] | -0.039 [-0.043, -0.035] |
| DINO+CLIP plain | 0.813 | -0.130 [-0.137, -0.121] | -0.127 [-0.134, -0.119] | -0.048 [-0.054, -0.042] | -0.047 [-0.052, -0.042] |
| DINO+CLIP fallback (_fb) | 0.826 | -0.154 [-0.163, -0.145] | -0.149 [-0.157, -0.141] | -0.046 [-0.053, -0.041] | -0.045 [-0.050, -0.041] |

Same picture in ROC-AUC, so the drop is not only a shifted cutoff: DINO fallback `pre_person` -0.125 [-0.134, -0.116] against `pre_random` -0.116 [-0.123, -0.108], and after retraining -0.041 [-0.047, -0.036] against -0.039 [-0.043, -0.035].
Applying the ORIGINAL model's cutoff to altered frames is worse still (`drop_bal_origcut` in `results/blackout.csv`, DINO+CLIP fallback `pre_person` -0.174 [-0.185, -0.161] against -0.126 with its own val cutoff), so part of the pretrained loss is a shifted score scale.

## Person minus random (negative = blacking out people hurts MORE than the same area elsewhere), all test pairs, ROC-AUC

| model | original auc | pre_person_minus_random | re_person_minus_random |
|---|---|---|---|
| CLIP plain | 0.757 | +0.004 [-0.001, +0.009] | +0.013 [+0.007, +0.019] |
| CLIP fallback (_fb) | 0.773 | +0.005 [+0.000, +0.009] | +0.013 [+0.007, +0.018] |
| DINO plain | 0.803 | -0.006 [-0.009, -0.002] | -0.001 [-0.006, +0.004] |
| DINO fallback (_fb) | 0.815 | -0.009 [-0.013, -0.006] | -0.002 [-0.007, +0.003] |
| DINO+CLIP plain | 0.813 | -0.003 [-0.006, +0.001] | -0.001 [-0.006, +0.004] |
| DINO+CLIP fallback (_fb) | 0.826 | -0.005 [-0.008, -0.002] | -0.001 [-0.006, +0.004] |

Person minus random is small everywhere. Pretrained DINO and DINO+CLIP are 0.003 to 0.009 AUC worse on people (DINO fallback -0.009 [-0.013, -0.006], DINO+CLIP fallback -0.005 [-0.008, -0.002]), but the random control covers less area (mean 51.0% against 55.9%), which can account for a gap of that size.
After retraining, DINO and DINO+CLIP show no difference (-0.001 to -0.002, every CI includes 0). CLIP goes the other way: blacking out people hurts less than random boxes (+0.013 [+0.007, +0.019] plain and fallback). That CLIP result is not explained here; it is not the center crop, since inside CLIP's crop the random boxes black out about as much as the people (67.6% against 68.3%, `results/clip_crop_area.csv`).
So at this coverage there is no measurable person-specific cost for DINO-based features: removing people is about as harmful as removing the same amount of picture anywhere.

## Person minus random, all test pairs, balanced accuracy

| model | original bal | pre_person_minus_random | re_person_minus_random |
|---|---|---|---|
| CLIP plain | 0.685 | -0.002 [-0.008, +0.003] | +0.008 [+0.002, +0.014] |
| CLIP fallback (_fb) | 0.700 | +0.003 [-0.002, +0.008] | +0.008 [+0.002, +0.014] |
| DINO plain | 0.727 | -0.003 [-0.008, +0.002] | +0.001 [-0.004, +0.007] |
| DINO fallback (_fb) | 0.737 | -0.006 [-0.011, -0.002] | -0.002 [-0.007, +0.004] |
| DINO+CLIP plain | 0.735 | -0.001 [-0.006, +0.005] | +0.002 [-0.004, +0.006] |
| DINO+CLIP fallback (_fb) | 0.746 | -0.004 [-0.008, +0.000] | -0.001 [-0.007, +0.005] |

## ROC-AUC drop when both shots were altered (both have a detected person)

| model | original auc | pre_person | pre_random | re_person | re_random |
|---|---|---|---|---|---|
| CLIP plain | 0.760 | -0.148 [-0.159, -0.138] | -0.160 [-0.169, -0.150] | -0.078 [-0.088, -0.069] | -0.097 [-0.105, -0.088] |
| CLIP fallback (_fb) | 0.776 | -0.166 [-0.176, -0.155] | -0.180 [-0.190, -0.169] | -0.074 [-0.084, -0.066] | -0.091 [-0.101, -0.082] |
| DINO plain | 0.813 | -0.114 [-0.123, -0.105] | -0.111 [-0.117, -0.103] | -0.047 [-0.054, -0.041] | -0.046 [-0.051, -0.042] |
| DINO fallback (_fb) | 0.825 | -0.129 [-0.138, -0.119] | -0.121 [-0.129, -0.113] | -0.046 [-0.053, -0.040] | -0.044 [-0.050, -0.040] |
| DINO+CLIP plain | 0.823 | -0.129 [-0.138, -0.120] | -0.130 [-0.137, -0.122] | -0.053 [-0.060, -0.047] | -0.053 [-0.058, -0.048] |
| DINO+CLIP fallback (_fb) | 0.835 | -0.155 [-0.164, -0.145] | -0.154 [-0.162, -0.145] | -0.051 [-0.058, -0.044] | -0.051 [-0.056, -0.046] |

## ROC-AUC drop when exactly one shot was altered

| model | original auc | pre_person | pre_random | re_person | re_random |
|---|---|---|---|---|---|
| CLIP plain | 0.733 | -0.113 [-0.131, -0.095] | -0.105 [-0.121, -0.087] | -0.057 [-0.070, -0.044] | -0.052 [-0.065, -0.040] |
| CLIP fallback (_fb) | 0.749 | -0.117 [-0.135, -0.099] | -0.113 [-0.130, -0.096] | -0.053 [-0.067, -0.041] | -0.053 [-0.064, -0.041] |
| DINO plain | 0.745 | -0.045 [-0.055, -0.034] | -0.035 [-0.043, -0.026] | -0.028 [-0.037, -0.019] | -0.024 [-0.032, -0.016] |
| DINO fallback (_fb) | 0.759 | -0.051 [-0.062, -0.040] | -0.038 [-0.047, -0.029] | -0.027 [-0.035, -0.018] | -0.021 [-0.029, -0.013] |
| DINO+CLIP plain | 0.763 | -0.064 [-0.076, -0.052] | -0.054 [-0.065, -0.043] | -0.036 [-0.046, -0.027] | -0.030 [-0.040, -0.022] |
| DINO+CLIP fallback (_fb) | 0.777 | -0.072 [-0.085, -0.060] | -0.060 [-0.072, -0.047] | -0.035 [-0.044, -0.025] | -0.026 [-0.035, -0.018] |

The drop follows how many frames were altered. DINO plain `pre_person` AUC: -0.114 [-0.123, -0.105] when both shots were altered, -0.045 [-0.055, -0.034] when exactly one was.
Person against random differs by at most 0.014 AUC for pretrained models in both subsets (DINO fallback with one altered frame: `pre_person` -0.051 [-0.062, -0.040] against `pre_random` -0.038 [-0.047, -0.029]) and by at most 0.019 for retrained ones (the CLIP rows with both frames altered), the same story as on all pairs.

## Sanity: pairs where no frame was altered

1,049 test pairs have no detected person in either shot, so their features are identical in every condition. The largest absolute AUC change of a pretrained model on them is 0.0000 (it must be 0). Retrained models differ there only by retraining noise: ROC-AUC change -0.013 to -0.000.

On pairs with no altered frame the pretrained scores are unchanged (the script asserts a maximum score difference below 0.001, the AUC change is 0.0000), which confirms the masking touches only the shots it should and that the scoring path is the same for all conditions.
