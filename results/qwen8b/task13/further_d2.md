# D2: movie look or place? (test pairs, 64 movies)

Planned in advance (tasks.md 13 D2). Conditions: orig, person (detected people blacked out), shift (the same mask moved, the area-matched control of task 8b). `movie AUC` = far negatives against other_movie negatives (11526 pairs; above 0.5 = the score is higher inside one movie), `scene AUC` = same-scene against far (24960 pairs), `other-movie bal` = same-scene against other_movie at the condition's val cutoff (19834 pairs). Pretrained = `_fb` MLP trained on original frames, scored on masked frames; retrained = trained on masked frames. CLIP is the full-frame version (task 11), because the cropped CLIP's controls are not area-matched inside its crop. 95% CIs from 1,000 movie resamples.

## Readings

- Here `dino*` rows are DINOv3, `clip_full*` and `dino_clip*` as in the DINOv3 run, and every `qwen*` row is the 8B (cosine, `_fb` pretrained and retrained on masked frames); the 2B values quoted are from `results/task14/v3/task13/further_d2.md`.
- The 8B carries less movie identity than the 2B: movie AUC (far against other-movie negatives) 0.707 for the 8B cosine against 0.726 for the 2B, and 0.660 for the 8B `_fb` against 0.694, in line with the smaller movie share of A3 (0.113 against 0.163).
- Movie identity sits in the people, as for the 2B: person minus shift is -0.025 [-0.034, -0.016] for the 8B cosine, -0.016 [-0.026, -0.006] for `_fb` pretrained and -0.013 [-0.024, -0.002] for `_fb` retrained (2B: -0.026, -0.020, -0.016), every CI below 0, the retrained one only just. CLIP full frame shows the same (-0.021 to -0.025); DINOv3 shows none (+0.003 cosine, +0.001 and -0.002 for its MLPs, CIs include 0).
- In the in-movie scene task the sign flips after retraining: person minus shift is +0.008 [+0.002, +0.014] for the 8B `_fb` retrained (2B +0.013 [+0.007, +0.018]), a smaller gain than the 2B, CIs overlapping; the 8B cosine is a tie (+0.006 [-0.000, +0.011]). Without retraining the 8B `_fb` loses more scene AUC from losing people than from the moved mask (-0.014 [-0.019, -0.008], 2B -0.008), so as trained on whole frames it leans on people, and retraining moves it to the background.
- Other-movie balanced accuracy: person minus shift is -0.011 [-0.020, -0.002] pretrained and -0.004 [-0.011, +0.002] retrained for the 8B `_fb`, a tie after retraining (2B +0.006 [-0.002, +0.013], also a tie).
- Caveat: the moved mask can land on other people in crowded frames, which makes the control conservative; the person mask covers the detector boxes, so it also removes some background around each person.

## Movie AUC (far against other_movie)

| scorer | orig | person | shift | person minus orig | shift minus orig | person minus shift |
|---|---|---|---|---|---|---|
| dino_cos | 0.658 | 0.618 | 0.616 | -0.040 [-0.051, -0.028] | -0.043 [-0.051, -0.034] | +0.003 [-0.005, +0.010] |
| clip_full_cos | 0.739 | 0.589 | 0.610 | -0.150 [-0.170, -0.126] | -0.129 [-0.145, -0.112] | -0.021 [-0.030, -0.010] |
| qwen_cos | 0.707 | 0.616 | 0.641 | -0.091 [-0.106, -0.077] | -0.066 [-0.076, -0.056] | -0.025 [-0.034, -0.016] |
| dino_fb pretrained | 0.657 | 0.637 | 0.635 | -0.020 [-0.036, -0.004] | -0.022 [-0.034, -0.008] | +0.001 [-0.008, +0.011] |
| dino_fb retrained | 0.657 | 0.641 | 0.644 | -0.016 [-0.027, -0.003] | -0.013 [-0.025, -0.002] | -0.002 [-0.011, +0.006] |
| clip_full_fb pretrained | 0.752 | 0.597 | 0.622 | -0.156 [-0.177, -0.131] | -0.130 [-0.147, -0.113] | -0.025 [-0.034, -0.016] |
| clip_full_fb retrained | 0.752 | 0.641 | 0.663 | -0.111 [-0.127, -0.094] | -0.089 [-0.103, -0.075] | -0.022 [-0.034, -0.011] |
| dino_clip_fb pretrained | 0.690 | 0.642 | 0.652 | -0.048 [-0.068, -0.030] | -0.038 [-0.053, -0.022] | -0.010 [-0.021, -0.000] |
| dino_clip_fb retrained | 0.690 | 0.648 | 0.658 | -0.042 [-0.056, -0.029] | -0.033 [-0.045, -0.019] | -0.010 [-0.017, -0.002] |
| qwen_fb pretrained | 0.660 | 0.620 | 0.636 | -0.040 [-0.058, -0.022] | -0.024 [-0.037, -0.012] | -0.016 [-0.026, -0.006] |
| qwen_fb retrained | 0.660 | 0.630 | 0.643 | -0.030 [-0.045, -0.016] | -0.017 [-0.028, -0.005] | -0.013 [-0.024, -0.002] |

## Scene AUC (same scene against far)

| scorer | orig | person | shift | person minus orig | shift minus orig | person minus shift |
|---|---|---|---|---|---|---|
| dino_cos | 0.779 | 0.739 | 0.725 | -0.040 [-0.046, -0.035] | -0.055 [-0.061, -0.048] | +0.015 [+0.010, +0.019] |
| clip_full_cos | 0.737 | 0.629 | 0.628 | -0.107 [-0.115, -0.099] | -0.109 [-0.117, -0.100] | +0.002 [-0.004, +0.008] |
| qwen_cos | 0.796 | 0.711 | 0.705 | -0.085 [-0.095, -0.075] | -0.090 [-0.098, -0.084] | +0.006 [-0.000, +0.011] |
| dino_fb pretrained | 0.873 | 0.788 | 0.792 | -0.085 [-0.093, -0.077] | -0.081 [-0.089, -0.073] | -0.004 [-0.009, +0.001] |
| dino_fb retrained | 0.873 | 0.829 | 0.822 | -0.044 [-0.050, -0.038] | -0.051 [-0.056, -0.046] | +0.007 [+0.002, +0.012] |
| clip_full_fb pretrained | 0.830 | 0.654 | 0.670 | -0.176 [-0.186, -0.167] | -0.160 [-0.169, -0.151] | -0.016 [-0.022, -0.011] |
| clip_full_fb retrained | 0.830 | 0.786 | 0.760 | -0.044 [-0.052, -0.037] | -0.070 [-0.078, -0.063] | +0.026 [+0.020, +0.032] |
| dino_clip_fb pretrained | 0.879 | 0.768 | 0.780 | -0.111 [-0.118, -0.102] | -0.099 [-0.107, -0.092] | -0.011 [-0.016, -0.006] |
| dino_clip_fb retrained | 0.879 | 0.833 | 0.825 | -0.046 [-0.052, -0.040] | -0.054 [-0.059, -0.048] | +0.007 [+0.002, +0.012] |
| qwen_fb pretrained | 0.878 | 0.768 | 0.782 | -0.110 [-0.120, -0.099] | -0.096 [-0.105, -0.088] | -0.014 [-0.019, -0.008] |
| qwen_fb retrained | 0.878 | 0.822 | 0.814 | -0.055 [-0.063, -0.048] | -0.063 [-0.070, -0.058] | +0.008 [+0.002, +0.014] |

## Other-movie balanced accuracy

| scorer | orig | person | shift | person minus orig | shift minus orig | person minus shift |
|---|---|---|---|---|---|---|
| dino_cos | 0.776 | 0.736 | 0.724 | -0.040 [-0.047, -0.034] | -0.053 [-0.060, -0.046] | +0.012 [+0.006, +0.020] |
| clip_full_cos | 0.789 | 0.643 | 0.662 | -0.146 [-0.159, -0.133] | -0.127 [-0.136, -0.117] | -0.019 [-0.030, -0.009] |
| qwen_cos | 0.811 | 0.720 | 0.730 | -0.091 [-0.100, -0.081] | -0.081 [-0.087, -0.073] | -0.010 [-0.019, -0.002] |
| dino_fb pretrained | 0.851 | 0.787 | 0.779 | -0.064 [-0.072, -0.057] | -0.072 [-0.079, -0.065] | +0.008 [+0.001, +0.014] |
| dino_fb retrained | 0.851 | 0.801 | 0.804 | -0.050 [-0.057, -0.044] | -0.048 [-0.055, -0.040] | -0.002 [-0.010, +0.005] |
| clip_full_fb pretrained | 0.842 | 0.657 | 0.693 | -0.185 [-0.197, -0.173] | -0.148 [-0.158, -0.139] | -0.037 [-0.045, -0.028] |
| clip_full_fb retrained | 0.842 | 0.779 | 0.767 | -0.062 [-0.073, -0.053] | -0.075 [-0.083, -0.066] | +0.012 [+0.004, +0.021] |
| dino_clip_fb pretrained | 0.867 | 0.765 | 0.776 | -0.102 [-0.110, -0.093] | -0.091 [-0.097, -0.085] | -0.011 [-0.018, -0.005] |
| dino_clip_fb retrained | 0.867 | 0.817 | 0.802 | -0.050 [-0.057, -0.043] | -0.065 [-0.072, -0.059] | +0.015 [+0.008, +0.022] |
| qwen_fb pretrained | 0.860 | 0.766 | 0.777 | -0.094 [-0.104, -0.085] | -0.083 [-0.090, -0.076] | -0.011 [-0.020, -0.002] |
| qwen_fb retrained | 0.860 | 0.803 | 0.808 | -0.057 [-0.064, -0.049] | -0.052 [-0.060, -0.045] | -0.004 [-0.011, +0.002] |
