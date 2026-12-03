# D2: movie look or place? (test pairs, 64 movies)

Planned in advance (tasks.md 13 D2). Conditions: orig, person (detected people blacked out), shift (the same mask moved, the area-matched control of task 8b). `movie AUC` = far negatives against other_movie negatives (11526 pairs; above 0.5 = the score is higher inside one movie), `scene AUC` = same-scene against far (24960 pairs), `other-movie bal` = same-scene against other_movie at the condition's val cutoff (19834 pairs). Pretrained = `_fb` MLP trained on original frames, scored on masked frames; retrained = trained on masked frames. CLIP is the full-frame version (task 11), because the cropped CLIP's controls are not area-matched inside its crop. 95% CIs from 1,000 movie resamples.

## Readings

- What tells movies apart is mostly the people; what tells scenes apart inside a movie is mostly the rest of the frame. For CLIP (full frame), Qwen and DINO+CLIP, blacking out people lowers the movie AUC (far against other-movie negatives) more than blacking out the same mask moved elsewhere: person minus shift -0.016 to -0.026, every CI below 0, pretrained and retrained alike (for example Qwen `_fb` retrained -0.016 [-0.025, -0.008], DINO+CLIP `_fb` retrained -0.018 [-0.028, -0.010]). For the in-movie scene AUC the sign flips after retraining: removing people costs less than removing the moved mask, +0.013 to +0.026 for every retrained model (DINO `_fb` +0.024 [+0.018, +0.031], Qwen `_fb` +0.013 [+0.007, +0.018]).
- The cast is constant over a movie, so it is movie identity: it separates other-movie pairs well and scenes of one movie badly. The style test of the task list gets that answer: the movie-level signal in CLIP and Qwen features (A3: movie share 0.163 to 0.187) is largely who is in the frame, not a grading or film-stock look of the background.
- DINO is the exception for movie identity: person minus shift is +0.004 [-0.002, +0.011] for cosine and -0.003 to -0.004 for the MLPs (CIs include 0), and its movie AUC is lowest to begin with (0.636 against 0.739 for CLIP full-frame cosine and 0.726 for Qwen cosine), in line with B3 (DINO reacts least to shared characters) and A3 (smallest movie share).
- Without retraining, the CLIP-based and Qwen MLPs lose more scene AUC from losing people than from the moved mask (clip_full `_fb` -0.016 [-0.022, -0.011], DINO+CLIP `_fb` -0.007, Qwen `_fb` -0.008): as trained on whole frames they lean on the people, and retraining on masked frames moves them to the background.
- Caveat: the moved mask can land on other people in crowded frames, which makes the control conservative; the person mask covers the detector boxes, so it also removes some background around each person.

## Movie AUC (far against other_movie)

| scorer | orig | person | shift | person minus orig | shift minus orig | person minus shift |
|---|---|---|---|---|---|---|
| dino_cos | 0.636 | 0.589 | 0.585 | -0.047 [-0.058, -0.036] | -0.051 [-0.061, -0.041] | +0.004 [-0.002, +0.011] |
| clip_full_cos | 0.739 | 0.589 | 0.610 | -0.150 [-0.170, -0.126] | -0.129 [-0.145, -0.112] | -0.021 [-0.030, -0.010] |
| qwen_cos | 0.726 | 0.625 | 0.652 | -0.100 [-0.116, -0.084] | -0.074 [-0.086, -0.061] | -0.026 [-0.038, -0.014] |
| dino_fb pretrained | 0.636 | 0.593 | 0.596 | -0.043 [-0.062, -0.023] | -0.040 [-0.056, -0.023] | -0.003 [-0.010, +0.005] |
| dino_fb retrained | 0.636 | 0.613 | 0.618 | -0.022 [-0.032, -0.014] | -0.018 [-0.030, -0.007] | -0.004 [-0.015, +0.006] |
| clip_full_fb pretrained | 0.752 | 0.597 | 0.622 | -0.156 [-0.177, -0.131] | -0.130 [-0.147, -0.113] | -0.025 [-0.034, -0.016] |
| clip_full_fb retrained | 0.752 | 0.641 | 0.663 | -0.111 [-0.127, -0.094] | -0.089 [-0.103, -0.075] | -0.022 [-0.034, -0.011] |
| dino_clip_fb pretrained | 0.703 | 0.592 | 0.614 | -0.111 [-0.133, -0.089] | -0.089 [-0.106, -0.072] | -0.022 [-0.031, -0.013] |
| dino_clip_fb retrained | 0.703 | 0.632 | 0.650 | -0.071 [-0.082, -0.059] | -0.053 [-0.064, -0.041] | -0.018 [-0.028, -0.010] |
| qwen_fb pretrained | 0.694 | 0.615 | 0.635 | -0.079 [-0.096, -0.063] | -0.059 [-0.070, -0.047] | -0.020 [-0.030, -0.010] |
| qwen_fb retrained | 0.694 | 0.626 | 0.642 | -0.068 [-0.082, -0.054] | -0.052 [-0.062, -0.040] | -0.016 [-0.025, -0.008] |

## Scene AUC (same scene against far)

| scorer | orig | person | shift | person minus orig | shift minus orig | person minus shift |
|---|---|---|---|---|---|---|
| dino_cos | 0.750 | 0.680 | 0.661 | -0.070 [-0.077, -0.063] | -0.089 [-0.097, -0.081] | +0.019 [+0.014, +0.024] |
| clip_full_cos | 0.737 | 0.629 | 0.628 | -0.107 [-0.115, -0.099] | -0.109 [-0.117, -0.100] | +0.002 [-0.004, +0.008] |
| qwen_cos | 0.745 | 0.731 | 0.709 | -0.014 [-0.023, -0.006] | -0.035 [-0.041, -0.029] | +0.021 [+0.015, +0.028] |
| dino_fb pretrained | 0.846 | 0.699 | 0.687 | -0.146 [-0.156, -0.136] | -0.158 [-0.170, -0.147] | +0.012 [+0.007, +0.017] |
| dino_fb retrained | 0.846 | 0.800 | 0.776 | -0.046 [-0.052, -0.039] | -0.070 [-0.078, -0.063] | +0.024 [+0.018, +0.031] |
| clip_full_fb pretrained | 0.830 | 0.654 | 0.670 | -0.176 [-0.186, -0.167] | -0.160 [-0.169, -0.151] | -0.016 [-0.022, -0.011] |
| clip_full_fb retrained | 0.830 | 0.786 | 0.760 | -0.044 [-0.052, -0.037] | -0.070 [-0.078, -0.063] | +0.026 [+0.020, +0.032] |
| dino_clip_fb pretrained | 0.859 | 0.679 | 0.687 | -0.180 [-0.189, -0.170] | -0.173 [-0.184, -0.162] | -0.007 [-0.012, -0.002] |
| dino_clip_fb retrained | 0.859 | 0.807 | 0.789 | -0.052 [-0.059, -0.046] | -0.070 [-0.078, -0.063] | +0.018 [+0.012, +0.024] |
| qwen_fb pretrained | 0.860 | 0.775 | 0.783 | -0.085 [-0.094, -0.075] | -0.076 [-0.084, -0.069] | -0.008 [-0.013, -0.003] |
| qwen_fb retrained | 0.860 | 0.823 | 0.811 | -0.037 [-0.044, -0.029] | -0.049 [-0.055, -0.043] | +0.013 [+0.007, +0.018] |

## Other-movie balanced accuracy

| scorer | orig | person | shift | person minus orig | shift minus orig | person minus shift |
|---|---|---|---|---|---|---|
| dino_cos | 0.739 | 0.666 | 0.661 | -0.073 [-0.080, -0.066] | -0.078 [-0.085, -0.070] | +0.005 [-0.002, +0.012] |
| clip_full_cos | 0.789 | 0.643 | 0.662 | -0.146 [-0.159, -0.133] | -0.127 [-0.136, -0.117] | -0.019 [-0.030, -0.009] |
| qwen_cos | 0.789 | 0.732 | 0.738 | -0.057 [-0.066, -0.047] | -0.051 [-0.060, -0.041] | -0.006 [-0.015, +0.003] |
| dino_fb pretrained | 0.820 | 0.691 | 0.688 | -0.129 [-0.139, -0.118] | -0.132 [-0.142, -0.122] | +0.003 [-0.005, +0.011] |
| dino_fb retrained | 0.820 | 0.772 | 0.754 | -0.048 [-0.056, -0.041] | -0.065 [-0.072, -0.059] | +0.017 [+0.011, +0.023] |
| clip_full_fb pretrained | 0.842 | 0.657 | 0.693 | -0.185 [-0.197, -0.173] | -0.148 [-0.158, -0.139] | -0.037 [-0.045, -0.028] |
| clip_full_fb retrained | 0.842 | 0.779 | 0.767 | -0.062 [-0.073, -0.053] | -0.075 [-0.083, -0.066] | +0.012 [+0.004, +0.021] |
| dino_clip_fb pretrained | 0.847 | 0.677 | 0.696 | -0.170 [-0.181, -0.159] | -0.151 [-0.160, -0.142] | -0.019 [-0.028, -0.010] |
| dino_clip_fb retrained | 0.847 | 0.796 | 0.773 | -0.051 [-0.058, -0.044] | -0.074 [-0.080, -0.067] | +0.023 [+0.017, +0.029] |
| qwen_fb pretrained | 0.853 | 0.764 | 0.778 | -0.088 [-0.098, -0.078] | -0.075 [-0.082, -0.067] | -0.014 [-0.020, -0.007] |
| qwen_fb retrained | 0.853 | 0.805 | 0.799 | -0.048 [-0.057, -0.039] | -0.054 [-0.061, -0.045] | +0.006 [-0.002, +0.013] |
