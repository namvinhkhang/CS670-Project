# B4: grayscale against color frames (test, main pairs, 64 movies)

Planned in advance (tasks.md 13 B4). Each cell: color / gray, then gray minus color [95% CI] on identical pairs (1,000 movie resamples); each variant has its own val cutoff. `pretrained` = the `_fb` MLP trained on color frames, scored on gray frames; `retrained` = trained on gray frames. Color reference for the MLPs is a fresh 5-seed run of the same setting (`_fb_t13`). Same-scene test pairs per color bin: lt0.3 2871, 0.3-0.5 5544, 0.5-0.7 5978, ge0.7 2241. Recall differences mix ranking and operating point (see `false_same`); the AUC inside a color bin is cutoff-free.

## Readings

- Color is part of the signal, not only a lure: on grayscale frames every scorer loses. Retrained on gray, DINO `_fb` drops -0.025 [-0.029, -0.020] balanced accuracy (0.736 to 0.712) and CLIP full-frame `_fb` -0.018 [-0.022, -0.014]; untrained cosine drops -0.014 (DINO) and -0.022 (CLIP full). The color-trained models scored on gray lose more (-0.030 DINO, -0.038 CLIP full), and retraining recovers only part of it.
- Removing color does not rescue the color-different positives. Recall below color similarity 0.3 rises for DINO cosine (+0.048) and retrained DINO `_fb` (+0.023), but only because their gray val cutoffs call "same" more often overall (false-same rate +0.054 and +0.024). Ranking inside that bin gets worse for every model except CLIP full-frame cosine, which ties (-0.001 [-0.011, +0.007]): AUC inside the bin -0.022 DINO cosine, -0.045 DINO `_fb` retrained, -0.025 CLIP full `_fb` retrained.
- The learned models lose most where the whole-frame colors already differ: inside the lowest color bin the AUC falls -0.045 to -0.054 for the DINO MLPs and the color-trained CLIP model on gray (-0.025 for CLIP retrained on gray), inside the highest bin -0.002 to -0.006 for the DINO MLPs (CIs include 0) and -0.020 to -0.022 for CLIP. When two frames are near-identical in color the color channel adds little more; when they differ overall, finer color agreement (a wall, a costume) still separates same from different scenes.
- So the low recall on color-different same-scene pairs (`eval.md`) is not a bias that grayscale fixes: without color the models rank those pairs worse, not better. What fails there is missing shared content, consistent with B3 (different cast) and D1 (different people colors).
- Caveat: grayscale keeps luminance, so lighting and texture remain; the features were trained on color images, and retraining the MLP adapts only the pair head, not the backbone.

## Balanced accuracy and AUC

| comparison | bal_all | auc_all | bal_neighbor | bal_far |
|---|---|---|---|---|
| dino cosine | 0.673 / 0.659, -0.014 [-0.017, -0.010] | 0.733 / 0.712, -0.021 [-0.023, -0.019] | 0.659 / 0.647, -0.012 [-0.016, -0.008] | 0.687 / 0.671, -0.015 [-0.020, -0.011] |
| dino_fb pretrained (color model on gray) | 0.736 / 0.706, -0.030 [-0.035, -0.025] | 0.815 / 0.780, -0.035 [-0.039, -0.031] | 0.710 / 0.686, -0.024 [-0.030, -0.017] | 0.763 / 0.726, -0.037 [-0.043, -0.030] |
| dino_fb retrained on gray | 0.736 / 0.712, -0.025 [-0.029, -0.020] | 0.815 / 0.786, -0.029 [-0.032, -0.025] | 0.710 / 0.690, -0.019 [-0.024, -0.015] | 0.763 / 0.733, -0.030 [-0.036, -0.023] |
| clip_full cosine | 0.663 / 0.641, -0.022 [-0.027, -0.017] | 0.719 / 0.694, -0.025 [-0.029, -0.020] | 0.644 / 0.626, -0.019 [-0.024, -0.013] | 0.681 / 0.656, -0.025 [-0.031, -0.019] |
| clip_full_fb pretrained (color model on gray) | 0.721 / 0.682, -0.038 [-0.043, -0.034] | 0.799 / 0.754, -0.045 [-0.049, -0.041] | 0.692 / 0.660, -0.033 [-0.037, -0.028] | 0.749 / 0.705, -0.044 [-0.050, -0.038] |
| clip_full_fb retrained on gray | 0.721 / 0.703, -0.018 [-0.022, -0.014] | 0.799 / 0.777, -0.022 [-0.025, -0.018] | 0.692 / 0.678, -0.015 [-0.021, -0.008] | 0.749 / 0.728, -0.021 [-0.026, -0.017] |

## Recall of same-scene pairs by color similarity, and false-same rate

| comparison | recall_lt0.3 | recall_0.3-0.5 | recall_0.5-0.7 | recall_ge0.7 | false_same |
|---|---|---|---|---|---|
| dino cosine | 0.195 / 0.243, +0.048 [+0.037, +0.060] | 0.411 / 0.449, +0.038 [+0.030, +0.046] | 0.680 / 0.696, +0.017 [+0.008, +0.025] | 0.923 / 0.920, -0.003 [-0.009, +0.003] | 0.193 / 0.247, +0.054 [+0.046, +0.061] |
| dino_fb pretrained (color model on gray) | 0.401 / 0.372, -0.029 [-0.046, -0.009] | 0.624 / 0.532, -0.092 [-0.104, -0.079] | 0.817 / 0.736, -0.081 [-0.093, -0.070] | 0.965 / 0.928, -0.037 [-0.050, -0.026] | 0.228 / 0.219, -0.009 [-0.018, -0.000] |
| dino_fb retrained on gray | 0.401 / 0.424, +0.023 [+0.003, +0.044] | 0.624 / 0.586, -0.038 [-0.049, -0.026] | 0.817 / 0.778, -0.039 [-0.053, -0.027] | 0.965 / 0.944, -0.021 [-0.032, -0.011] | 0.228 / 0.252, +0.024 [+0.013, +0.033] |
| clip_full cosine | 0.389 / 0.380, -0.009 [-0.027, +0.011] | 0.533 / 0.477, -0.055 [-0.072, -0.037] | 0.720 / 0.647, -0.074 [-0.092, -0.056] | 0.920 / 0.884, -0.036 [-0.046, -0.026] | 0.302 / 0.294, -0.008 [-0.021, +0.007] |
| clip_full_fb pretrained (color model on gray) | 0.512 / 0.482, -0.030 [-0.050, -0.009] | 0.655 / 0.600, -0.055 [-0.076, -0.035] | 0.801 / 0.749, -0.052 [-0.065, -0.039] | 0.948 / 0.920, -0.028 [-0.038, -0.018] | 0.281 / 0.312, +0.031 [+0.019, +0.044] |
| clip_full_fb retrained on gray | 0.512 / 0.460, -0.051 [-0.065, -0.037] | 0.655 / 0.589, -0.066 [-0.080, -0.051] | 0.801 / 0.745, -0.057 [-0.068, -0.045] | 0.948 / 0.921, -0.027 [-0.036, -0.018] | 0.281 / 0.262, -0.019 [-0.029, -0.010] |

## AUC inside each color-similarity bin

| comparison | auc_in_lt0.3 | auc_in_0.3-0.5 | auc_in_0.5-0.7 | auc_in_ge0.7 |
|---|---|---|---|---|
| dino cosine | 0.591 / 0.569, -0.022 [-0.026, -0.017] | 0.634 / 0.613, -0.021 [-0.024, -0.017] | 0.691 / 0.674, -0.017 [-0.021, -0.012] | 0.788 / 0.784, -0.005 [-0.008, -0.001] |
| dino_fb pretrained (color model on gray) | 0.743 / 0.690, -0.054 [-0.063, -0.044] | 0.753 / 0.722, -0.031 [-0.036, -0.025] | 0.756 / 0.732, -0.024 [-0.031, -0.017] | 0.809 / 0.807, -0.002 [-0.012, +0.009] |
| dino_fb retrained on gray | 0.743 / 0.698, -0.045 [-0.055, -0.036] | 0.753 / 0.728, -0.025 [-0.031, -0.019] | 0.756 / 0.741, -0.016 [-0.021, -0.010] | 0.809 / 0.804, -0.006 [-0.017, +0.006] |
| clip_full cosine | 0.603 / 0.601, -0.001 [-0.011, +0.007] | 0.640 / 0.619, -0.021 [-0.029, -0.013] | 0.690 / 0.659, -0.031 [-0.041, -0.021] | 0.803 / 0.777, -0.026 [-0.039, -0.014] |
| clip_full_fb pretrained (color model on gray) | 0.735 / 0.682, -0.054 [-0.062, -0.044] | 0.743 / 0.691, -0.052 [-0.059, -0.044] | 0.751 / 0.709, -0.042 [-0.050, -0.035] | 0.817 / 0.795, -0.022 [-0.036, -0.010] |
| clip_full_fb retrained on gray | 0.735 / 0.710, -0.025 [-0.032, -0.017] | 0.743 / 0.718, -0.025 [-0.031, -0.018] | 0.751 / 0.729, -0.022 [-0.030, -0.015] | 0.817 / 0.797, -0.020 [-0.035, -0.006] |
