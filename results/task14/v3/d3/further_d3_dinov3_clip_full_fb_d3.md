# D3: which region type carries the same-scene signal? (DINOv3+CLIP full `_fb`, test main pairs, 64 movies)

Planned in advance (tasks.md 13 D3, run at the user's request on 2026-12-03 although D1 and D2 were conclusive). Regions: SegFormer-B2 trained on ADE20K, groups person, structure (walls, floors, buildings, doors, windows, stairs, ...), nature (sky, trees, water, ...), objects (all other classes), fixed before any result (`segment_regions.py`). `g` = the group blacked out, `shift` = the same mask moved (same pixel count). Pretrained = the DINOv3+CLIP full `_fb` MLP trained on original frames, scored on masked frames; retrained = trained on masked frames. Each score set at its own val cutoff; differences on identical test pairs, 95% CI from 1,000 movie resamples. `both` = pairs with the group present on both shots.

## Region area on test frames

| group | mean share of a test frame | frames with the group | mean share where present | test pairs with it on both shots |
|---|---|---|---|---|
| person | 0.344 | 0.914 | 0.376 | 0.839 |
| structure | 0.446 | 0.949 | 0.471 | 0.909 |
| nature | 0.122 | 0.345 | 0.355 | 0.189 |
| objects | 0.087 | 0.670 | 0.131 | 0.482 |

## person

| model, pairs, contrast | n | bal | reference bal | diff bal | diff AUC |
|---|---|---|---|---|---|
| pretrained, all, person minus orig | 33268 | 0.687 | 0.766 | -0.078 [-0.085, -0.070] | -0.090 [-0.097, -0.084] |
| pretrained, all, shift minus orig | 33268 | 0.719 | 0.766 | -0.047 [-0.054, -0.040] | -0.055 [-0.061, -0.049] |
| pretrained, all, person minus shift | 33268 | 0.687 | 0.719 | -0.031 [-0.036, -0.026] | -0.035 [-0.040, -0.031] |
| pretrained, both, person minus orig | 27905 | 0.698 | 0.773 | -0.075 [-0.082, -0.066] | -0.084 [-0.091, -0.077] |
| pretrained, both, shift minus orig | 27905 | 0.726 | 0.773 | -0.047 [-0.054, -0.040] | -0.052 [-0.058, -0.047] |
| pretrained, both, person minus shift | 27905 | 0.698 | 0.726 | -0.028 [-0.033, -0.022] | -0.032 [-0.037, -0.028] |
| retrained, all, person minus orig | 33268 | 0.742 | 0.766 | -0.023 [-0.028, -0.019] | -0.027 [-0.030, -0.023] |
| retrained, all, shift minus orig | 33268 | 0.743 | 0.766 | -0.022 [-0.027, -0.017] | -0.024 [-0.028, -0.021] |
| retrained, all, person minus shift | 33268 | 0.742 | 0.743 | -0.001 [-0.005, +0.003] | -0.002 [-0.006, +0.001] |
| retrained, both, person minus orig | 27905 | 0.746 | 0.773 | -0.027 [-0.032, -0.022] | -0.029 [-0.033, -0.025] |
| retrained, both, shift minus orig | 27905 | 0.749 | 0.773 | -0.024 [-0.029, -0.019] | -0.025 [-0.029, -0.022] |
| retrained, both, person minus shift | 27905 | 0.746 | 0.749 | -0.003 [-0.007, +0.001] | -0.004 [-0.007, -0.000] |

## structure

| model, pairs, contrast | n | bal | reference bal | diff bal | diff AUC |
|---|---|---|---|---|---|
| pretrained, all, structure minus orig | 33268 | 0.705 | 0.766 | -0.060 [-0.066, -0.055] | -0.067 [-0.073, -0.061] |
| pretrained, all, shift minus orig | 33268 | 0.704 | 0.766 | -0.062 [-0.069, -0.055] | -0.067 [-0.075, -0.060] |
| pretrained, all, structure minus shift | 33268 | 0.705 | 0.704 | +0.001 [-0.003, +0.006] | +0.000 [-0.004, +0.004] |
| pretrained, both, structure minus orig | 30253 | 0.702 | 0.765 | -0.063 [-0.069, -0.058] | -0.072 [-0.078, -0.066] |
| pretrained, both, shift minus orig | 30253 | 0.701 | 0.765 | -0.064 [-0.071, -0.058] | -0.071 [-0.078, -0.063] |
| pretrained, both, structure minus shift | 30253 | 0.702 | 0.701 | +0.001 [-0.004, +0.006] | -0.001 [-0.005, +0.004] |
| retrained, all, structure minus orig | 33268 | 0.730 | 0.766 | -0.035 [-0.039, -0.031] | -0.040 [-0.044, -0.036] |
| retrained, all, shift minus orig | 33268 | 0.736 | 0.766 | -0.029 [-0.035, -0.024] | -0.031 [-0.035, -0.027] |
| retrained, all, structure minus shift | 33268 | 0.730 | 0.736 | -0.006 [-0.010, -0.001] | -0.009 [-0.012, -0.005] |
| retrained, both, structure minus orig | 30253 | 0.727 | 0.765 | -0.038 [-0.042, -0.034] | -0.043 [-0.047, -0.039] |
| retrained, both, shift minus orig | 30253 | 0.733 | 0.765 | -0.033 [-0.038, -0.027] | -0.034 [-0.038, -0.030] |
| retrained, both, structure minus shift | 30253 | 0.727 | 0.733 | -0.005 [-0.011, -0.000] | -0.009 [-0.013, -0.005] |

## nature

| model, pairs, contrast | n | bal | reference bal | diff bal | diff AUC |
|---|---|---|---|---|---|
| pretrained, all, nature minus orig | 33268 | 0.752 | 0.766 | -0.013 [-0.017, -0.009] | -0.014 [-0.018, -0.011] |
| pretrained, all, shift minus orig | 33268 | 0.752 | 0.766 | -0.013 [-0.018, -0.009] | -0.014 [-0.018, -0.010] |
| pretrained, all, nature minus shift | 33268 | 0.752 | 0.752 | +0.000 [-0.003, +0.003] | +0.000 [-0.001, +0.002] |
| pretrained, both, nature minus orig | 6272 | 0.682 | 0.740 | -0.058 [-0.072, -0.043] | -0.053 [-0.064, -0.038] |
| pretrained, both, shift minus orig | 6272 | 0.666 | 0.740 | -0.074 [-0.090, -0.059] | -0.054 [-0.067, -0.041] |
| pretrained, both, nature minus shift | 6272 | 0.682 | 0.666 | +0.016 [+0.005, +0.026] | +0.002 [-0.004, +0.008] |
| retrained, all, nature minus orig | 33268 | 0.759 | 0.766 | -0.007 [-0.010, -0.003] | -0.008 [-0.010, -0.006] |
| retrained, all, shift minus orig | 33268 | 0.761 | 0.766 | -0.005 [-0.008, -0.002] | -0.006 [-0.009, -0.004] |
| retrained, all, nature minus shift | 33268 | 0.759 | 0.761 | -0.002 [-0.004, +0.001] | -0.002 [-0.003, -0.000] |
| retrained, both, nature minus orig | 6272 | 0.693 | 0.740 | -0.047 [-0.059, -0.033] | -0.035 [-0.043, -0.027] |
| retrained, both, shift minus orig | 6272 | 0.700 | 0.740 | -0.040 [-0.052, -0.026] | -0.028 [-0.036, -0.019] |
| retrained, both, nature minus shift | 6272 | 0.693 | 0.700 | -0.008 [-0.016, +0.001] | -0.008 [-0.014, -0.001] |

## objects

| model, pairs, contrast | n | bal | reference bal | diff bal | diff AUC |
|---|---|---|---|---|---|
| pretrained, all, objects minus orig | 33268 | 0.754 | 0.766 | -0.011 [-0.014, -0.008] | -0.011 [-0.013, -0.009] |
| pretrained, all, shift minus orig | 33268 | 0.754 | 0.766 | -0.012 [-0.015, -0.009] | -0.011 [-0.013, -0.009] |
| pretrained, all, objects minus shift | 33268 | 0.754 | 0.754 | +0.000 [-0.002, +0.003] | -0.000 [-0.002, +0.002] |
| pretrained, both, objects minus orig | 16022 | 0.757 | 0.774 | -0.018 [-0.023, -0.012] | -0.017 [-0.021, -0.013] |
| pretrained, both, shift minus orig | 16022 | 0.758 | 0.774 | -0.016 [-0.022, -0.011] | -0.015 [-0.018, -0.011] |
| pretrained, both, objects minus shift | 16022 | 0.757 | 0.758 | -0.002 [-0.007, +0.003] | -0.002 [-0.006, +0.001] |
| retrained, all, objects minus orig | 33268 | 0.763 | 0.766 | -0.002 [-0.006, +0.001] | -0.005 [-0.006, -0.003] |
| retrained, all, shift minus orig | 33268 | 0.762 | 0.766 | -0.003 [-0.006, -0.001] | -0.005 [-0.006, -0.003] |
| retrained, all, objects minus shift | 33268 | 0.763 | 0.762 | +0.001 [-0.002, +0.005] | +0.000 [-0.002, +0.002] |
| retrained, both, objects minus orig | 16022 | 0.767 | 0.774 | -0.008 [-0.013, -0.003] | -0.009 [-0.011, -0.006] |
| retrained, both, shift minus orig | 16022 | 0.769 | 0.774 | -0.005 [-0.010, -0.001] | -0.007 [-0.009, -0.005] |
| retrained, both, objects minus shift | 16022 | 0.767 | 0.769 | -0.002 [-0.008, +0.003] | -0.002 [-0.005, +0.001] |
