# D3: which region type carries the same-scene signal? (DINOv3 `_fb`, test main pairs, 64 movies)

Planned in advance (tasks.md 13 D3, run at the user's request on 2026-12-03 although D1 and D2 were conclusive). Regions: SegFormer-B2 trained on ADE20K, groups person, structure (walls, floors, buildings, doors, windows, stairs, ...), nature (sky, trees, water, ...), objects (all other classes), fixed before any result (`segment_regions.py`). `g` = the group blacked out, `shift` = the same mask moved (same pixel count). Pretrained = the DINOv3 `_fb` MLP trained on original frames, scored on masked frames; retrained = trained on masked frames. Each score set at its own val cutoff; differences on identical test pairs, 95% CI from 1,000 movie resamples. `both` = pairs with the group present on both shots.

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
| pretrained, all, person minus orig | 33268 | 0.697 | 0.763 | -0.065 [-0.073, -0.059] | -0.071 [-0.078, -0.065] |
| pretrained, all, shift minus orig | 33268 | 0.726 | 0.763 | -0.037 [-0.044, -0.031] | -0.040 [-0.045, -0.035] |
| pretrained, all, person minus shift | 33268 | 0.697 | 0.726 | -0.028 [-0.033, -0.023] | -0.032 [-0.036, -0.028] |
| pretrained, both, person minus orig | 27905 | 0.704 | 0.771 | -0.068 [-0.075, -0.060] | -0.072 [-0.079, -0.066] |
| pretrained, both, shift minus orig | 27905 | 0.731 | 0.771 | -0.040 [-0.047, -0.033] | -0.041 [-0.047, -0.037] |
| pretrained, both, person minus shift | 27905 | 0.704 | 0.731 | -0.027 [-0.033, -0.022] | -0.031 [-0.035, -0.026] |
| retrained, all, person minus orig | 33268 | 0.736 | 0.763 | -0.026 [-0.031, -0.021] | -0.028 [-0.031, -0.024] |
| retrained, all, shift minus orig | 33268 | 0.741 | 0.763 | -0.022 [-0.027, -0.017] | -0.022 [-0.025, -0.019] |
| retrained, all, person minus shift | 33268 | 0.736 | 0.741 | -0.004 [-0.009, +0.000] | -0.005 [-0.009, -0.002] |
| retrained, both, person minus orig | 27905 | 0.741 | 0.771 | -0.030 [-0.035, -0.024] | -0.030 [-0.034, -0.026] |
| retrained, both, shift minus orig | 27905 | 0.747 | 0.771 | -0.024 [-0.029, -0.019] | -0.024 [-0.027, -0.020] |
| retrained, both, person minus shift | 27905 | 0.741 | 0.747 | -0.006 [-0.010, -0.001] | -0.007 [-0.010, -0.002] |

## structure

| model, pairs, contrast | n | bal | reference bal | diff bal | diff AUC |
|---|---|---|---|---|---|
| pretrained, all, structure minus orig | 33268 | 0.701 | 0.763 | -0.061 [-0.067, -0.055] | -0.064 [-0.070, -0.058] |
| pretrained, all, shift minus orig | 33268 | 0.710 | 0.763 | -0.053 [-0.058, -0.047] | -0.054 [-0.061, -0.047] |
| pretrained, all, structure minus shift | 33268 | 0.701 | 0.710 | -0.009 [-0.013, -0.004] | -0.010 [-0.014, -0.006] |
| pretrained, both, structure minus orig | 30253 | 0.698 | 0.762 | -0.064 [-0.071, -0.058] | -0.069 [-0.075, -0.063] |
| pretrained, both, shift minus orig | 30253 | 0.706 | 0.762 | -0.056 [-0.062, -0.050] | -0.058 [-0.066, -0.052] |
| pretrained, both, structure minus shift | 30253 | 0.698 | 0.706 | -0.008 [-0.013, -0.003] | -0.010 [-0.015, -0.006] |
| retrained, all, structure minus orig | 33268 | 0.721 | 0.763 | -0.041 [-0.046, -0.036] | -0.040 [-0.043, -0.036] |
| retrained, all, shift minus orig | 33268 | 0.731 | 0.763 | -0.031 [-0.036, -0.026] | -0.029 [-0.033, -0.025] |
| retrained, all, structure minus shift | 33268 | 0.721 | 0.731 | -0.010 [-0.015, -0.005] | -0.010 [-0.014, -0.007] |
| retrained, both, structure minus orig | 30253 | 0.718 | 0.762 | -0.044 [-0.049, -0.038] | -0.043 [-0.047, -0.039] |
| retrained, both, shift minus orig | 30253 | 0.729 | 0.762 | -0.033 [-0.039, -0.027] | -0.032 [-0.036, -0.027] |
| retrained, both, structure minus shift | 30253 | 0.718 | 0.729 | -0.010 [-0.016, -0.005] | -0.011 [-0.015, -0.008] |

## nature

| model, pairs, contrast | n | bal | reference bal | diff bal | diff AUC |
|---|---|---|---|---|---|
| pretrained, all, nature minus orig | 33268 | 0.751 | 0.763 | -0.012 [-0.015, -0.008] | -0.013 [-0.017, -0.010] |
| pretrained, all, shift minus orig | 33268 | 0.752 | 0.763 | -0.010 [-0.014, -0.007] | -0.012 [-0.016, -0.008] |
| pretrained, all, nature minus shift | 33268 | 0.751 | 0.752 | -0.001 [-0.004, +0.001] | -0.001 [-0.003, -0.000] |
| pretrained, both, nature minus orig | 6272 | 0.686 | 0.729 | -0.043 [-0.056, -0.030] | -0.051 [-0.063, -0.038] |
| pretrained, both, shift minus orig | 6272 | 0.685 | 0.729 | -0.044 [-0.058, -0.030] | -0.050 [-0.062, -0.038] |
| pretrained, both, nature minus shift | 6272 | 0.686 | 0.685 | +0.001 [-0.008, +0.011] | -0.001 [-0.006, +0.006] |
| retrained, all, nature minus orig | 33268 | 0.755 | 0.763 | -0.008 [-0.011, -0.005] | -0.007 [-0.009, -0.005] |
| retrained, all, shift minus orig | 33268 | 0.755 | 0.763 | -0.007 [-0.010, -0.004] | -0.005 [-0.007, -0.003] |
| retrained, all, nature minus shift | 33268 | 0.755 | 0.755 | -0.001 [-0.004, +0.002] | -0.002 [-0.003, -0.000] |
| retrained, both, nature minus orig | 6272 | 0.695 | 0.729 | -0.034 [-0.044, -0.024] | -0.035 [-0.044, -0.025] |
| retrained, both, shift minus orig | 6272 | 0.695 | 0.729 | -0.035 [-0.045, -0.023] | -0.029 [-0.038, -0.020] |
| retrained, both, nature minus shift | 6272 | 0.695 | 0.695 | +0.001 [-0.009, +0.010] | -0.006 [-0.012, +0.000] |

## objects

| model, pairs, contrast | n | bal | reference bal | diff bal | diff AUC |
|---|---|---|---|---|---|
| pretrained, all, objects minus orig | 33268 | 0.755 | 0.763 | -0.008 [-0.011, -0.005] | -0.007 [-0.009, -0.005] |
| pretrained, all, shift minus orig | 33268 | 0.757 | 0.763 | -0.005 [-0.008, -0.003] | -0.005 [-0.006, -0.004] |
| pretrained, all, objects minus shift | 33268 | 0.755 | 0.757 | -0.002 [-0.005, +0.001] | -0.002 [-0.004, -0.001] |
| pretrained, both, objects minus orig | 16022 | 0.762 | 0.772 | -0.010 [-0.014, -0.005] | -0.012 [-0.015, -0.009] |
| pretrained, both, shift minus orig | 16022 | 0.765 | 0.772 | -0.007 [-0.011, -0.003] | -0.007 [-0.009, -0.005] |
| pretrained, both, objects minus shift | 16022 | 0.762 | 0.765 | -0.003 [-0.008, +0.001] | -0.005 [-0.008, -0.003] |
| retrained, all, objects minus orig | 33268 | 0.757 | 0.763 | -0.006 [-0.009, -0.003] | -0.004 [-0.006, -0.003] |
| retrained, all, shift minus orig | 33268 | 0.760 | 0.763 | -0.003 [-0.005, -0.000] | -0.003 [-0.005, -0.002] |
| retrained, all, objects minus shift | 33268 | 0.757 | 0.760 | -0.003 [-0.006, +0.001] | -0.001 [-0.002, +0.001] |
| retrained, both, objects minus orig | 16022 | 0.762 | 0.772 | -0.010 [-0.015, -0.006] | -0.008 [-0.011, -0.006] |
| retrained, both, shift minus orig | 16022 | 0.768 | 0.772 | -0.004 [-0.008, -0.000] | -0.005 [-0.007, -0.003] |
| retrained, both, objects minus shift | 16022 | 0.762 | 0.768 | -0.006 [-0.012, -0.001] | -0.003 [-0.006, -0.001] |
