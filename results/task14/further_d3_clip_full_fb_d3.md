# D3: which region type carries the same-scene signal? (CLIP full frame `_fb`, test main pairs, 64 movies)

Planned in advance (tasks.md 13 D3, run at the user's request on 2026-12-03 although D1 and D2 were conclusive). Regions: SegFormer-B2 trained on ADE20K, groups person, structure (walls, floors, buildings, doors, windows, stairs, ...), nature (sky, trees, water, ...), objects (all other classes), fixed before any result (`segment_regions.py`). `g` = the group blacked out, `shift` = the same mask moved (same pixel count). Pretrained = the CLIP full frame `_fb` MLP trained on original frames, scored on masked frames; retrained = trained on masked frames. Each score set at its own val cutoff; differences on identical test pairs, 95% CI from 1,000 movie resamples. `both` = pairs with the group present on both shots.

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
| pretrained, all, person minus orig | 33268 | 0.629 | 0.721 | -0.092 [-0.100, -0.084] | -0.117 [-0.125, -0.108] |
| pretrained, all, shift minus orig | 33268 | 0.640 | 0.721 | -0.081 [-0.088, -0.075] | -0.102 [-0.110, -0.095] |
| pretrained, all, person minus shift | 33268 | 0.629 | 0.640 | -0.011 [-0.017, -0.005] | -0.014 [-0.020, -0.009] |
| pretrained, both, person minus orig | 27905 | 0.636 | 0.722 | -0.086 [-0.095, -0.077] | -0.107 [-0.116, -0.097] |
| pretrained, both, shift minus orig | 27905 | 0.642 | 0.722 | -0.080 [-0.087, -0.073] | -0.098 [-0.106, -0.090] |
| pretrained, both, person minus shift | 27905 | 0.636 | 0.642 | -0.006 [-0.012, +0.001] | -0.009 [-0.015, -0.002] |
| retrained, all, person minus orig | 33268 | 0.708 | 0.721 | -0.013 [-0.019, -0.007] | -0.018 [-0.024, -0.012] |
| retrained, all, shift minus orig | 33268 | 0.690 | 0.721 | -0.031 [-0.036, -0.025] | -0.037 [-0.043, -0.032] |
| retrained, all, person minus shift | 33268 | 0.708 | 0.690 | +0.017 [+0.012, +0.023] | +0.019 [+0.014, +0.024] |
| retrained, both, person minus orig | 27905 | 0.709 | 0.722 | -0.013 [-0.020, -0.006] | -0.019 [-0.026, -0.012] |
| retrained, both, shift minus orig | 27905 | 0.692 | 0.722 | -0.030 [-0.037, -0.024] | -0.039 [-0.044, -0.034] |
| retrained, both, person minus shift | 27905 | 0.709 | 0.692 | +0.017 [+0.011, +0.023] | +0.020 [+0.014, +0.026] |

## structure

| model, pairs, contrast | n | bal | reference bal | diff bal | diff AUC |
|---|---|---|---|---|---|
| pretrained, all, structure minus orig | 33268 | 0.662 | 0.721 | -0.059 [-0.065, -0.052] | -0.071 [-0.078, -0.065] |
| pretrained, all, shift minus orig | 33268 | 0.639 | 0.721 | -0.082 [-0.091, -0.073] | -0.103 [-0.113, -0.094] |
| pretrained, all, structure minus shift | 33268 | 0.662 | 0.639 | +0.023 [+0.017, +0.029] | +0.032 [+0.026, +0.038] |
| pretrained, both, structure minus orig | 30253 | 0.656 | 0.719 | -0.062 [-0.069, -0.055] | -0.076 [-0.082, -0.069] |
| pretrained, both, shift minus orig | 30253 | 0.635 | 0.719 | -0.083 [-0.093, -0.074] | -0.107 [-0.116, -0.098] |
| pretrained, both, structure minus shift | 30253 | 0.656 | 0.635 | +0.021 [+0.015, +0.027] | +0.031 [+0.024, +0.037] |
| retrained, all, structure minus orig | 33268 | 0.682 | 0.721 | -0.039 [-0.045, -0.033] | -0.045 [-0.050, -0.040] |
| retrained, all, shift minus orig | 33268 | 0.682 | 0.721 | -0.039 [-0.045, -0.032] | -0.047 [-0.053, -0.040] |
| retrained, all, structure minus shift | 33268 | 0.682 | 0.682 | -0.000 [-0.006, +0.006] | +0.002 [-0.004, +0.007] |
| retrained, both, structure minus orig | 30253 | 0.678 | 0.719 | -0.041 [-0.047, -0.034] | -0.049 [-0.054, -0.044] |
| retrained, both, shift minus orig | 30253 | 0.676 | 0.719 | -0.042 [-0.049, -0.036] | -0.052 [-0.058, -0.046] |
| retrained, both, structure minus shift | 30253 | 0.678 | 0.676 | +0.001 [-0.005, +0.008] | +0.003 [-0.003, +0.009] |

## nature

| model, pairs, contrast | n | bal | reference bal | diff bal | diff AUC |
|---|---|---|---|---|---|
| pretrained, all, nature minus orig | 33268 | 0.710 | 0.721 | -0.011 [-0.015, -0.008] | -0.016 [-0.020, -0.012] |
| pretrained, all, shift minus orig | 33268 | 0.707 | 0.721 | -0.014 [-0.018, -0.010] | -0.018 [-0.023, -0.014] |
| pretrained, all, nature minus shift | 33268 | 0.710 | 0.707 | +0.003 [+0.000, +0.006] | +0.003 [+0.000, +0.005] |
| pretrained, both, nature minus orig | 6272 | 0.651 | 0.709 | -0.058 [-0.069, -0.046] | -0.051 [-0.063, -0.039] |
| pretrained, both, shift minus orig | 6272 | 0.617 | 0.709 | -0.092 [-0.104, -0.079] | -0.065 [-0.079, -0.051] |
| pretrained, both, nature minus shift | 6272 | 0.651 | 0.617 | +0.034 [+0.024, +0.044] | +0.015 [+0.005, +0.026] |
| retrained, all, nature minus orig | 33268 | 0.715 | 0.721 | -0.006 [-0.010, -0.002] | -0.008 [-0.011, -0.005] |
| retrained, all, shift minus orig | 33268 | 0.717 | 0.721 | -0.004 [-0.008, -0.000] | -0.008 [-0.011, -0.005] |
| retrained, all, nature minus shift | 33268 | 0.715 | 0.717 | -0.001 [-0.004, +0.002] | +0.000 [-0.002, +0.002] |
| retrained, both, nature minus orig | 6272 | 0.662 | 0.709 | -0.047 [-0.058, -0.036] | -0.036 [-0.045, -0.027] |
| retrained, both, shift minus orig | 6272 | 0.655 | 0.709 | -0.054 [-0.069, -0.039] | -0.045 [-0.057, -0.034] |
| retrained, both, nature minus shift | 6272 | 0.662 | 0.655 | +0.006 [-0.006, +0.021] | +0.009 [-0.001, +0.019] |

## objects

| model, pairs, contrast | n | bal | reference bal | diff bal | diff AUC |
|---|---|---|---|---|---|
| pretrained, all, objects minus orig | 33268 | 0.696 | 0.721 | -0.025 [-0.030, -0.020] | -0.031 [-0.036, -0.027] |
| pretrained, all, shift minus orig | 33268 | 0.686 | 0.721 | -0.034 [-0.040, -0.029] | -0.040 [-0.045, -0.035] |
| pretrained, all, objects minus shift | 33268 | 0.696 | 0.686 | +0.009 [+0.006, +0.013] | +0.009 [+0.006, +0.011] |
| pretrained, both, objects minus orig | 16022 | 0.689 | 0.731 | -0.043 [-0.049, -0.037] | -0.043 [-0.049, -0.038] |
| pretrained, both, shift minus orig | 16022 | 0.672 | 0.731 | -0.059 [-0.067, -0.052] | -0.052 [-0.059, -0.046] |
| pretrained, both, objects minus shift | 16022 | 0.689 | 0.672 | +0.016 [+0.009, +0.023] | +0.009 [+0.003, +0.014] |
| retrained, all, objects minus orig | 33268 | 0.714 | 0.721 | -0.007 [-0.011, -0.003] | -0.013 [-0.016, -0.010] |
| retrained, all, shift minus orig | 33268 | 0.711 | 0.721 | -0.010 [-0.014, -0.006] | -0.013 [-0.016, -0.011] |
| retrained, all, objects minus shift | 33268 | 0.714 | 0.711 | +0.003 [-0.001, +0.006] | +0.001 [-0.002, +0.003] |
| retrained, both, objects minus orig | 16022 | 0.715 | 0.731 | -0.017 [-0.023, -0.011] | -0.021 [-0.025, -0.017] |
| retrained, both, shift minus orig | 16022 | 0.715 | 0.731 | -0.016 [-0.021, -0.010] | -0.019 [-0.023, -0.015] |
| retrained, both, objects minus shift | 16022 | 0.715 | 0.715 | -0.001 [-0.006, +0.005] | -0.001 [-0.005, +0.002] |
