# D3: which region type carries the same-scene signal? (DINO `_fb`, test main pairs, 64 movies)

Planned in advance (tasks.md 13 D3, run at the user's request on 2026-12-03 although D1 and D2 were conclusive). Regions: SegFormer-B2 trained on ADE20K, groups person, structure (walls, floors, buildings, doors, windows, stairs, ...), nature (sky, trees, water, ...), objects (all other classes), fixed before any result (`segment_regions.py`). `g` = the group blacked out, `shift` = the same mask moved (same pixel count). Pretrained = the DINO `_fb` MLP trained on original frames, scored on masked frames; retrained = trained on masked frames. Each score set at its own val cutoff; differences on identical test pairs, 95% CI from 1,000 movie resamples. `both` = pairs with the group present on both shots.

## Readings

- After retraining, no single region type holds the scene signal. Blacking out structure, nature or objects costs about as much as blacking out the same mask moved elsewhere (retrained, all pairs, g minus shift AUC: structure +0.005 [+0.001, +0.009], nature -0.001 [-0.002, +0.000], objects -0.001 [-0.003, +0.002]; balanced accuracy +0.003, -0.001, +0.000, all three CIs include 0; only the structure AUC CI excludes 0, by 0.001). Walls and buildings, sky and trees, and props are each worth about what any equal area of the frame is worth.
- People are the one group that differs, in the direction of task 8b: removing their pixels costs the retrained model less than the moved mask (person minus shift +0.008 [+0.002, +0.014] balanced accuracy, +0.010 [+0.006, +0.015] AUC). Task 8b found the same sign with detector boxes for DINO `_fb` (+0.022 [+0.017, +0.027] AUC); the SegFormer mask covers the person only (mean share 0.376 of the frames that show a person, against 55.9% for the boxes on shots with a detected person, `blackout_b.md`), so it removes less background with each person.
- Absolute losses follow area. Retrained, all pairs, g minus orig: structure -0.035 (mean share of a test frame 0.446), person -0.021 (0.344), nature -0.009 (0.122), objects -0.009 (0.087). With all structure blacked out the retrained model still reaches 0.701 balanced accuracy (0.736 on whole frames), with people blacked out 0.716.
- On the 6,272 pairs with nature on both shots, removing nature costs more (retrained -0.046 [-0.061, -0.030] balanced accuracy), but the moved mask costs the same (-0.048 [-0.062, -0.033]; nature minus shift +0.002 [-0.008, +0.013]): even there, sky and trees are no more informative than the same area elsewhere.
- Without retraining the pattern differs and depends on the mask shape. The model trained on whole frames loses more from losing the person pixels than from the moved mask (person minus shift -0.018 [-0.023, -0.013] balanced accuracy, -0.017 [-0.021, -0.012] AUC) and less from losing structure (+0.021 [+0.017, +0.026], AUC +0.027 [+0.023, +0.032]). With detector boxes task 8b had the opposite sign for the pretrained person rows. As in 8b and D2, the pretrained rows mix in the shift to black regions, so the retrained rows are the test; they agree with D2 that a model trained on whole frames leans on people and does as well without them once retrained.
- Limits: one model (DINO `_fb`, img_1 only); ADE20K classes grouped into four coarse groups fixed in advance; no segmentation labels exist, but the person group matches the detector and MovieNet boxes well above chance and 30 of 40 frames looked clean by eye (`region_check.md`; black backdrops count as structure); the moved mask keeps the pixel count, not the position (people sit near the centre); 16 g minus shift contrasts read without correction.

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
| pretrained, all, person minus orig | 33268 | 0.642 | 0.736 | -0.094 [-0.101, -0.087] | -0.111 [-0.119, -0.103] |
| pretrained, all, shift minus orig | 33268 | 0.660 | 0.736 | -0.076 [-0.083, -0.069] | -0.094 [-0.103, -0.086] |
| pretrained, all, person minus shift | 33268 | 0.642 | 0.660 | -0.018 [-0.023, -0.013] | -0.017 [-0.021, -0.012] |
| pretrained, both, person minus orig | 27905 | 0.651 | 0.742 | -0.092 [-0.099, -0.083] | -0.108 [-0.116, -0.100] |
| pretrained, both, shift minus orig | 27905 | 0.665 | 0.742 | -0.078 [-0.086, -0.069] | -0.094 [-0.103, -0.086] |
| pretrained, both, person minus shift | 27905 | 0.651 | 0.665 | -0.014 [-0.020, -0.008] | -0.014 [-0.019, -0.009] |
| retrained, all, person minus orig | 33268 | 0.716 | 0.736 | -0.021 [-0.026, -0.015] | -0.021 [-0.025, -0.017] |
| retrained, all, shift minus orig | 33268 | 0.708 | 0.736 | -0.028 [-0.034, -0.023] | -0.031 [-0.036, -0.027] |
| retrained, all, person minus shift | 33268 | 0.716 | 0.708 | +0.008 [+0.002, +0.014] | +0.010 [+0.006, +0.015] |
| retrained, both, person minus orig | 27905 | 0.720 | 0.742 | -0.023 [-0.029, -0.016] | -0.023 [-0.028, -0.019] |
| retrained, both, shift minus orig | 27905 | 0.713 | 0.742 | -0.030 [-0.035, -0.024] | -0.033 [-0.038, -0.028] |
| retrained, both, person minus shift | 27905 | 0.720 | 0.713 | +0.007 [+0.001, +0.013] | +0.010 [+0.005, +0.015] |

## structure

| model, pairs, contrast | n | bal | reference bal | diff bal | diff AUC |
|---|---|---|---|---|---|
| pretrained, all, structure minus orig | 33268 | 0.674 | 0.736 | -0.062 [-0.068, -0.057] | -0.069 [-0.074, -0.063] |
| pretrained, all, shift minus orig | 33268 | 0.652 | 0.736 | -0.084 [-0.090, -0.077] | -0.096 [-0.103, -0.089] |
| pretrained, all, structure minus shift | 33268 | 0.674 | 0.652 | +0.021 [+0.017, +0.026] | +0.027 [+0.023, +0.032] |
| pretrained, both, structure minus orig | 30253 | 0.671 | 0.733 | -0.062 [-0.068, -0.057] | -0.071 [-0.077, -0.066] |
| pretrained, both, shift minus orig | 30253 | 0.649 | 0.733 | -0.084 [-0.091, -0.077] | -0.099 [-0.106, -0.091] |
| pretrained, both, structure minus shift | 30253 | 0.671 | 0.649 | +0.021 [+0.016, +0.026] | +0.027 [+0.023, +0.032] |
| retrained, all, structure minus orig | 33268 | 0.701 | 0.736 | -0.035 [-0.040, -0.031] | -0.037 [-0.040, -0.034] |
| retrained, all, shift minus orig | 33268 | 0.698 | 0.736 | -0.039 [-0.043, -0.034] | -0.041 [-0.046, -0.037] |
| retrained, all, structure minus shift | 33268 | 0.701 | 0.698 | +0.003 [-0.001, +0.008] | +0.005 [+0.001, +0.009] |
| retrained, both, structure minus orig | 30253 | 0.696 | 0.733 | -0.037 [-0.042, -0.032] | -0.039 [-0.042, -0.035] |
| retrained, both, shift minus orig | 30253 | 0.693 | 0.733 | -0.040 [-0.045, -0.035] | -0.044 [-0.049, -0.040] |
| retrained, both, structure minus shift | 30253 | 0.696 | 0.693 | +0.003 [-0.002, +0.008] | +0.006 [+0.001, +0.010] |

## nature

| model, pairs, contrast | n | bal | reference bal | diff bal | diff AUC |
|---|---|---|---|---|---|
| pretrained, all, nature minus orig | 33268 | 0.725 | 0.736 | -0.011 [-0.016, -0.007] | -0.016 [-0.021, -0.012] |
| pretrained, all, shift minus orig | 33268 | 0.722 | 0.736 | -0.015 [-0.019, -0.010] | -0.018 [-0.023, -0.014] |
| pretrained, all, nature minus shift | 33268 | 0.725 | 0.722 | +0.003 [+0.001, +0.006] | +0.002 [+0.000, +0.003] |
| pretrained, both, nature minus orig | 6272 | 0.670 | 0.725 | -0.055 [-0.071, -0.038] | -0.054 [-0.066, -0.041] |
| pretrained, both, shift minus orig | 6272 | 0.650 | 0.725 | -0.075 [-0.091, -0.058] | -0.068 [-0.083, -0.052] |
| pretrained, both, nature minus shift | 6272 | 0.670 | 0.650 | +0.020 [+0.009, +0.030] | +0.014 [+0.007, +0.023] |
| retrained, all, nature minus orig | 33268 | 0.727 | 0.736 | -0.009 [-0.014, -0.005] | -0.010 [-0.012, -0.007] |
| retrained, all, shift minus orig | 33268 | 0.728 | 0.736 | -0.008 [-0.012, -0.004] | -0.009 [-0.011, -0.006] |
| retrained, all, nature minus shift | 33268 | 0.727 | 0.728 | -0.001 [-0.004, +0.001] | -0.001 [-0.002, +0.000] |
| retrained, both, nature minus orig | 6272 | 0.679 | 0.725 | -0.046 [-0.061, -0.030] | -0.038 [-0.048, -0.028] |
| retrained, both, shift minus orig | 6272 | 0.677 | 0.725 | -0.048 [-0.062, -0.033] | -0.039 [-0.050, -0.027] |
| retrained, both, nature minus shift | 6272 | 0.679 | 0.677 | +0.002 [-0.008, +0.013] | +0.001 [-0.006, +0.009] |

## objects

| model, pairs, contrast | n | bal | reference bal | diff bal | diff AUC |
|---|---|---|---|---|---|
| pretrained, all, objects minus orig | 33268 | 0.720 | 0.736 | -0.016 [-0.020, -0.012] | -0.017 [-0.021, -0.014] |
| pretrained, all, shift minus orig | 33268 | 0.718 | 0.736 | -0.018 [-0.023, -0.014] | -0.020 [-0.024, -0.016] |
| pretrained, all, objects minus shift | 33268 | 0.720 | 0.718 | +0.002 [-0.000, +0.005] | +0.003 [+0.001, +0.006] |
| pretrained, both, objects minus orig | 16022 | 0.717 | 0.743 | -0.025 [-0.032, -0.018] | -0.026 [-0.031, -0.021] |
| pretrained, both, shift minus orig | 16022 | 0.712 | 0.743 | -0.031 [-0.038, -0.024] | -0.030 [-0.036, -0.024] |
| pretrained, both, objects minus shift | 16022 | 0.717 | 0.712 | +0.006 [+0.001, +0.011] | +0.005 [+0.000, +0.009] |
| retrained, all, objects minus orig | 33268 | 0.727 | 0.736 | -0.009 [-0.013, -0.005] | -0.010 [-0.013, -0.007] |
| retrained, all, shift minus orig | 33268 | 0.727 | 0.736 | -0.009 [-0.013, -0.005] | -0.009 [-0.012, -0.007] |
| retrained, all, objects minus shift | 33268 | 0.727 | 0.727 | +0.000 [-0.003, +0.004] | -0.001 [-0.003, +0.002] |
| retrained, both, objects minus orig | 16022 | 0.727 | 0.743 | -0.016 [-0.021, -0.009] | -0.014 [-0.018, -0.009] |
| retrained, both, shift minus orig | 16022 | 0.726 | 0.743 | -0.017 [-0.024, -0.011] | -0.013 [-0.018, -0.009] |
| retrained, both, objects minus shift | 16022 | 0.727 | 0.726 | +0.001 [-0.004, +0.007] | -0.000 [-0.004, +0.004] |
