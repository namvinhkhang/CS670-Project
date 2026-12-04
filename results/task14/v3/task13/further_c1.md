# C1: do the VLM and the MLPs fail on the same pairs? (test, main pairs, 64 movies)

Planned in advance (tasks.md 13 C1). Right or wrong at each model's val cutoff. McNemar = exact binomial test on the discordant pairs (pairs are not independent inside a movie, so read p only as a rough guide; the movie-bootstrap CIs are the reliable part). Overlap = both wrong / at least one wrong. Combiners: logistic regression on standardized scores, fitted and cut on the 4,443 val pairs the VLM scored, applied to test; `diff` = combiner minus single model on identical pairs, 95% CI from 1,000 movie resamples.

## Error agreement

| MLP, tier | pairs | both right | VLM only right | MLP only right | both wrong | McNemar p | overlap (both / either wrong) | P(VLM wrong given MLP wrong) | P(VLM wrong) | phi of errors |
|---|---|---|---|---|---|---|---|---|---|---|
| qwen_fb, all | 33268 | 21718 | 2862 | 3282 | 5406 | 8.9e-08 | 0.468 [0.453, 0.482] | 0.654 | 0.261 | 0.514 [0.498, 0.530] |
| qwen_fb, same_scene | 16634 | 10162 | 1026 | 2246 | 3200 | 3.5e-103 | 0.494 [0.473, 0.514] | 0.757 | 0.327 | 0.535 [0.514, 0.554] |
| qwen_fb, neighbor | 8308 | 5212 | 995 | 615 | 1486 | 2.3e-21 | 0.480 [0.458, 0.501] | 0.599 | 0.253 | 0.520 [0.496, 0.540] |
| qwen_fb, far | 8326 | 6344 | 841 | 421 | 720 | 1.1e-32 | 0.363 [0.336, 0.389] | 0.461 | 0.137 | 0.453 [0.424, 0.478] |
| dino_clip_fb, all | 33268 | 21812 | 2768 | 3698 | 4990 | 5.7e-31 | 0.436 [0.422, 0.450] | 0.643 | 0.261 | 0.480 [0.463, 0.497] |
| dino_clip_fb, same_scene | 16634 | 10200 | 988 | 2506 | 2940 | 4e-150 | 0.457 [0.437, 0.478] | 0.748 | 0.327 | 0.499 [0.480, 0.519] |
| dino_clip_fb, neighbor | 8308 | 5200 | 1007 | 676 | 1425 | 7e-16 | 0.458 [0.434, 0.480] | 0.586 | 0.253 | 0.493 [0.469, 0.517] |
| dino_clip_fb, far | 8326 | 6412 | 773 | 516 | 625 | 8.4e-13 | 0.327 [0.293, 0.356] | 0.447 | 0.137 | 0.405 [0.367, 0.440] |
| dino_fb, all | 33268 | 21753 | 2827 | 3618 | 5070 | 6.7e-23 | 0.440 [0.427, 0.454] | 0.642 | 0.261 | 0.484 [0.470, 0.499] |
| dino_fb, same_scene | 16634 | 9990 | 1198 | 2317 | 3129 | 1.1e-80 | 0.471 [0.450, 0.491] | 0.723 | 0.327 | 0.500 [0.480, 0.520] |
| dino_fb, neighbor | 8308 | 5304 | 903 | 741 | 1360 | 7.1e-05 | 0.453 [0.427, 0.475] | 0.601 | 0.253 | 0.490 [0.465, 0.514] |
| dino_fb, far | 8326 | 6459 | 726 | 560 | 581 | 4.1e-06 | 0.311 [0.283, 0.338] | 0.445 | 0.137 | 0.386 [0.354, 0.417] |

## Combiner fits

| combiner | val pairs | val AUC | val AUC of inputs | val-best input | standardized coef |
|---|---|---|---|---|---|
| vlm+qwen_fb | 4443 | 0.8321 | vlm 0.8087, qwen_fb 0.8214 | qwen_fb | vlm +0.70, qwen_fb +1.07 |
| vlm+dino_clip_fb | 4443 | 0.8484 | vlm 0.8087, dino_clip_fb 0.8435 | dino_clip_fb | vlm +0.52, dino_clip_fb +1.41 |
| vlm+qwen_fb+dino_clip_fb | 4443 | 0.8518 | vlm 0.8087, qwen_fb 0.8214, dino_clip_fb 0.8435 | dino_clip_fb | vlm +0.29, qwen_fb +0.53, dino_clip_fb +1.18 |
| qwen_fb+dino_clip_fb | 4443 | 0.8506 | qwen_fb 0.8214, dino_clip_fb 0.8435 | dino_clip_fb | qwen_fb +0.68, dino_clip_fb +1.29 |

## Combiner against single models

| combiner vs single, slice | pairs | combiner bal | single bal | diff bal | combiner AUC | single AUC | diff AUC |
|---|---|---|---|---|---|---|---|
| vlm+qwen_fb vs vlm, all | 33268 | 0.760 | 0.739 | +0.021 [+0.015, +0.027] | 0.839 | 0.816 | +0.023 [+0.020, +0.026] |
| vlm+qwen_fb vs vlm, neighbor | 24942 | 0.727 | 0.710 | +0.017 [+0.010, +0.024] | 0.804 | 0.780 | +0.024 [+0.021, +0.027] |
| vlm+qwen_fb vs vlm, far | 24960 | 0.792 | 0.768 | +0.024 [+0.018, +0.030] | 0.873 | 0.851 | +0.022 [+0.019, +0.025] |
| vlm+qwen_fb vs qwen_fb (val best), all | 33268 | 0.760 | 0.751 | +0.008 [+0.005, +0.011] | 0.839 | 0.828 | +0.011 [+0.009, +0.013] |
| vlm+qwen_fb vs qwen_fb (val best), neighbor | 24942 | 0.727 | 0.724 | +0.004 [-0.001, +0.008] | 0.804 | 0.796 | +0.009 [+0.006, +0.011] |
| vlm+qwen_fb vs qwen_fb (val best), far | 24960 | 0.792 | 0.779 | +0.013 [+0.009, +0.016] | 0.873 | 0.860 | +0.013 [+0.012, +0.015] |
| vlm+dino_clip_fb vs vlm, all | 33268 | 0.772 | 0.739 | +0.033 [+0.027, +0.038] | 0.852 | 0.816 | +0.037 [+0.033, +0.040] |
| vlm+dino_clip_fb vs vlm, neighbor | 24942 | 0.741 | 0.710 | +0.031 [+0.024, +0.038] | 0.817 | 0.780 | +0.037 [+0.032, +0.041] |
| vlm+dino_clip_fb vs vlm, far | 24960 | 0.802 | 0.768 | +0.034 [+0.028, +0.040] | 0.887 | 0.851 | +0.036 [+0.032, +0.041] |
| vlm+dino_clip_fb vs dino_clip_fb (val best), all | 33268 | 0.772 | 0.767 | +0.005 [+0.002, +0.007] | 0.852 | 0.845 | +0.007 [+0.006, +0.008] |
| vlm+dino_clip_fb vs dino_clip_fb (val best), neighbor | 24942 | 0.741 | 0.736 | +0.006 [+0.003, +0.009] | 0.817 | 0.811 | +0.006 [+0.004, +0.007] |
| vlm+dino_clip_fb vs dino_clip_fb (val best), far | 24960 | 0.802 | 0.798 | +0.004 [+0.001, +0.007] | 0.887 | 0.879 | +0.008 [+0.007, +0.010] |
| vlm+qwen_fb+dino_clip_fb vs vlm, all | 33268 | 0.775 | 0.739 | +0.036 [+0.031, +0.041] | 0.856 | 0.816 | +0.041 [+0.037, +0.044] |
| vlm+qwen_fb+dino_clip_fb vs vlm, neighbor | 24942 | 0.744 | 0.710 | +0.035 [+0.027, +0.041] | 0.821 | 0.780 | +0.041 [+0.036, +0.045] |
| vlm+qwen_fb+dino_clip_fb vs vlm, far | 24960 | 0.806 | 0.768 | +0.038 [+0.033, +0.043] | 0.891 | 0.851 | +0.040 [+0.036, +0.044] |
| vlm+qwen_fb+dino_clip_fb vs qwen_fb, all | 33268 | 0.775 | 0.751 | +0.024 [+0.019, +0.029] | 0.856 | 0.828 | +0.028 [+0.025, +0.032] |
| vlm+qwen_fb+dino_clip_fb vs qwen_fb, neighbor | 24942 | 0.744 | 0.724 | +0.021 [+0.015, +0.027] | 0.821 | 0.796 | +0.026 [+0.022, +0.029] |
| vlm+qwen_fb+dino_clip_fb vs qwen_fb, far | 24960 | 0.806 | 0.779 | +0.027 [+0.021, +0.032] | 0.891 | 0.860 | +0.031 [+0.027, +0.035] |
| vlm+qwen_fb+dino_clip_fb vs dino_clip_fb (val best), all | 33268 | 0.775 | 0.767 | +0.008 [+0.005, +0.011] | 0.856 | 0.845 | +0.011 [+0.009, +0.013] |
| vlm+qwen_fb+dino_clip_fb vs dino_clip_fb (val best), neighbor | 24942 | 0.744 | 0.736 | +0.009 [+0.005, +0.013] | 0.821 | 0.811 | +0.010 [+0.008, +0.012] |
| vlm+qwen_fb+dino_clip_fb vs dino_clip_fb (val best), far | 24960 | 0.806 | 0.798 | +0.008 [+0.004, +0.012] | 0.891 | 0.879 | +0.012 [+0.010, +0.014] |
| qwen_fb+dino_clip_fb vs qwen_fb, all | 33268 | 0.776 | 0.751 | +0.024 [+0.020, +0.029] | 0.854 | 0.828 | +0.026 [+0.023, +0.030] |
| qwen_fb+dino_clip_fb vs qwen_fb, neighbor | 24942 | 0.744 | 0.724 | +0.020 [+0.014, +0.026] | 0.820 | 0.796 | +0.024 [+0.021, +0.028] |
| qwen_fb+dino_clip_fb vs qwen_fb, far | 24960 | 0.808 | 0.779 | +0.029 [+0.024, +0.034] | 0.889 | 0.860 | +0.029 [+0.025, +0.033] |
| qwen_fb+dino_clip_fb vs dino_clip_fb (val best), all | 33268 | 0.776 | 0.767 | +0.009 [+0.006, +0.012] | 0.854 | 0.845 | +0.009 [+0.007, +0.011] |
| qwen_fb+dino_clip_fb vs dino_clip_fb (val best), neighbor | 24942 | 0.744 | 0.736 | +0.008 [+0.004, +0.012] | 0.820 | 0.811 | +0.009 [+0.007, +0.011] |
| qwen_fb+dino_clip_fb vs dino_clip_fb (val best), far | 24960 | 0.808 | 0.798 | +0.010 [+0.006, +0.014] | 0.889 | 0.879 | +0.009 [+0.008, +0.011] |
| vlm+qwen_fb+dino_clip_fb vs qwen_fb+dino_clip_fb, all | 33268 | 0.775 | 0.776 | -0.001 [-0.003, +0.001] | 0.856 | 0.854 | +0.002 [+0.001, +0.002] |
| vlm+qwen_fb+dino_clip_fb vs qwen_fb+dino_clip_fb, neighbor | 24942 | 0.744 | 0.744 | +0.001 [-0.002, +0.003] | 0.821 | 0.820 | +0.001 [+0.001, +0.002] |
| vlm+qwen_fb+dino_clip_fb vs qwen_fb+dino_clip_fb, far | 24960 | 0.806 | 0.808 | -0.002 [-0.005, +0.000] | 0.891 | 0.889 | +0.003 [+0.002, +0.003] |
