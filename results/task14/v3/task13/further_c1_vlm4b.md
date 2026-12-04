# C1: do the VLM and the MLPs fail on the same pairs? (test, main pairs, 64 movies)

Planned in advance (tasks.md 13 C1). Right or wrong at each model's val cutoff. McNemar = exact binomial test on the discordant pairs (pairs are not independent inside a movie, so read p only as a rough guide; the movie-bootstrap CIs are the reliable part). Overlap = both wrong / at least one wrong. Combiners: logistic regression on standardized scores, fitted and cut on the 4,443 val pairs the VLM scored, applied to test; `diff` = combiner minus single model on identical pairs, 95% CI from 1,000 movie resamples.

VLM here = `vlm4b` (Qwen3-VL-4B-Instruct, same prompt and pairs, val = its 4,000 val pairs); in the error table the `vlm` row is the 2B VLM compared with it.

## Error agreement

| MLP, tier | pairs | both right | VLM only right | MLP only right | both wrong | McNemar p | overlap (both / either wrong) | P(VLM wrong given MLP wrong) | P(VLM wrong) | phi of errors |
|---|---|---|---|---|---|---|---|---|---|---|
| qwen_fb, all | 33268 | 21669 | 3171 | 3331 | 5097 | 0.049 | 0.439 [0.426, 0.454] | 0.616 | 0.253 | 0.480 [0.464, 0.497] |
| qwen_fb, same_scene | 16634 | 9933 | 1096 | 2475 | 3130 | 1e-120 | 0.467 [0.448, 0.487] | 0.741 | 0.337 | 0.498 [0.480, 0.517] |
| qwen_fb, neighbor | 8308 | 5322 | 1117 | 505 | 1364 | 3.1e-53 | 0.457 [0.429, 0.482] | 0.550 | 0.225 | 0.508 [0.481, 0.534] |
| qwen_fb, far | 8326 | 6414 | 958 | 351 | 603 | 2.3e-65 | 0.315 [0.292, 0.339] | 0.386 | 0.115 | 0.410 [0.385, 0.436] |
| dino_clip_fb, all | 33268 | 21901 | 2939 | 3609 | 4819 | 1.3e-16 | 0.424 [0.409, 0.440] | 0.621 | 0.253 | 0.466 [0.450, 0.485] |
| dino_clip_fb, same_scene | 16634 | 10033 | 996 | 2673 | 2932 | 7.7e-175 | 0.444 [0.424, 0.467] | 0.746 | 0.337 | 0.482 [0.462, 0.504] |
| dino_clip_fb, neighbor | 8308 | 5359 | 1080 | 517 | 1352 | 7.5e-46 | 0.458 [0.432, 0.482] | 0.556 | 0.225 | 0.510 [0.485, 0.532] |
| dino_clip_fb, far | 8326 | 6509 | 863 | 419 | 535 | 7.4e-36 | 0.294 [0.271, 0.318] | 0.383 | 0.115 | 0.378 [0.348, 0.408] |
| dino_fb, all | 33268 | 21826 | 3014 | 3545 | 4883 | 5.8e-11 | 0.427 [0.415, 0.440] | 0.618 | 0.253 | 0.468 [0.455, 0.484] |
| dino_fb, same_scene | 16634 | 9812 | 1217 | 2495 | 3110 | 1.6e-99 | 0.456 [0.435, 0.477] | 0.719 | 0.337 | 0.479 [0.459, 0.499] |
| dino_fb, neighbor | 8308 | 5453 | 986 | 592 | 1277 | 2.7e-23 | 0.447 [0.421, 0.471] | 0.564 | 0.225 | 0.497 [0.473, 0.522] |
| dino_fb, far | 8326 | 6561 | 811 | 458 | 496 | 2.6e-23 | 0.281 [0.257, 0.307] | 0.379 | 0.115 | 0.359 [0.329, 0.390] |
| vlm, all | 33268 | 22727 | 2113 | 1853 | 6575 | 3.9e-05 | 0.624 [0.610, 0.639] | 0.757 | 0.253 | 0.688 [0.674, 0.701] |
| vlm, same_scene | 16634 | 10001 | 1028 | 1187 | 4418 | 0.00078 | 0.666 [0.648, 0.683] | 0.811 | 0.337 | 0.700 [0.686, 0.713] |
| vlm, neighbor | 8308 | 5822 | 617 | 385 | 1484 | 2.3e-13 | 0.597 [0.577, 0.617] | 0.706 | 0.225 | 0.671 [0.653, 0.688] |
| vlm, far | 8326 | 6904 | 468 | 281 | 673 | 8.4e-12 | 0.473 [0.444, 0.503] | 0.590 | 0.115 | 0.595 [0.567, 0.623] |

## Combiner fits

| combiner | val pairs | val AUC | val AUC of inputs | val-best input | standardized coef |
|---|---|---|---|---|---|
| vlm4b+qwen_fb | 4000 | 0.8402 | vlm4b 0.8263, qwen_fb 0.8210 | vlm4b | vlm4b +0.87, qwen_fb +0.94 |
| vlm4b+dino_clip_fb | 4000 | 0.8529 | vlm4b 0.8263, dino_clip_fb 0.8423 | dino_clip_fb | vlm4b +0.70, dino_clip_fb +1.25 |
| vlm4b+qwen_fb+dino_clip_fb | 4000 | 0.8551 | vlm4b 0.8263, qwen_fb 0.8210, dino_clip_fb 0.8423 | dino_clip_fb | vlm4b +0.55, qwen_fb +0.44, dino_clip_fb +1.03 |
| qwen_fb+dino_clip_fb | 4000 | 0.8500 | qwen_fb 0.8210, dino_clip_fb 0.8423 | dino_clip_fb | qwen_fb +0.70, dino_clip_fb +1.27 |

## Combiner against single models

| combiner vs single, slice | pairs | combiner bal | single bal | diff bal | combiner AUC | single AUC | diff AUC |
|---|---|---|---|---|---|---|---|
| vlm4b+qwen_fb vs vlm4b (val best), all | 33268 | 0.766 | 0.747 | +0.019 [+0.013, +0.026] | 0.847 | 0.832 | +0.016 [+0.013, +0.018] |
| vlm4b+qwen_fb vs vlm4b (val best), neighbor | 24942 | 0.733 | 0.719 | +0.014 [+0.007, +0.020] | 0.813 | 0.796 | +0.016 [+0.014, +0.019] |
| vlm4b+qwen_fb vs vlm4b (val best), far | 24960 | 0.799 | 0.774 | +0.025 [+0.018, +0.032] | 0.882 | 0.867 | +0.015 [+0.012, +0.018] |
| vlm4b+qwen_fb vs qwen_fb, all | 33268 | 0.766 | 0.751 | +0.014 [+0.010, +0.018] | 0.847 | 0.828 | +0.020 [+0.017, +0.022] |
| vlm4b+qwen_fb vs qwen_fb, neighbor | 24942 | 0.733 | 0.724 | +0.009 [+0.004, +0.014] | 0.813 | 0.796 | +0.017 [+0.014, +0.020] |
| vlm4b+qwen_fb vs qwen_fb, far | 24960 | 0.799 | 0.779 | +0.020 [+0.015, +0.024] | 0.882 | 0.860 | +0.022 [+0.020, +0.024] |
| vlm4b+dino_clip_fb vs vlm4b, all | 33268 | 0.780 | 0.747 | +0.033 [+0.028, +0.039] | 0.858 | 0.832 | +0.026 [+0.023, +0.029] |
| vlm4b+dino_clip_fb vs vlm4b, neighbor | 24942 | 0.747 | 0.719 | +0.028 [+0.022, +0.034] | 0.822 | 0.796 | +0.026 [+0.022, +0.029] |
| vlm4b+dino_clip_fb vs vlm4b, far | 24960 | 0.812 | 0.774 | +0.038 [+0.031, +0.045] | 0.893 | 0.867 | +0.026 [+0.022, +0.030] |
| vlm4b+dino_clip_fb vs dino_clip_fb (val best), all | 33268 | 0.780 | 0.767 | +0.013 [+0.010, +0.016] | 0.858 | 0.845 | +0.013 [+0.011, +0.014] |
| vlm4b+dino_clip_fb vs dino_clip_fb (val best), neighbor | 24942 | 0.747 | 0.736 | +0.012 [+0.008, +0.015] | 0.822 | 0.811 | +0.011 [+0.009, +0.013] |
| vlm4b+dino_clip_fb vs dino_clip_fb (val best), far | 24960 | 0.812 | 0.798 | +0.014 [+0.011, +0.018] | 0.893 | 0.879 | +0.014 [+0.012, +0.016] |
| vlm4b+qwen_fb+dino_clip_fb vs vlm4b, all | 33268 | 0.781 | 0.747 | +0.034 [+0.029, +0.039] | 0.860 | 0.832 | +0.029 [+0.026, +0.032] |
| vlm4b+qwen_fb+dino_clip_fb vs vlm4b, neighbor | 24942 | 0.748 | 0.719 | +0.029 [+0.024, +0.035] | 0.825 | 0.796 | +0.029 [+0.025, +0.032] |
| vlm4b+qwen_fb+dino_clip_fb vs vlm4b, far | 24960 | 0.813 | 0.774 | +0.039 [+0.033, +0.044] | 0.895 | 0.867 | +0.029 [+0.025, +0.033] |
| vlm4b+qwen_fb+dino_clip_fb vs qwen_fb, all | 33268 | 0.781 | 0.751 | +0.029 [+0.024, +0.034] | 0.860 | 0.828 | +0.033 [+0.029, +0.036] |
| vlm4b+qwen_fb+dino_clip_fb vs qwen_fb, neighbor | 24942 | 0.748 | 0.724 | +0.025 [+0.019, +0.031] | 0.825 | 0.796 | +0.030 [+0.025, +0.034] |
| vlm4b+qwen_fb+dino_clip_fb vs qwen_fb, far | 24960 | 0.813 | 0.779 | +0.034 [+0.029, +0.039] | 0.895 | 0.860 | +0.036 [+0.032, +0.039] |
| vlm4b+qwen_fb+dino_clip_fb vs dino_clip_fb (val best), all | 33268 | 0.781 | 0.767 | +0.014 [+0.010, +0.017] | 0.860 | 0.845 | +0.015 [+0.013, +0.017] |
| vlm4b+qwen_fb+dino_clip_fb vs dino_clip_fb (val best), neighbor | 24942 | 0.748 | 0.736 | +0.013 [+0.008, +0.017] | 0.825 | 0.811 | +0.014 [+0.012, +0.017] |
| vlm4b+qwen_fb+dino_clip_fb vs dino_clip_fb (val best), far | 24960 | 0.813 | 0.798 | +0.015 [+0.010, +0.019] | 0.895 | 0.879 | +0.016 [+0.014, +0.019] |
| qwen_fb+dino_clip_fb vs qwen_fb, all | 33268 | 0.776 | 0.751 | +0.024 [+0.020, +0.029] | 0.854 | 0.828 | +0.027 [+0.023, +0.030] |
| qwen_fb+dino_clip_fb vs qwen_fb, neighbor | 24942 | 0.743 | 0.724 | +0.020 [+0.014, +0.026] | 0.820 | 0.796 | +0.024 [+0.021, +0.028] |
| qwen_fb+dino_clip_fb vs qwen_fb, far | 24960 | 0.808 | 0.779 | +0.029 [+0.024, +0.034] | 0.889 | 0.860 | +0.029 [+0.025, +0.032] |
| qwen_fb+dino_clip_fb vs dino_clip_fb (val best), all | 33268 | 0.776 | 0.767 | +0.009 [+0.005, +0.012] | 0.854 | 0.845 | +0.009 [+0.007, +0.011] |
| qwen_fb+dino_clip_fb vs dino_clip_fb (val best), neighbor | 24942 | 0.743 | 0.736 | +0.008 [+0.004, +0.012] | 0.820 | 0.811 | +0.009 [+0.007, +0.011] |
| qwen_fb+dino_clip_fb vs dino_clip_fb (val best), far | 24960 | 0.808 | 0.798 | +0.010 [+0.006, +0.013] | 0.889 | 0.879 | +0.009 [+0.008, +0.011] |
| vlm4b+qwen_fb+dino_clip_fb vs qwen_fb+dino_clip_fb, all | 33268 | 0.781 | 0.776 | +0.005 [+0.003, +0.007] | 0.860 | 0.854 | +0.006 [+0.005, +0.007] |
| vlm4b+qwen_fb+dino_clip_fb vs qwen_fb+dino_clip_fb, neighbor | 24942 | 0.748 | 0.743 | +0.005 [+0.002, +0.008] | 0.825 | 0.820 | +0.005 [+0.004, +0.007] |
| vlm4b+qwen_fb+dino_clip_fb vs qwen_fb+dino_clip_fb, far | 24960 | 0.813 | 0.808 | +0.005 [+0.002, +0.008] | 0.895 | 0.889 | +0.007 [+0.006, +0.008] |
