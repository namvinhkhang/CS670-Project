# C1: do the VLM and the MLPs fail on the same pairs? (test, main pairs, 64 movies)

**Task 15 note:** run on `results/qwen8b/root`, where `qwen_fb` is MLP Qwen3-VL-Embedding-8B `_fb` and `dino_clip_fb` / `dino_fb` are DINOv3+CLIP / DINOv3 `_fb` (`scripts/pipelines/run_qwen8b_keyframes.sh ens`).

Planned in advance (tasks.md 13 C1). Right or wrong at each model's val cutoff. McNemar = exact binomial test on the discordant pairs (pairs are not independent inside a movie, so read p only as a rough guide; the movie-bootstrap CIs are the reliable part). Overlap = both wrong / at least one wrong. Combiners: logistic regression on standardized scores, fitted and cut on the 4,443 val pairs the VLM scored, applied to test; `diff` = combiner minus single model on identical pairs, 95% CI from 1,000 movie resamples.

VLM here = `vlm4b` (Qwen3-VL-4B-Instruct, same prompt and pairs, val = its 4,000 val pairs); in the error table the `vlm` row is the 2B VLM compared with it.

## Error agreement

| MLP, tier | pairs | both right | VLM only right | MLP only right | both wrong | McNemar p | overlap (both / either wrong) | P(VLM wrong given MLP wrong) | P(VLM wrong) | phi of errors |
|---|---|---|---|---|---|---|---|---|---|---|
| qwen_fb, all | 33268 | 21990 | 2850 | 3364 | 5064 | 7.4e-11 | 0.449 [0.435, 0.464] | 0.640 | 0.253 | 0.497 [0.481, 0.511] |
| qwen_fb, same_scene | 16634 | 10111 | 918 | 2588 | 3017 | 5.4e-182 | 0.463 [0.443, 0.482] | 0.767 | 0.337 | 0.506 [0.489, 0.523] |
| qwen_fb, neighbor | 8308 | 5343 | 1096 | 429 | 1440 | 2.1e-67 | 0.486 [0.460, 0.509] | 0.568 | 0.225 | 0.544 [0.519, 0.569] |
| qwen_fb, far | 8326 | 6536 | 836 | 347 | 607 | 5e-47 | 0.339 [0.314, 0.362] | 0.421 | 0.115 | 0.440 [0.412, 0.468] |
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
| vlm4b+qwen_fb | 4000 | 0.8465 | vlm4b 0.8263, qwen_fb 0.8357 | qwen_fb | vlm4b +0.71, qwen_fb +1.16 |
| vlm4b+dino_clip_fb | 4000 | 0.8529 | vlm4b 0.8263, dino_clip_fb 0.8423 | dino_clip_fb | vlm4b +0.70, dino_clip_fb +1.25 |
| vlm4b+qwen_fb+dino_clip_fb | 4000 | 0.8568 | vlm4b 0.8263, qwen_fb 0.8357, dino_clip_fb 0.8423 | dino_clip_fb | vlm4b +0.49, qwen_fb +0.62, dino_clip_fb +0.92 |
| qwen_fb+dino_clip_fb | 4000 | 0.8529 | qwen_fb 0.8357, dino_clip_fb 0.8423 | dino_clip_fb | qwen_fb +0.88, dino_clip_fb +1.10 |

## Combiner against single models

| combiner vs single, slice | pairs | combiner bal | single bal | diff bal | combiner AUC | single AUC | diff AUC |
|---|---|---|---|---|---|---|---|
| vlm4b+qwen_fb vs vlm4b, all | 33268 | 0.773 | 0.747 | +0.027 [+0.020, +0.033] | 0.854 | 0.832 | +0.022 [+0.019, +0.025] |
| vlm4b+qwen_fb vs vlm4b, neighbor | 24942 | 0.739 | 0.719 | +0.020 [+0.013, +0.027] | 0.818 | 0.796 | +0.021 [+0.017, +0.025] |
| vlm4b+qwen_fb vs vlm4b, far | 24960 | 0.808 | 0.774 | +0.033 [+0.026, +0.040] | 0.890 | 0.867 | +0.023 [+0.020, +0.027] |
| vlm4b+qwen_fb vs qwen_fb (val best), all | 33268 | 0.773 | 0.762 | +0.011 [+0.008, +0.014] | 0.854 | 0.842 | +0.011 [+0.010, +0.013] |
| vlm4b+qwen_fb vs qwen_fb (val best), neighbor | 24942 | 0.739 | 0.729 | +0.010 [+0.006, +0.013] | 0.818 | 0.807 | +0.011 [+0.008, +0.013] |
| vlm4b+qwen_fb vs qwen_fb (val best), far | 24960 | 0.808 | 0.795 | +0.013 [+0.008, +0.017] | 0.890 | 0.878 | +0.012 [+0.010, +0.014] |
| vlm4b+dino_clip_fb vs vlm4b, all | 33268 | 0.780 | 0.747 | +0.033 [+0.028, +0.039] | 0.858 | 0.832 | +0.026 [+0.023, +0.029] |
| vlm4b+dino_clip_fb vs vlm4b, neighbor | 24942 | 0.747 | 0.719 | +0.028 [+0.022, +0.034] | 0.822 | 0.796 | +0.026 [+0.022, +0.029] |
| vlm4b+dino_clip_fb vs vlm4b, far | 24960 | 0.812 | 0.774 | +0.038 [+0.031, +0.045] | 0.893 | 0.867 | +0.026 [+0.022, +0.030] |
| vlm4b+dino_clip_fb vs dino_clip_fb (val best), all | 33268 | 0.780 | 0.767 | +0.013 [+0.010, +0.016] | 0.858 | 0.845 | +0.013 [+0.011, +0.014] |
| vlm4b+dino_clip_fb vs dino_clip_fb (val best), neighbor | 24942 | 0.747 | 0.736 | +0.012 [+0.008, +0.015] | 0.822 | 0.811 | +0.011 [+0.009, +0.013] |
| vlm4b+dino_clip_fb vs dino_clip_fb (val best), far | 24960 | 0.812 | 0.798 | +0.014 [+0.011, +0.018] | 0.893 | 0.879 | +0.014 [+0.012, +0.016] |
| vlm4b+qwen_fb+dino_clip_fb vs vlm4b, all | 33268 | 0.783 | 0.747 | +0.036 [+0.031, +0.042] | 0.862 | 0.832 | +0.031 [+0.027, +0.034] |
| vlm4b+qwen_fb+dino_clip_fb vs vlm4b, neighbor | 24942 | 0.749 | 0.719 | +0.030 [+0.023, +0.036] | 0.826 | 0.796 | +0.030 [+0.026, +0.034] |
| vlm4b+qwen_fb+dino_clip_fb vs vlm4b, far | 24960 | 0.817 | 0.774 | +0.043 [+0.037, +0.049] | 0.898 | 0.867 | +0.031 [+0.027, +0.035] |
| vlm4b+qwen_fb+dino_clip_fb vs qwen_fb, all | 33268 | 0.783 | 0.762 | +0.021 [+0.017, +0.024] | 0.862 | 0.842 | +0.020 [+0.018, +0.022] |
| vlm4b+qwen_fb+dino_clip_fb vs qwen_fb, neighbor | 24942 | 0.749 | 0.729 | +0.020 [+0.016, +0.024] | 0.826 | 0.807 | +0.020 [+0.017, +0.023] |
| vlm4b+qwen_fb+dino_clip_fb vs qwen_fb, far | 24960 | 0.817 | 0.795 | +0.022 [+0.018, +0.027] | 0.898 | 0.878 | +0.020 [+0.018, +0.023] |
| vlm4b+qwen_fb+dino_clip_fb vs dino_clip_fb (val best), all | 33268 | 0.783 | 0.767 | +0.016 [+0.012, +0.020] | 0.862 | 0.845 | +0.017 [+0.015, +0.019] |
| vlm4b+qwen_fb+dino_clip_fb vs dino_clip_fb (val best), neighbor | 24942 | 0.749 | 0.736 | +0.013 [+0.009, +0.017] | 0.826 | 0.811 | +0.016 [+0.013, +0.018] |
| vlm4b+qwen_fb+dino_clip_fb vs dino_clip_fb (val best), far | 24960 | 0.817 | 0.798 | +0.019 [+0.014, +0.024] | 0.898 | 0.879 | +0.019 [+0.017, +0.021] |
| qwen_fb+dino_clip_fb vs qwen_fb, all | 33268 | 0.776 | 0.762 | +0.014 [+0.011, +0.018] | 0.858 | 0.842 | +0.015 [+0.013, +0.017] |
| qwen_fb+dino_clip_fb vs qwen_fb, neighbor | 24942 | 0.746 | 0.729 | +0.017 [+0.013, +0.021] | 0.822 | 0.807 | +0.015 [+0.013, +0.018] |
| qwen_fb+dino_clip_fb vs qwen_fb, far | 24960 | 0.806 | 0.795 | +0.011 [+0.007, +0.015] | 0.893 | 0.878 | +0.015 [+0.012, +0.018] |
| qwen_fb+dino_clip_fb vs dino_clip_fb (val best), all | 33268 | 0.776 | 0.767 | +0.009 [+0.006, +0.013] | 0.858 | 0.845 | +0.012 [+0.011, +0.014] |
| qwen_fb+dino_clip_fb vs dino_clip_fb (val best), neighbor | 24942 | 0.746 | 0.736 | +0.011 [+0.007, +0.014] | 0.822 | 0.811 | +0.011 [+0.009, +0.013] |
| qwen_fb+dino_clip_fb vs dino_clip_fb (val best), far | 24960 | 0.806 | 0.798 | +0.008 [+0.004, +0.012] | 0.893 | 0.879 | +0.014 [+0.012, +0.016] |
| vlm4b+qwen_fb+dino_clip_fb vs qwen_fb+dino_clip_fb, all | 33268 | 0.783 | 0.776 | +0.007 [+0.004, +0.009] | 0.862 | 0.858 | +0.005 [+0.004, +0.006] |
| vlm4b+qwen_fb+dino_clip_fb vs qwen_fb+dino_clip_fb, neighbor | 24942 | 0.749 | 0.746 | +0.003 [-0.000, +0.005] | 0.826 | 0.822 | +0.004 [+0.003, +0.006] |
| vlm4b+qwen_fb+dino_clip_fb vs qwen_fb+dino_clip_fb, far | 24960 | 0.817 | 0.806 | +0.011 [+0.008, +0.014] | 0.898 | 0.893 | +0.005 [+0.004, +0.006] |
