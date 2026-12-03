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
| dino_clip_fb, all | 33268 | 21349 | 3491 | 3476 | 4952 | 0.87 | 0.415 [0.402, 0.430] | 0.587 | 0.253 | 0.447 [0.431, 0.463] |
| dino_clip_fb, same_scene | 16634 | 9660 | 1369 | 2455 | 3150 | 7.6e-70 | 0.452 [0.432, 0.471] | 0.697 | 0.337 | 0.465 [0.446, 0.484] |
| dino_clip_fb, neighbor | 8308 | 5282 | 1157 | 578 | 1291 | 1.4e-44 | 0.427 [0.399, 0.451] | 0.527 | 0.225 | 0.468 [0.440, 0.495] |
| dino_clip_fb, far | 8326 | 6407 | 965 | 443 | 511 | 7.6e-45 | 0.266 [0.249, 0.286] | 0.346 | 0.115 | 0.338 [0.314, 0.362] |
| dino_fb, all | 33268 | 20978 | 3862 | 3525 | 4903 | 9.2e-05 | 0.399 [0.386, 0.413] | 0.559 | 0.253 | 0.421 [0.406, 0.437] |
| dino_fb, same_scene | 16634 | 9206 | 1823 | 2322 | 3283 | 9.6e-15 | 0.442 [0.423, 0.461] | 0.643 | 0.337 | 0.431 [0.412, 0.449] |
| dino_fb, neighbor | 8308 | 5343 | 1096 | 700 | 1169 | 8.1e-21 | 0.394 [0.369, 0.415] | 0.516 | 0.225 | 0.427 [0.400, 0.451] |
| dino_fb, far | 8326 | 6429 | 943 | 503 | 451 | 2.7e-31 | 0.238 [0.217, 0.259] | 0.324 | 0.115 | 0.294 [0.268, 0.320] |
| vlm, all | 33268 | 22727 | 2113 | 1853 | 6575 | 3.9e-05 | 0.624 [0.610, 0.639] | 0.757 | 0.253 | 0.688 [0.674, 0.701] |
| vlm, same_scene | 16634 | 10001 | 1028 | 1187 | 4418 | 0.00078 | 0.666 [0.648, 0.683] | 0.811 | 0.337 | 0.700 [0.686, 0.713] |
| vlm, neighbor | 8308 | 5822 | 617 | 385 | 1484 | 2.3e-13 | 0.597 [0.577, 0.617] | 0.706 | 0.225 | 0.671 [0.653, 0.688] |
| vlm, far | 8326 | 6904 | 468 | 281 | 673 | 8.4e-12 | 0.473 [0.444, 0.503] | 0.590 | 0.115 | 0.595 [0.567, 0.623] |

## Combiner fits

| combiner | val pairs | val AUC | val AUC of inputs | val-best input | standardized coef |
|---|---|---|---|---|---|
| vlm4b+qwen_fb | 4000 | 0.8402 | vlm4b 0.8263, qwen_fb 0.8210 | vlm4b | vlm4b +0.87, qwen_fb +0.94 |
| vlm4b+dino_clip_fb | 4000 | 0.8455 | vlm4b 0.8263, dino_clip_fb 0.8264 | dino_clip_fb | vlm4b +0.87, dino_clip_fb +1.07 |
| vlm4b+qwen_fb+dino_clip_fb | 4000 | 0.8501 | vlm4b 0.8263, qwen_fb 0.8210, dino_clip_fb 0.8264 | dino_clip_fb | vlm4b +0.64, qwen_fb +0.57, dino_clip_fb +0.80 |
| qwen_fb+dino_clip_fb | 4000 | 0.8426 | qwen_fb 0.8210, dino_clip_fb 0.8264 | dino_clip_fb | qwen_fb +0.90, dino_clip_fb +1.05 |

## Combiner against single models

| combiner vs single, slice | pairs | combiner bal | single bal | diff bal | combiner AUC | single AUC | diff AUC |
|---|---|---|---|---|---|---|---|
| vlm4b+qwen_fb vs vlm4b (val best), all | 33268 | 0.766 | 0.747 | +0.019 [+0.013, +0.026] | 0.847 | 0.832 | +0.016 [+0.013, +0.018] |
| vlm4b+qwen_fb vs vlm4b (val best), neighbor | 24942 | 0.733 | 0.719 | +0.014 [+0.007, +0.020] | 0.813 | 0.796 | +0.016 [+0.014, +0.019] |
| vlm4b+qwen_fb vs vlm4b (val best), far | 24960 | 0.799 | 0.774 | +0.025 [+0.018, +0.032] | 0.882 | 0.867 | +0.015 [+0.012, +0.018] |
| vlm4b+qwen_fb vs qwen_fb, all | 33268 | 0.766 | 0.751 | +0.014 [+0.010, +0.018] | 0.847 | 0.828 | +0.020 [+0.017, +0.022] |
| vlm4b+qwen_fb vs qwen_fb, neighbor | 24942 | 0.733 | 0.724 | +0.009 [+0.004, +0.014] | 0.813 | 0.796 | +0.017 [+0.014, +0.020] |
| vlm4b+qwen_fb vs qwen_fb, far | 24960 | 0.799 | 0.779 | +0.020 [+0.015, +0.024] | 0.882 | 0.860 | +0.022 [+0.020, +0.024] |
| vlm4b+dino_clip_fb vs vlm4b, all | 33268 | 0.768 | 0.747 | +0.021 [+0.017, +0.026] | 0.850 | 0.832 | +0.018 [+0.015, +0.021] |
| vlm4b+dino_clip_fb vs vlm4b, neighbor | 24942 | 0.738 | 0.719 | +0.019 [+0.014, +0.024] | 0.815 | 0.796 | +0.018 [+0.014, +0.022] |
| vlm4b+dino_clip_fb vs vlm4b, far | 24960 | 0.798 | 0.774 | +0.024 [+0.018, +0.030] | 0.885 | 0.867 | +0.018 [+0.015, +0.022] |
| vlm4b+dino_clip_fb vs dino_clip_fb (val best), all | 33268 | 0.768 | 0.746 | +0.022 [+0.018, +0.026] | 0.850 | 0.826 | +0.024 [+0.021, +0.027] |
| vlm4b+dino_clip_fb vs dino_clip_fb (val best), neighbor | 24942 | 0.738 | 0.717 | +0.021 [+0.016, +0.026] | 0.815 | 0.792 | +0.022 [+0.019, +0.026] |
| vlm4b+dino_clip_fb vs dino_clip_fb (val best), far | 24960 | 0.798 | 0.776 | +0.023 [+0.019, +0.027] | 0.885 | 0.859 | +0.026 [+0.023, +0.028] |
| vlm4b+qwen_fb+dino_clip_fb vs vlm4b, all | 33268 | 0.771 | 0.747 | +0.025 [+0.020, +0.029] | 0.855 | 0.832 | +0.023 [+0.020, +0.026] |
| vlm4b+qwen_fb+dino_clip_fb vs vlm4b, neighbor | 24942 | 0.742 | 0.719 | +0.023 [+0.017, +0.028] | 0.820 | 0.796 | +0.024 [+0.019, +0.027] |
| vlm4b+qwen_fb+dino_clip_fb vs vlm4b, far | 24960 | 0.801 | 0.774 | +0.027 [+0.022, +0.031] | 0.890 | 0.867 | +0.023 [+0.020, +0.027] |
| vlm4b+qwen_fb+dino_clip_fb vs qwen_fb, all | 33268 | 0.771 | 0.751 | +0.020 [+0.014, +0.025] | 0.855 | 0.828 | +0.027 [+0.024, +0.031] |
| vlm4b+qwen_fb+dino_clip_fb vs qwen_fb, neighbor | 24942 | 0.742 | 0.724 | +0.018 [+0.012, +0.025] | 0.820 | 0.796 | +0.024 [+0.020, +0.029] |
| vlm4b+qwen_fb+dino_clip_fb vs qwen_fb, far | 24960 | 0.801 | 0.779 | +0.022 [+0.016, +0.027] | 0.890 | 0.860 | +0.030 [+0.027, +0.034] |
| vlm4b+qwen_fb+dino_clip_fb vs dino_clip_fb (val best), all | 33268 | 0.771 | 0.746 | +0.025 [+0.021, +0.030] | 0.855 | 0.826 | +0.029 [+0.026, +0.033] |
| vlm4b+qwen_fb+dino_clip_fb vs dino_clip_fb (val best), neighbor | 24942 | 0.742 | 0.717 | +0.025 [+0.020, +0.030] | 0.820 | 0.792 | +0.028 [+0.024, +0.032] |
| vlm4b+qwen_fb+dino_clip_fb vs dino_clip_fb (val best), far | 24960 | 0.801 | 0.776 | +0.025 [+0.020, +0.031] | 0.890 | 0.859 | +0.031 [+0.027, +0.034] |
| qwen_fb+dino_clip_fb vs qwen_fb, all | 33268 | 0.764 | 0.751 | +0.013 [+0.008, +0.017] | 0.845 | 0.828 | +0.018 [+0.014, +0.021] |
| qwen_fb+dino_clip_fb vs qwen_fb, neighbor | 24942 | 0.735 | 0.724 | +0.011 [+0.006, +0.016] | 0.811 | 0.796 | +0.016 [+0.012, +0.020] |
| qwen_fb+dino_clip_fb vs qwen_fb, far | 24960 | 0.794 | 0.779 | +0.015 [+0.010, +0.020] | 0.880 | 0.860 | +0.020 [+0.016, +0.023] |
| qwen_fb+dino_clip_fb vs dino_clip_fb (val best), all | 33268 | 0.764 | 0.746 | +0.018 [+0.014, +0.023] | 0.845 | 0.826 | +0.020 [+0.017, +0.023] |
| qwen_fb+dino_clip_fb vs dino_clip_fb (val best), neighbor | 24942 | 0.735 | 0.717 | +0.018 [+0.013, +0.023] | 0.811 | 0.792 | +0.019 [+0.016, +0.022] |
| qwen_fb+dino_clip_fb vs dino_clip_fb (val best), far | 24960 | 0.794 | 0.776 | +0.019 [+0.014, +0.023] | 0.880 | 0.859 | +0.020 [+0.017, +0.023] |
| vlm4b+qwen_fb+dino_clip_fb vs qwen_fb+dino_clip_fb, all | 33268 | 0.771 | 0.764 | +0.007 [+0.003, +0.011] | 0.855 | 0.845 | +0.010 [+0.008, +0.011] |
| vlm4b+qwen_fb+dino_clip_fb vs qwen_fb+dino_clip_fb, neighbor | 24942 | 0.742 | 0.735 | +0.007 [+0.003, +0.012] | 0.820 | 0.811 | +0.009 [+0.007, +0.011] |
| vlm4b+qwen_fb+dino_clip_fb vs qwen_fb+dino_clip_fb, far | 24960 | 0.801 | 0.794 | +0.007 [+0.002, +0.011] | 0.890 | 0.880 | +0.011 [+0.009, +0.012] |
