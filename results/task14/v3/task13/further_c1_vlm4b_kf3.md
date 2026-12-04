# C1: do the VLM and the MLPs fail on the same pairs? (test, main pairs, 64 movies)

Planned in advance (tasks.md 13 C1). Right or wrong at each model's val cutoff. McNemar = exact binomial test on the discordant pairs (pairs are not independent inside a movie, so read p only as a rough guide; the movie-bootstrap CIs are the reliable part). Overlap = both wrong / at least one wrong. Combiners: logistic regression on standardized scores, fitted and cut on the 4,443 val pairs the VLM scored, applied to test; `diff` = combiner minus single model on identical pairs, 95% CI from 1,000 movie resamples.

VLM here = `vlm4b` (Qwen3-VL-4B-Instruct, same prompt and pairs, val = its 4,000 val pairs).

Every model uses its `_kf3` scores: three keyframes per shot. MLP and cosine features are the mean of the three keyframe features (task 11); the VLM score is the mean of its scores on the three same-index keyframe pairs (task 14).

## Error agreement

| MLP, tier | pairs | both right | VLM only right | MLP only right | both wrong | McNemar p | overlap (both / either wrong) | P(VLM wrong given MLP wrong) | P(VLM wrong) | phi of errors |
|---|---|---|---|---|---|---|---|---|---|---|
| qwen_fb, all | 33268 | 22199 | 2961 | 3169 | 4939 | 0.0082 | 0.446 [0.433, 0.462] | 0.625 | 0.244 | 0.496 [0.480, 0.513] |
| qwen_fb, same_scene | 16634 | 10376 | 983 | 2335 | 2940 | 3.5e-125 | 0.470 [0.449, 0.491] | 0.749 | 0.317 | 0.516 [0.497, 0.538] |
| qwen_fb, neighbor | 8308 | 5329 | 1088 | 489 | 1402 | 1.7e-52 | 0.471 [0.446, 0.494] | 0.563 | 0.228 | 0.523 [0.501, 0.546] |
| qwen_fb, far | 8326 | 6494 | 890 | 345 | 597 | 7e-56 | 0.326 [0.298, 0.353] | 0.401 | 0.113 | 0.424 [0.392, 0.457] |
| dino_clip_fb, all | 33268 | 22436 | 2724 | 3476 | 4632 | 1.3e-21 | 0.428 [0.412, 0.445] | 0.630 | 0.244 | 0.479 [0.461, 0.498] |
| dino_clip_fb, same_scene | 16634 | 10431 | 928 | 2521 | 2754 | 4.9e-168 | 0.444 [0.422, 0.467] | 0.748 | 0.317 | 0.494 [0.472, 0.515] |
| dino_clip_fb, neighbor | 8308 | 5393 | 1024 | 541 | 1350 | 1.1e-34 | 0.463 [0.438, 0.487] | 0.569 | 0.228 | 0.514 [0.489, 0.541] |
| dino_clip_fb, far | 8326 | 6612 | 772 | 414 | 528 | 1.5e-25 | 0.308 [0.283, 0.334] | 0.406 | 0.113 | 0.398 [0.368, 0.431] |
| dino_fb, all | 33268 | 22449 | 2711 | 3214 | 4894 | 6.8e-11 | 0.452 [0.437, 0.469] | 0.644 | 0.244 | 0.507 [0.490, 0.525] |
| dino_fb, same_scene | 16634 | 9979 | 1380 | 2049 | 3226 | 2.5e-30 | 0.485 [0.463, 0.507] | 0.700 | 0.317 | 0.510 [0.489, 0.530] |
| dino_fb, neighbor | 8308 | 5641 | 776 | 668 | 1223 | 0.0048 | 0.459 [0.430, 0.486] | 0.612 | 0.228 | 0.516 [0.486, 0.543] |
| dino_fb, far | 8326 | 6829 | 555 | 497 | 445 | 0.079 | 0.297 [0.266, 0.329] | 0.445 | 0.113 | 0.387 [0.349, 0.424] |

## Combiner fits

| combiner | val pairs | val AUC | val AUC of inputs | val-best input | standardized coef |
|---|---|---|---|---|---|
| vlm4b+qwen_fb | 4000 | 0.8512 | vlm4b 0.8350, qwen_fb 0.8364 | qwen_fb | vlm4b +0.84, qwen_fb +1.08 |
| vlm4b+dino_clip_fb | 4000 | 0.8592 | vlm4b 0.8350, dino_clip_fb 0.8482 | dino_clip_fb | vlm4b +0.74, dino_clip_fb +1.26 |
| vlm4b+qwen_fb+dino_clip_fb | 4000 | 0.8624 | vlm4b 0.8350, qwen_fb 0.8364, dino_clip_fb 0.8482 | dino_clip_fb | vlm4b +0.55, qwen_fb +0.56, dino_clip_fb +0.98 |
| qwen_fb+dino_clip_fb | 4000 | 0.8576 | qwen_fb 0.8364, dino_clip_fb 0.8482 | dino_clip_fb | qwen_fb +0.83, dino_clip_fb +1.21 |

## Combiner against single models

| combiner vs single, slice | pairs | combiner bal | single bal | diff bal | combiner AUC | single AUC | diff AUC |
|---|---|---|---|---|---|---|---|
| vlm4b+qwen_fb vs vlm4b, all | 33268 | 0.777 | 0.756 | +0.021 [+0.014, +0.027] | 0.857 | 0.840 | +0.017 [+0.014, +0.020] |
| vlm4b+qwen_fb vs vlm4b, neighbor | 24942 | 0.741 | 0.728 | +0.014 [+0.007, +0.020] | 0.822 | 0.804 | +0.018 [+0.015, +0.021] |
| vlm4b+qwen_fb vs vlm4b, far | 24960 | 0.812 | 0.785 | +0.028 [+0.020, +0.034] | 0.892 | 0.876 | +0.016 [+0.013, +0.019] |
| vlm4b+qwen_fb vs qwen_fb (val best), all | 33268 | 0.777 | 0.763 | +0.014 [+0.011, +0.017] | 0.857 | 0.841 | +0.016 [+0.014, +0.018] |
| vlm4b+qwen_fb vs qwen_fb (val best), neighbor | 24942 | 0.741 | 0.732 | +0.009 [+0.005, +0.013] | 0.822 | 0.808 | +0.014 [+0.011, +0.017] |
| vlm4b+qwen_fb vs qwen_fb (val best), far | 24960 | 0.812 | 0.793 | +0.020 [+0.016, +0.023] | 0.892 | 0.874 | +0.018 [+0.016, +0.020] |
| vlm4b+dino_clip_fb vs vlm4b, all | 33268 | 0.785 | 0.756 | +0.029 [+0.022, +0.036] | 0.867 | 0.840 | +0.027 [+0.023, +0.030] |
| vlm4b+dino_clip_fb vs vlm4b, neighbor | 24942 | 0.747 | 0.728 | +0.019 [+0.013, +0.026] | 0.831 | 0.804 | +0.026 [+0.023, +0.030] |
| vlm4b+dino_clip_fb vs vlm4b, far | 24960 | 0.823 | 0.785 | +0.038 [+0.030, +0.046] | 0.903 | 0.876 | +0.027 [+0.023, +0.031] |
| vlm4b+dino_clip_fb vs dino_clip_fb (val best), all | 33268 | 0.785 | 0.779 | +0.006 [+0.003, +0.009] | 0.867 | 0.856 | +0.011 [+0.009, +0.013] |
| vlm4b+dino_clip_fb vs dino_clip_fb (val best), neighbor | 24942 | 0.747 | 0.746 | +0.001 [-0.004, +0.004] | 0.831 | 0.821 | +0.010 [+0.008, +0.012] |
| vlm4b+dino_clip_fb vs dino_clip_fb (val best), far | 24960 | 0.823 | 0.811 | +0.012 [+0.008, +0.015] | 0.903 | 0.892 | +0.012 [+0.010, +0.013] |
| vlm4b+qwen_fb+dino_clip_fb vs vlm4b, all | 33268 | 0.791 | 0.756 | +0.034 [+0.029, +0.039] | 0.869 | 0.840 | +0.029 [+0.026, +0.032] |
| vlm4b+qwen_fb+dino_clip_fb vs vlm4b, neighbor | 24942 | 0.757 | 0.728 | +0.030 [+0.024, +0.036] | 0.834 | 0.804 | +0.029 [+0.025, +0.033] |
| vlm4b+qwen_fb+dino_clip_fb vs vlm4b, far | 24960 | 0.824 | 0.785 | +0.039 [+0.034, +0.044] | 0.905 | 0.876 | +0.029 [+0.025, +0.033] |
| vlm4b+qwen_fb+dino_clip_fb vs qwen_fb, all | 33268 | 0.791 | 0.763 | +0.028 [+0.024, +0.032] | 0.869 | 0.841 | +0.028 [+0.025, +0.031] |
| vlm4b+qwen_fb+dino_clip_fb vs qwen_fb, neighbor | 24942 | 0.757 | 0.732 | +0.025 [+0.020, +0.030] | 0.834 | 0.808 | +0.025 [+0.021, +0.029] |
| vlm4b+qwen_fb+dino_clip_fb vs qwen_fb, far | 24960 | 0.824 | 0.793 | +0.031 [+0.026, +0.036] | 0.905 | 0.874 | +0.031 [+0.027, +0.035] |
| vlm4b+qwen_fb+dino_clip_fb vs dino_clip_fb (val best), all | 33268 | 0.791 | 0.779 | +0.012 [+0.008, +0.015] | 0.869 | 0.856 | +0.013 [+0.011, +0.015] |
| vlm4b+qwen_fb+dino_clip_fb vs dino_clip_fb (val best), neighbor | 24942 | 0.757 | 0.746 | +0.011 [+0.006, +0.015] | 0.834 | 0.821 | +0.013 [+0.010, +0.015] |
| vlm4b+qwen_fb+dino_clip_fb vs dino_clip_fb (val best), far | 24960 | 0.824 | 0.811 | +0.013 [+0.008, +0.017] | 0.905 | 0.892 | +0.014 [+0.011, +0.016] |
| qwen_fb+dino_clip_fb vs qwen_fb, all | 33268 | 0.786 | 0.763 | +0.023 [+0.020, +0.027] | 0.864 | 0.841 | +0.023 [+0.020, +0.026] |
| qwen_fb+dino_clip_fb vs qwen_fb, neighbor | 24942 | 0.753 | 0.732 | +0.021 [+0.017, +0.025] | 0.829 | 0.808 | +0.021 [+0.018, +0.024] |
| qwen_fb+dino_clip_fb vs qwen_fb, far | 24960 | 0.819 | 0.793 | +0.026 [+0.021, +0.030] | 0.900 | 0.874 | +0.025 [+0.022, +0.029] |
| qwen_fb+dino_clip_fb vs dino_clip_fb (val best), all | 33268 | 0.786 | 0.779 | +0.007 [+0.004, +0.010] | 0.864 | 0.856 | +0.008 [+0.006, +0.010] |
| qwen_fb+dino_clip_fb vs dino_clip_fb (val best), neighbor | 24942 | 0.753 | 0.746 | +0.007 [+0.003, +0.011] | 0.829 | 0.821 | +0.009 [+0.006, +0.011] |
| qwen_fb+dino_clip_fb vs dino_clip_fb (val best), far | 24960 | 0.819 | 0.811 | +0.007 [+0.004, +0.011] | 0.900 | 0.892 | +0.008 [+0.006, +0.010] |
| vlm4b+qwen_fb+dino_clip_fb vs qwen_fb+dino_clip_fb, all | 33268 | 0.791 | 0.786 | +0.005 [+0.002, +0.007] | 0.869 | 0.864 | +0.005 [+0.004, +0.006] |
| vlm4b+qwen_fb+dino_clip_fb vs qwen_fb+dino_clip_fb, neighbor | 24942 | 0.757 | 0.753 | +0.004 [+0.001, +0.007] | 0.834 | 0.829 | +0.004 [+0.003, +0.006] |
| vlm4b+qwen_fb+dino_clip_fb vs qwen_fb+dino_clip_fb, far | 24960 | 0.824 | 0.819 | +0.005 [+0.002, +0.008] | 0.905 | 0.900 | +0.006 [+0.005, +0.007] |
