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
| dino_clip_fb, all | 33268 | 21993 | 3167 | 3219 | 4889 | 0.52 | 0.434 [0.416, 0.452] | 0.607 | 0.244 | 0.478 [0.459, 0.498] |
| dino_clip_fb, same_scene | 16634 | 9925 | 1434 | 2112 | 3163 | 4e-30 | 0.471 [0.449, 0.494] | 0.688 | 0.317 | 0.493 [0.470, 0.514] |
| dino_clip_fb, neighbor | 8308 | 5425 | 992 | 620 | 1271 | 1.7e-20 | 0.441 [0.413, 0.468] | 0.562 | 0.228 | 0.487 [0.458, 0.514] |
| dino_clip_fb, far | 8326 | 6643 | 741 | 487 | 455 | 4.3e-13 | 0.270 [0.245, 0.297] | 0.380 | 0.113 | 0.346 [0.312, 0.381] |
| dino_fb, all | 33268 | 21483 | 3677 | 3459 | 4649 | 0.01 | 0.394 [0.380, 0.410] | 0.558 | 0.244 | 0.423 [0.407, 0.440] |
| dino_fb, same_scene | 16634 | 9913 | 1446 | 2363 | 2912 | 2.6e-50 | 0.433 [0.412, 0.455] | 0.668 | 0.317 | 0.450 [0.427, 0.471] |
| dino_fb, neighbor | 8308 | 5208 | 1209 | 621 | 1270 | 1.4e-43 | 0.410 [0.384, 0.434] | 0.512 | 0.228 | 0.443 [0.419, 0.466] |
| dino_fb, far | 8326 | 6362 | 1022 | 475 | 467 | 3.1e-46 | 0.238 [0.218, 0.258] | 0.314 | 0.113 | 0.295 [0.270, 0.321] |

## Combiner fits

| combiner | val pairs | val AUC | val AUC of inputs | val-best input | standardized coef |
|---|---|---|---|---|---|
| vlm4b+qwen_fb | 4000 | 0.8512 | vlm4b 0.8350, qwen_fb 0.8364 | qwen_fb | vlm4b +0.84, qwen_fb +1.08 |
| vlm4b+dino_clip_fb | 4000 | 0.8536 | vlm4b 0.8350, dino_clip_fb 0.8353 | dino_clip_fb | vlm4b +0.89, dino_clip_fb +1.10 |
| vlm4b+qwen_fb+dino_clip_fb | 4000 | 0.8588 | vlm4b 0.8350, qwen_fb 0.8364, dino_clip_fb 0.8353 | qwen_fb | vlm4b +0.62, qwen_fb +0.70, dino_clip_fb +0.76 |
| qwen_fb+dino_clip_fb | 4000 | 0.8523 | qwen_fb 0.8364, dino_clip_fb 0.8353 | qwen_fb | qwen_fb +1.03, dino_clip_fb +1.00 |

## Combiner against single models

| combiner vs single, slice | pairs | combiner bal | single bal | diff bal | combiner AUC | single AUC | diff AUC |
|---|---|---|---|---|---|---|---|
| vlm4b+qwen_fb vs vlm4b, all | 33268 | 0.777 | 0.756 | +0.021 [+0.014, +0.027] | 0.857 | 0.840 | +0.017 [+0.014, +0.020] |
| vlm4b+qwen_fb vs vlm4b, neighbor | 24942 | 0.741 | 0.728 | +0.014 [+0.007, +0.020] | 0.822 | 0.804 | +0.018 [+0.015, +0.021] |
| vlm4b+qwen_fb vs vlm4b, far | 24960 | 0.812 | 0.785 | +0.028 [+0.020, +0.034] | 0.892 | 0.876 | +0.016 [+0.013, +0.019] |
| vlm4b+qwen_fb vs qwen_fb (val best), all | 33268 | 0.777 | 0.763 | +0.014 [+0.011, +0.017] | 0.857 | 0.841 | +0.016 [+0.014, +0.018] |
| vlm4b+qwen_fb vs qwen_fb (val best), neighbor | 24942 | 0.741 | 0.732 | +0.009 [+0.005, +0.013] | 0.822 | 0.808 | +0.014 [+0.011, +0.017] |
| vlm4b+qwen_fb vs qwen_fb (val best), far | 24960 | 0.812 | 0.793 | +0.020 [+0.016, +0.023] | 0.892 | 0.874 | +0.018 [+0.016, +0.020] |
| vlm4b+dino_clip_fb vs vlm4b, all | 33268 | 0.777 | 0.756 | +0.021 [+0.017, +0.025] | 0.860 | 0.840 | +0.020 [+0.016, +0.023] |
| vlm4b+dino_clip_fb vs vlm4b, neighbor | 24942 | 0.745 | 0.728 | +0.017 [+0.012, +0.022] | 0.823 | 0.804 | +0.019 [+0.015, +0.023] |
| vlm4b+dino_clip_fb vs vlm4b, far | 24960 | 0.810 | 0.785 | +0.025 [+0.021, +0.030] | 0.897 | 0.876 | +0.020 [+0.017, +0.024] |
| vlm4b+dino_clip_fb vs dino_clip_fb (val best), all | 33268 | 0.777 | 0.758 | +0.020 [+0.015, +0.024] | 0.860 | 0.840 | +0.020 [+0.017, +0.022] |
| vlm4b+dino_clip_fb vs dino_clip_fb (val best), neighbor | 24942 | 0.745 | 0.726 | +0.019 [+0.014, +0.024] | 0.823 | 0.805 | +0.019 [+0.015, +0.022] |
| vlm4b+dino_clip_fb vs dino_clip_fb (val best), far | 24960 | 0.810 | 0.790 | +0.020 [+0.015, +0.025] | 0.897 | 0.876 | +0.021 [+0.018, +0.023] |
| vlm4b+qwen_fb+dino_clip_fb vs vlm4b, all | 33268 | 0.784 | 0.756 | +0.028 [+0.022, +0.034] | 0.865 | 0.840 | +0.025 [+0.021, +0.028] |
| vlm4b+qwen_fb+dino_clip_fb vs vlm4b, neighbor | 24942 | 0.750 | 0.728 | +0.022 [+0.015, +0.029] | 0.829 | 0.804 | +0.025 [+0.021, +0.029] |
| vlm4b+qwen_fb+dino_clip_fb vs vlm4b, far | 24960 | 0.819 | 0.785 | +0.034 [+0.028, +0.039] | 0.901 | 0.876 | +0.024 [+0.021, +0.028] |
| vlm4b+qwen_fb+dino_clip_fb vs qwen_fb (val best), all | 33268 | 0.784 | 0.763 | +0.022 [+0.018, +0.025] | 0.865 | 0.841 | +0.024 [+0.021, +0.027] |
| vlm4b+qwen_fb+dino_clip_fb vs qwen_fb (val best), neighbor | 24942 | 0.750 | 0.732 | +0.017 [+0.013, +0.022] | 0.829 | 0.808 | +0.021 [+0.017, +0.024] |
| vlm4b+qwen_fb+dino_clip_fb vs qwen_fb (val best), far | 24960 | 0.819 | 0.793 | +0.026 [+0.021, +0.030] | 0.901 | 0.874 | +0.027 [+0.023, +0.030] |
| vlm4b+qwen_fb+dino_clip_fb vs dino_clip_fb, all | 33268 | 0.784 | 0.758 | +0.026 [+0.022, +0.030] | 0.865 | 0.840 | +0.025 [+0.021, +0.028] |
| vlm4b+qwen_fb+dino_clip_fb vs dino_clip_fb, neighbor | 24942 | 0.750 | 0.726 | +0.024 [+0.019, +0.029] | 0.829 | 0.805 | +0.024 [+0.020, +0.028] |
| vlm4b+qwen_fb+dino_clip_fb vs dino_clip_fb, far | 24960 | 0.819 | 0.790 | +0.029 [+0.023, +0.034] | 0.901 | 0.876 | +0.025 [+0.022, +0.028] |
| qwen_fb+dino_clip_fb vs qwen_fb (val best), all | 33268 | 0.776 | 0.763 | +0.014 [+0.010, +0.017] | 0.857 | 0.841 | +0.016 [+0.013, +0.019] |
| qwen_fb+dino_clip_fb vs qwen_fb (val best), neighbor | 24942 | 0.743 | 0.732 | +0.010 [+0.006, +0.014] | 0.822 | 0.808 | +0.014 [+0.011, +0.017] |
| qwen_fb+dino_clip_fb vs qwen_fb (val best), far | 24960 | 0.809 | 0.793 | +0.017 [+0.012, +0.020] | 0.892 | 0.874 | +0.018 [+0.015, +0.021] |
| qwen_fb+dino_clip_fb vs dino_clip_fb, all | 33268 | 0.776 | 0.758 | +0.018 [+0.014, +0.022] | 0.857 | 0.840 | +0.017 [+0.014, +0.020] |
| qwen_fb+dino_clip_fb vs dino_clip_fb, neighbor | 24942 | 0.743 | 0.726 | +0.017 [+0.012, +0.022] | 0.822 | 0.805 | +0.018 [+0.014, +0.021] |
| qwen_fb+dino_clip_fb vs dino_clip_fb, far | 24960 | 0.809 | 0.790 | +0.019 [+0.015, +0.024] | 0.892 | 0.876 | +0.017 [+0.014, +0.020] |
| vlm4b+qwen_fb+dino_clip_fb vs qwen_fb+dino_clip_fb, all | 33268 | 0.784 | 0.776 | +0.008 [+0.006, +0.011] | 0.865 | 0.857 | +0.007 [+0.006, +0.009] |
| vlm4b+qwen_fb+dino_clip_fb vs qwen_fb+dino_clip_fb, neighbor | 24942 | 0.750 | 0.743 | +0.007 [+0.004, +0.010] | 0.829 | 0.822 | +0.007 [+0.005, +0.009] |
| vlm4b+qwen_fb+dino_clip_fb vs qwen_fb+dino_clip_fb, far | 24960 | 0.819 | 0.809 | +0.009 [+0.007, +0.012] | 0.901 | 0.892 | +0.008 [+0.007, +0.010] |
