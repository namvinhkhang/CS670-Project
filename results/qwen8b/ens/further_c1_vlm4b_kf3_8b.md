# C1: do the VLM and the MLPs fail on the same pairs? (test, main pairs, 64 movies)

**Task 15 note:** run on `results/qwen8b/root`, where `qwen_fb` is MLP Qwen3-VL-Embedding-8B `_fb` and `dino_clip_fb` / `dino_fb` are DINOv3+CLIP / DINOv3 `_fb` (`scripts/pipelines/run_qwen8b_keyframes.sh ens`).

Planned in advance (tasks.md 13 C1). Right or wrong at each model's val cutoff. McNemar = exact binomial test on the discordant pairs (pairs are not independent inside a movie, so read p only as a rough guide; the movie-bootstrap CIs are the reliable part). Overlap = both wrong / at least one wrong. Combiners: logistic regression on standardized scores, fitted and cut on the 4,443 val pairs the VLM scored, applied to test; `diff` = combiner minus single model on identical pairs, 95% CI from 1,000 movie resamples.

VLM here = `vlm4b` (Qwen3-VL-4B-Instruct, same prompt and pairs, val = its 4,000 val pairs).

Every model uses its `_kf3` scores: three keyframes per shot. MLP and cosine features are the mean of the three keyframe features (task 11); the VLM score is the mean of its scores on the three same-index keyframe pairs (task 14).

## Error agreement

| MLP, tier | pairs | both right | VLM only right | MLP only right | both wrong | McNemar p | overlap (both / either wrong) | P(VLM wrong given MLP wrong) | P(VLM wrong) | phi of errors |
|---|---|---|---|---|---|---|---|---|---|---|
| qwen_fb, all | 33268 | 22561 | 2599 | 3217 | 4891 | 5.6e-16 | 0.457 [0.440, 0.473] | 0.653 | 0.244 | 0.514 [0.495, 0.531] |
| qwen_fb, same_scene | 16634 | 10460 | 899 | 2390 | 2885 | 2.7e-154 | 0.467 [0.445, 0.489] | 0.762 | 0.317 | 0.519 [0.499, 0.540] |
| qwen_fb, neighbor | 8308 | 5434 | 983 | 469 | 1422 | 3.6e-42 | 0.495 [0.469, 0.517] | 0.591 | 0.228 | 0.554 [0.530, 0.578] |
| qwen_fb, far | 8326 | 6667 | 717 | 358 | 584 | 3e-28 | 0.352 [0.322, 0.379] | 0.449 | 0.113 | 0.456 [0.424, 0.487] |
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
| vlm4b+qwen_fb | 4000 | 0.8559 | vlm4b 0.8350, qwen_fb 0.8458 | qwen_fb | vlm4b +0.72, qwen_fb +1.23 |
| vlm4b+dino_clip_fb | 4000 | 0.8592 | vlm4b 0.8350, dino_clip_fb 0.8482 | dino_clip_fb | vlm4b +0.74, dino_clip_fb +1.26 |
| vlm4b+qwen_fb+dino_clip_fb | 4000 | 0.8637 | vlm4b 0.8350, qwen_fb 0.8458, dino_clip_fb 0.8482 | dino_clip_fb | vlm4b +0.51, qwen_fb +0.70, dino_clip_fb +0.88 |
| qwen_fb+dino_clip_fb | 4000 | 0.8593 | qwen_fb 0.8458, dino_clip_fb 0.8482 | dino_clip_fb | qwen_fb +0.98, dino_clip_fb +1.06 |

## Combiner against single models

| combiner vs single, slice | pairs | combiner bal | single bal | diff bal | combiner AUC | single AUC | diff AUC |
|---|---|---|---|---|---|---|---|
| vlm4b+qwen_fb vs vlm4b, all | 33268 | 0.782 | 0.756 | +0.025 [+0.020, +0.032] | 0.864 | 0.840 | +0.023 [+0.020, +0.026] |
| vlm4b+qwen_fb vs vlm4b, neighbor | 24942 | 0.744 | 0.728 | +0.016 [+0.009, +0.023] | 0.827 | 0.804 | +0.022 [+0.019, +0.026] |
| vlm4b+qwen_fb vs vlm4b, far | 24960 | 0.820 | 0.785 | +0.035 [+0.028, +0.041] | 0.901 | 0.876 | +0.024 [+0.021, +0.028] |
| vlm4b+qwen_fb vs qwen_fb (val best), all | 33268 | 0.782 | 0.775 | +0.007 [+0.004, +0.010] | 0.864 | 0.854 | +0.009 [+0.008, +0.011] |
| vlm4b+qwen_fb vs qwen_fb (val best), neighbor | 24942 | 0.744 | 0.742 | +0.002 [-0.001, +0.006] | 0.827 | 0.818 | +0.009 [+0.006, +0.011] |
| vlm4b+qwen_fb vs qwen_fb (val best), far | 24960 | 0.820 | 0.808 | +0.011 [+0.007, +0.015] | 0.901 | 0.891 | +0.010 [+0.008, +0.011] |
| vlm4b+dino_clip_fb vs vlm4b, all | 33268 | 0.785 | 0.756 | +0.029 [+0.022, +0.036] | 0.867 | 0.840 | +0.027 [+0.023, +0.030] |
| vlm4b+dino_clip_fb vs vlm4b, neighbor | 24942 | 0.747 | 0.728 | +0.019 [+0.013, +0.026] | 0.831 | 0.804 | +0.026 [+0.023, +0.030] |
| vlm4b+dino_clip_fb vs vlm4b, far | 24960 | 0.823 | 0.785 | +0.038 [+0.030, +0.046] | 0.903 | 0.876 | +0.027 [+0.023, +0.031] |
| vlm4b+dino_clip_fb vs dino_clip_fb (val best), all | 33268 | 0.785 | 0.779 | +0.006 [+0.003, +0.009] | 0.867 | 0.856 | +0.011 [+0.009, +0.013] |
| vlm4b+dino_clip_fb vs dino_clip_fb (val best), neighbor | 24942 | 0.747 | 0.746 | +0.001 [-0.004, +0.004] | 0.831 | 0.821 | +0.010 [+0.008, +0.012] |
| vlm4b+dino_clip_fb vs dino_clip_fb (val best), far | 24960 | 0.823 | 0.811 | +0.012 [+0.008, +0.015] | 0.903 | 0.892 | +0.012 [+0.010, +0.013] |
| vlm4b+qwen_fb+dino_clip_fb vs vlm4b, all | 33268 | 0.793 | 0.756 | +0.036 [+0.031, +0.042] | 0.872 | 0.840 | +0.031 [+0.028, +0.035] |
| vlm4b+qwen_fb+dino_clip_fb vs vlm4b, neighbor | 24942 | 0.757 | 0.728 | +0.029 [+0.024, +0.036] | 0.835 | 0.804 | +0.031 [+0.026, +0.035] |
| vlm4b+qwen_fb+dino_clip_fb vs vlm4b, far | 24960 | 0.828 | 0.785 | +0.043 [+0.037, +0.050] | 0.908 | 0.876 | +0.032 [+0.028, +0.036] |
| vlm4b+qwen_fb+dino_clip_fb vs qwen_fb, all | 33268 | 0.793 | 0.775 | +0.018 [+0.015, +0.021] | 0.872 | 0.854 | +0.017 [+0.015, +0.019] |
| vlm4b+qwen_fb+dino_clip_fb vs qwen_fb, neighbor | 24942 | 0.757 | 0.742 | +0.015 [+0.011, +0.020] | 0.835 | 0.818 | +0.017 [+0.014, +0.020] |
| vlm4b+qwen_fb+dino_clip_fb vs qwen_fb, far | 24960 | 0.828 | 0.808 | +0.020 [+0.016, +0.025] | 0.908 | 0.891 | +0.017 [+0.015, +0.020] |
| vlm4b+qwen_fb+dino_clip_fb vs dino_clip_fb (val best), all | 33268 | 0.793 | 0.779 | +0.014 [+0.010, +0.017] | 0.872 | 0.856 | +0.015 [+0.014, +0.017] |
| vlm4b+qwen_fb+dino_clip_fb vs dino_clip_fb (val best), neighbor | 24942 | 0.757 | 0.746 | +0.010 [+0.007, +0.014] | 0.835 | 0.821 | +0.014 [+0.012, +0.016] |
| vlm4b+qwen_fb+dino_clip_fb vs dino_clip_fb (val best), far | 24960 | 0.828 | 0.811 | +0.017 [+0.013, +0.021] | 0.908 | 0.892 | +0.017 [+0.015, +0.019] |
| qwen_fb+dino_clip_fb vs qwen_fb, all | 33268 | 0.790 | 0.775 | +0.015 [+0.012, +0.018] | 0.868 | 0.854 | +0.013 [+0.012, +0.015] |
| qwen_fb+dino_clip_fb vs qwen_fb, neighbor | 24942 | 0.756 | 0.742 | +0.015 [+0.011, +0.018] | 0.831 | 0.818 | +0.013 [+0.012, +0.015] |
| qwen_fb+dino_clip_fb vs qwen_fb, far | 24960 | 0.823 | 0.808 | +0.015 [+0.011, +0.018] | 0.904 | 0.891 | +0.013 [+0.011, +0.015] |
| qwen_fb+dino_clip_fb vs dino_clip_fb (val best), all | 33268 | 0.790 | 0.779 | +0.011 [+0.008, +0.014] | 0.868 | 0.856 | +0.012 [+0.010, +0.013] |
| qwen_fb+dino_clip_fb vs dino_clip_fb (val best), neighbor | 24942 | 0.756 | 0.746 | +0.010 [+0.006, +0.014] | 0.831 | 0.821 | +0.011 [+0.009, +0.012] |
| qwen_fb+dino_clip_fb vs dino_clip_fb (val best), far | 24960 | 0.823 | 0.811 | +0.012 [+0.008, +0.015] | 0.904 | 0.892 | +0.012 [+0.010, +0.014] |
| vlm4b+qwen_fb+dino_clip_fb vs qwen_fb+dino_clip_fb, all | 33268 | 0.793 | 0.790 | +0.003 [+0.000, +0.006] | 0.872 | 0.868 | +0.004 [+0.003, +0.005] |
| vlm4b+qwen_fb+dino_clip_fb vs qwen_fb+dino_clip_fb, neighbor | 24942 | 0.757 | 0.756 | +0.001 [-0.002, +0.004] | 0.835 | 0.831 | +0.003 [+0.002, +0.005] |
| vlm4b+qwen_fb+dino_clip_fb vs qwen_fb+dino_clip_fb, far | 24960 | 0.828 | 0.823 | +0.005 [+0.002, +0.008] | 0.908 | 0.904 | +0.004 [+0.003, +0.005] |
