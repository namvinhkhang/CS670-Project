# C1: do the VLM and the MLPs fail on the same pairs? (test, main pairs, 64 movies)

Planned in advance (tasks.md 13 C1). Right or wrong at each model's val cutoff. McNemar = exact binomial test on the discordant pairs (pairs are not independent inside a movie, so read p only as a rough guide; the movie-bootstrap CIs are the reliable part). Overlap = both wrong / at least one wrong. Combiners: logistic regression on standardized scores, fitted and cut on the 4,443 val pairs the VLM scored, applied to test; `diff` = combiner minus single model on identical pairs, 95% CI from 1,000 movie resamples.

## Readings

- The VLM and the MLPs fail partly on the same pairs. Qwen `_fb` and the VLM are both wrong on 5,406 of 33,268 test pairs, an overlap of 0.468 [0.453, 0.482] of the pairs where at least one is wrong; when Qwen `_fb` is wrong the VLM is wrong on 0.654 of them against 0.261 overall (phi 0.514 [0.498, 0.530]). DINO+CLIP `_fb` overlaps less (0.428 [0.413, 0.442], phi 0.460) and DINO `_fb` least (0.410, phi 0.432): the Qwen embedding, from the same model family as the VLM, shares the most errors with it.
- Shared errors sit mostly on same-scene pairs: on positives both are wrong on 3,200 of 16,634 for Qwen `_fb` (overlap 0.494), on far negatives on 720 of 8,326 (overlap 0.363). Missed-same pairs that every scorer misses are the candidates for label doubt or hard cases (the blind recheck found the rater opposite to the label on 12 of 18 missed-same errors).
- The two kinds of model err on different sides: on positives the MLPs are right more often where they disagree (Qwen `_fb` only right 2,246 against VLM only right 1,026), on negatives the VLM is (neighbor 995 against 615, far 841 against 421). At the val cutoffs the VLM says "different" more often.
- About half of each model's errors are not the other's, so combining helps. A logistic regression on the three scores, fitted and cut on the 4,443 val pairs the VLM scored, reaches 0.767 balanced accuracy and 0.849 AUC on test, +0.020 [+0.016, +0.025] over the val-best single model (DINO+CLIP `_fb`), on neighbor (+0.021) and far (+0.020) negatives alike. Most of that comes from combining the two MLPs (Qwen `_fb` + DINO+CLIP `_fb` 0.763, +0.017 [+0.013, +0.021] over DINO+CLIP `_fb`); the VLM adds +0.003 [+0.001, +0.005] on top. With one MLP, adding the VLM gives +0.010 [+0.006, +0.015] (DINO+CLIP `_fb`) and +0.008 [+0.005, +0.011] (Qwen `_fb`).
- Caveat: the MLPs' epochs were chosen by val AUC, so their val scores are slightly optimistic and the combiner may overweight them; this can only lower the combiner's test result, and the test numbers above are fitted on val only.

## Error agreement

| MLP, tier | pairs | both right | VLM only right | MLP only right | both wrong | McNemar p | overlap (both / either wrong) | P(VLM wrong given MLP wrong) | P(VLM wrong) | phi of errors |
|---|---|---|---|---|---|---|---|---|---|---|
| qwen_fb, all | 33268 | 21718 | 2862 | 3282 | 5406 | 8.9e-08 | 0.468 [0.453, 0.482] | 0.654 | 0.261 | 0.514 [0.498, 0.530] |
| qwen_fb, same_scene | 16634 | 10162 | 1026 | 2246 | 3200 | 3.5e-103 | 0.494 [0.473, 0.514] | 0.757 | 0.327 | 0.535 [0.514, 0.554] |
| qwen_fb, neighbor | 8308 | 5212 | 995 | 615 | 1486 | 2.3e-21 | 0.480 [0.458, 0.501] | 0.599 | 0.253 | 0.520 [0.496, 0.540] |
| qwen_fb, far | 8326 | 6344 | 841 | 421 | 720 | 1.1e-32 | 0.363 [0.336, 0.389] | 0.461 | 0.137 | 0.453 [0.424, 0.478] |
| dino_clip_fb, all | 33268 | 21268 | 3312 | 3557 | 5131 | 0.0032 | 0.428 [0.413, 0.442] | 0.608 | 0.261 | 0.460 [0.442, 0.477] |
| dino_clip_fb, same_scene | 16634 | 9805 | 1383 | 2310 | 3136 | 5.7e-53 | 0.459 [0.440, 0.477] | 0.694 | 0.327 | 0.477 [0.457, 0.496] |
| dino_clip_fb, neighbor | 8308 | 5157 | 1050 | 703 | 1398 | 1.1e-16 | 0.444 [0.416, 0.469] | 0.571 | 0.253 | 0.473 [0.445, 0.501] |
| dino_clip_fb, far | 8326 | 6306 | 879 | 544 | 597 | 5.8e-19 | 0.296 [0.268, 0.323] | 0.404 | 0.137 | 0.361 [0.327, 0.394] |
| dino_fb, all | 33268 | 20887 | 3693 | 3616 | 5072 | 0.37 | 0.410 [0.396, 0.423] | 0.579 | 0.261 | 0.432 [0.417, 0.448] |
| dino_fb, same_scene | 16634 | 9378 | 1810 | 2150 | 3296 | 7e-08 | 0.454 [0.435, 0.472] | 0.646 | 0.327 | 0.451 [0.432, 0.470] |
| dino_fb, neighbor | 8308 | 5208 | 999 | 835 | 1266 | 0.00014 | 0.408 [0.382, 0.432] | 0.559 | 0.253 | 0.431 [0.404, 0.457] |
| dino_fb, far | 8326 | 6301 | 884 | 631 | 510 | 8.6e-11 | 0.252 [0.228, 0.277] | 0.366 | 0.137 | 0.298 [0.268, 0.328] |

## Combiner fits

| combiner | val pairs | val AUC | val AUC of inputs | val-best input | standardized coef |
|---|---|---|---|---|---|
| vlm+qwen_fb | 4443 | 0.8321 | vlm 0.8087, qwen_fb 0.8214 | qwen_fb | vlm +0.70, qwen_fb +1.07 |
| vlm+dino_clip_fb | 4443 | 0.8392 | vlm 0.8087, dino_clip_fb 0.8286 | dino_clip_fb | vlm +0.70, dino_clip_fb +1.21 |
| vlm+qwen_fb+dino_clip_fb | 4443 | 0.8460 | vlm 0.8087, qwen_fb 0.8214, dino_clip_fb 0.8286 | dino_clip_fb | vlm +0.38, qwen_fb +0.68, dino_clip_fb +0.94 |
| qwen_fb+dino_clip_fb | 4443 | 0.8441 | qwen_fb 0.8214, dino_clip_fb 0.8286 | dino_clip_fb | qwen_fb +0.88, dino_clip_fb +1.08 |

## Combiner against single models

| combiner vs single, slice | pairs | combiner bal | single bal | diff bal | combiner AUC | single AUC | diff AUC |
|---|---|---|---|---|---|---|---|
| vlm+qwen_fb vs vlm, all | 33268 | 0.760 | 0.739 | +0.021 [+0.015, +0.027] | 0.839 | 0.816 | +0.023 [+0.020, +0.026] |
| vlm+qwen_fb vs vlm, neighbor | 24942 | 0.727 | 0.710 | +0.017 [+0.010, +0.024] | 0.804 | 0.780 | +0.024 [+0.021, +0.027] |
| vlm+qwen_fb vs vlm, far | 24960 | 0.792 | 0.768 | +0.024 [+0.018, +0.030] | 0.873 | 0.851 | +0.022 [+0.019, +0.025] |
| vlm+qwen_fb vs qwen_fb (val best), all | 33268 | 0.760 | 0.751 | +0.008 [+0.005, +0.011] | 0.839 | 0.828 | +0.011 [+0.009, +0.013] |
| vlm+qwen_fb vs qwen_fb (val best), neighbor | 24942 | 0.727 | 0.724 | +0.004 [-0.001, +0.008] | 0.804 | 0.796 | +0.009 [+0.006, +0.011] |
| vlm+qwen_fb vs qwen_fb (val best), far | 24960 | 0.792 | 0.779 | +0.013 [+0.009, +0.016] | 0.873 | 0.860 | +0.013 [+0.012, +0.015] |
| vlm+dino_clip_fb vs vlm, all | 33268 | 0.757 | 0.739 | +0.018 [+0.013, +0.022] | 0.842 | 0.816 | +0.026 [+0.022, +0.030] |
| vlm+dino_clip_fb vs vlm, neighbor | 24942 | 0.727 | 0.710 | +0.017 [+0.011, +0.023] | 0.806 | 0.780 | +0.026 [+0.021, +0.031] |
| vlm+dino_clip_fb vs vlm, far | 24960 | 0.786 | 0.768 | +0.019 [+0.014, +0.023] | 0.877 | 0.851 | +0.026 [+0.023, +0.030] |
| vlm+dino_clip_fb vs dino_clip_fb (val best), all | 33268 | 0.757 | 0.746 | +0.010 [+0.006, +0.015] | 0.842 | 0.826 | +0.016 [+0.014, +0.018] |
| vlm+dino_clip_fb vs dino_clip_fb (val best), neighbor | 24942 | 0.727 | 0.717 | +0.010 [+0.005, +0.016] | 0.806 | 0.792 | +0.014 [+0.011, +0.017] |
| vlm+dino_clip_fb vs dino_clip_fb (val best), far | 24960 | 0.786 | 0.776 | +0.011 [+0.006, +0.016] | 0.877 | 0.859 | +0.018 [+0.016, +0.020] |
| vlm+qwen_fb+dino_clip_fb vs vlm, all | 33268 | 0.767 | 0.739 | +0.028 [+0.023, +0.033] | 0.849 | 0.816 | +0.034 [+0.030, +0.037] |
| vlm+qwen_fb+dino_clip_fb vs vlm, neighbor | 24942 | 0.737 | 0.710 | +0.028 [+0.021, +0.034] | 0.814 | 0.780 | +0.034 [+0.029, +0.038] |
| vlm+qwen_fb+dino_clip_fb vs vlm, far | 24960 | 0.796 | 0.768 | +0.028 [+0.023, +0.033] | 0.884 | 0.851 | +0.033 [+0.030, +0.037] |
| vlm+qwen_fb+dino_clip_fb vs qwen_fb, all | 33268 | 0.767 | 0.751 | +0.015 [+0.010, +0.020] | 0.849 | 0.828 | +0.021 [+0.018, +0.025] |
| vlm+qwen_fb+dino_clip_fb vs qwen_fb, neighbor | 24942 | 0.737 | 0.724 | +0.014 [+0.008, +0.019] | 0.814 | 0.796 | +0.018 [+0.015, +0.022] |
| vlm+qwen_fb+dino_clip_fb vs qwen_fb, far | 24960 | 0.796 | 0.779 | +0.017 [+0.012, +0.022] | 0.884 | 0.860 | +0.024 [+0.021, +0.028] |
| vlm+qwen_fb+dino_clip_fb vs dino_clip_fb (val best), all | 33268 | 0.767 | 0.746 | +0.020 [+0.016, +0.025] | 0.849 | 0.826 | +0.023 [+0.020, +0.027] |
| vlm+qwen_fb+dino_clip_fb vs dino_clip_fb (val best), neighbor | 24942 | 0.737 | 0.717 | +0.021 [+0.015, +0.026] | 0.814 | 0.792 | +0.022 [+0.018, +0.026] |
| vlm+qwen_fb+dino_clip_fb vs dino_clip_fb (val best), far | 24960 | 0.796 | 0.776 | +0.020 [+0.015, +0.025] | 0.884 | 0.859 | +0.025 [+0.021, +0.028] |
| qwen_fb+dino_clip_fb vs qwen_fb, all | 33268 | 0.763 | 0.751 | +0.012 [+0.007, +0.017] | 0.845 | 0.828 | +0.018 [+0.014, +0.021] |
| qwen_fb+dino_clip_fb vs qwen_fb, neighbor | 24942 | 0.734 | 0.724 | +0.010 [+0.005, +0.015] | 0.811 | 0.796 | +0.016 [+0.011, +0.020] |
| qwen_fb+dino_clip_fb vs qwen_fb, far | 24960 | 0.793 | 0.779 | +0.014 [+0.009, +0.019] | 0.880 | 0.860 | +0.020 [+0.016, +0.023] |
| qwen_fb+dino_clip_fb vs dino_clip_fb (val best), all | 33268 | 0.763 | 0.746 | +0.017 [+0.013, +0.021] | 0.845 | 0.826 | +0.019 [+0.017, +0.023] |
| qwen_fb+dino_clip_fb vs dino_clip_fb (val best), neighbor | 24942 | 0.734 | 0.717 | +0.017 [+0.012, +0.022] | 0.811 | 0.792 | +0.019 [+0.016, +0.022] |
| qwen_fb+dino_clip_fb vs dino_clip_fb (val best), far | 24960 | 0.793 | 0.776 | +0.017 [+0.013, +0.022] | 0.880 | 0.859 | +0.020 [+0.017, +0.023] |
| vlm+qwen_fb+dino_clip_fb vs qwen_fb+dino_clip_fb, all | 33268 | 0.767 | 0.763 | +0.003 [+0.001, +0.005] | 0.849 | 0.845 | +0.004 [+0.003, +0.004] |
| vlm+qwen_fb+dino_clip_fb vs qwen_fb+dino_clip_fb, neighbor | 24942 | 0.737 | 0.734 | +0.004 [+0.001, +0.007] | 0.814 | 0.811 | +0.003 [+0.002, +0.004] |
| vlm+qwen_fb+dino_clip_fb vs qwen_fb+dino_clip_fb, far | 24960 | 0.796 | 0.793 | +0.003 [+0.000, +0.005] | 0.884 | 0.880 | +0.005 [+0.004, +0.005] |
