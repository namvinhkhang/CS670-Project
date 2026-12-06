# B2: which movies are hard? (per-movie accuracy against movie properties)

Planned in advance (tasks.md 13 B2). One value per movie: balanced accuracy at the model's val cutoff, or AUC, on its main pairs. Spearman rho with a 95% CI from 1,000 movie resamples, on test (64 movies) and on val (64 other movies, a replication: nothing is chosen from it). Black and white = mean saturation below 0.05 (fixed beforehand); lowest movie mean saturation 0.257, so no val or test movie is black and white. Genre cells: pooled balanced accuracy of the pairs of movies with the genre minus those without, movie bootstrap. Per-movie values in `further_b2_movies.csv`. Small samples and about 100 cells read without correction: trust only a rho whose CI excludes 0 on both splits.

## Readings

- Here `qwen_fb` is the 8B `_fb` (5-seed ensemble, val cutoff) and `dino_clip_fb` is DINOv3+CLIP `_fb`; `vlm` is the zero-shot 2B VLM, as in the DINOv3 run. Under the rule in the intro (a rho counts only if its CI excludes 0 on test and on val), two properties hold for the 8B: scene length and the share of frames with people.
- Scene length: per-movie balanced accuracy falls with the mean scene length, rho -0.454 [-0.626, -0.235] on test and -0.522 [-0.699, -0.315] on val (AUC -0.406 and -0.483), the same as DINOv3+CLIP (-0.434 and -0.475) and, on test only, the zero-shot VLM (-0.493; val -0.078, inside the noise). The 2B had -0.474 and -0.540 (`results/task14/v3/task13/further_b2.md`), so a larger model does not remove the scene-length effect.
- People share: rho +0.288 [+0.056, +0.500] on test and +0.281 [+0.015, +0.503] on val (AUC +0.297 and +0.345): movies with more people on screen are easier. Both CIs just clear zero; for the 2B the val CI included zero (balanced accuracy +0.209 [-0.052, +0.438]), so this is a weak result, to be read as a tendency.
- Not replicated for the 8B: the number of scenes (balanced accuracy test +0.217 [-0.026, +0.456], val +0.420 [+0.200, +0.623]) and the release year (test +0.234 [-0.023, +0.463], val +0.154 [-0.123, +0.425]); color diversity, saturation, dark share, runtime and rating are all near zero with CIs around zero. No movie is black and white.
- Genre: no cell of the 8B clears zero on both splits. Drama with minus without +0.024 [+0.004, +0.042] on test but +0.015 [-0.006, +0.035] on val; Action -0.026 [-0.045, -0.006] on test and -0.016 [-0.037, +0.003] on val; Thriller -0.014 [-0.034, +0.008] and -0.003 [-0.023, +0.017]. About 100 cells are read without correction, so one-split effects are not claimed.

## Spearman rho of per-movie balanced accuracy with movie properties

| property | qwen_fb, test | qwen_fb, val | dino_clip_fb, test | dino_clip_fb, val | vlm, test | vlm, val |
|---|---|---|---|---|---|---|
| color_diversity | -0.157 [-0.389, +0.085] | +0.027 [-0.192, +0.246] | -0.065 [-0.319, +0.193] | -0.071 [-0.310, +0.185] | -0.015 [-0.266, +0.238] | +0.013 [-0.250, +0.274] |
| saturation | -0.108 [-0.344, +0.129] | +0.084 [-0.169, +0.332] | -0.115 [-0.365, +0.136] | +0.162 [-0.094, +0.398] | -0.159 [-0.399, +0.079] | -0.021 [-0.288, +0.243] |
| scenes | +0.217 [-0.026, +0.456] | +0.420 [+0.200, +0.623] | +0.233 [-0.015, +0.471] | +0.299 [+0.078, +0.519] | +0.333 [+0.092, +0.561] | +0.046 [-0.216, +0.324] |
| scene_len | -0.454 [-0.626, -0.235] | -0.522 [-0.699, -0.315] | -0.434 [-0.624, -0.202] | -0.475 [-0.663, -0.260] | -0.493 [-0.657, -0.285] | -0.078 [-0.344, +0.177] |
| dark_share | -0.048 [-0.316, +0.198] | -0.023 [-0.303, +0.234] | -0.048 [-0.298, +0.192] | +0.085 [-0.164, +0.304] | -0.011 [-0.248, +0.225] | +0.028 [-0.232, +0.274] |
| people_share | +0.288 [+0.056, +0.500] | +0.281 [+0.015, +0.503] | +0.326 [+0.091, +0.532] | +0.351 [+0.092, +0.551] | +0.318 [+0.067, +0.547] | +0.113 [-0.162, +0.367] |
| year | +0.234 [-0.023, +0.463] | +0.154 [-0.123, +0.425] | +0.333 [+0.086, +0.559] | +0.256 [-0.031, +0.503] | +0.242 [-0.015, +0.485] | +0.084 [-0.181, +0.326] |
| runtime | +0.085 [-0.178, +0.326] | -0.098 [-0.340, +0.166] | +0.159 [-0.105, +0.404] | -0.112 [-0.366, +0.178] | +0.166 [-0.108, +0.422] | -0.138 [-0.392, +0.112] |
| rating | +0.020 [-0.208, +0.234] | -0.048 [-0.323, +0.233] | +0.093 [-0.159, +0.309] | -0.069 [-0.319, +0.215] | +0.038 [-0.223, +0.302] | +0.091 [-0.164, +0.331] |

## Spearman rho of per-movie AUC with movie properties

| property | qwen_fb, test | qwen_fb, val | dino_clip_fb, test | dino_clip_fb, val | vlm, test | vlm, val |
|---|---|---|---|---|---|---|
| color_diversity | -0.115 [-0.349, +0.146] | -0.057 [-0.279, +0.181] | -0.087 [-0.333, +0.159] | -0.084 [-0.321, +0.157] | -0.053 [-0.298, +0.211] | +0.008 [-0.263, +0.269] |
| saturation | -0.120 [-0.365, +0.142] | +0.135 [-0.112, +0.371] | -0.103 [-0.364, +0.158] | +0.113 [-0.147, +0.365] | -0.107 [-0.347, +0.136] | +0.081 [-0.184, +0.340] |
| scenes | +0.210 [-0.027, +0.449] | +0.358 [+0.141, +0.575] | +0.264 [+0.020, +0.487] | +0.320 [+0.097, +0.552] | +0.281 [+0.025, +0.512] | +0.044 [-0.204, +0.294] |
| scene_len | -0.406 [-0.608, -0.168] | -0.483 [-0.658, -0.277] | -0.429 [-0.617, -0.185] | -0.506 [-0.698, -0.296] | -0.465 [-0.632, -0.259] | -0.122 [-0.391, +0.133] |
| dark_share | -0.020 [-0.275, +0.226] | +0.017 [-0.226, +0.246] | -0.007 [-0.255, +0.234] | +0.084 [-0.155, +0.299] | +0.050 [-0.202, +0.279] | +0.032 [-0.233, +0.277] |
| people_share | +0.297 [+0.076, +0.499] | +0.345 [+0.107, +0.555] | +0.365 [+0.162, +0.547] | +0.381 [+0.146, +0.575] | +0.309 [+0.055, +0.535] | +0.196 [-0.051, +0.442] |
| year | +0.308 [+0.049, +0.546] | +0.228 [-0.052, +0.492] | +0.356 [+0.095, +0.578] | +0.288 [-0.001, +0.542] | +0.275 [+0.015, +0.507] | +0.115 [-0.149, +0.353] |
| runtime | +0.076 [-0.181, +0.312] | -0.120 [-0.375, +0.169] | +0.162 [-0.118, +0.404] | -0.172 [-0.438, +0.130] | +0.148 [-0.136, +0.398] | -0.200 [-0.452, +0.074] |
| rating | +0.040 [-0.195, +0.256] | -0.059 [-0.336, +0.241] | +0.052 [-0.200, +0.267] | -0.094 [-0.351, +0.193] | +0.039 [-0.208, +0.275] | -0.013 [-0.268, +0.229] |

## Genre and black-and-white cells (balanced accuracy)

| genre, model, split | movies with / without | bal with | bal without | with minus without |
|---|---|---|---|---|
| Action, dino_clip_fb, test | 20 / 44 | 0.751 | 0.774 | -0.023 [-0.044, -0.003] |
| Action, dino_clip_fb, val | 19 / 45 | 0.750 | 0.775 | -0.026 [-0.044, -0.007] |
| Action, qwen_fb, test | 20 / 44 | 0.744 | 0.771 | -0.026 [-0.045, -0.006] |
| Action, qwen_fb, val | 19 / 45 | 0.752 | 0.768 | -0.016 [-0.037, +0.003] |
| Action, vlm, test | 20 / 44 | 0.727 | 0.745 | -0.018 [-0.036, +0.002] |
| Action, vlm, val | 19 / 45 | 0.723 | 0.741 | -0.018 [-0.052, +0.011] |
| Drama, dino_clip_fb, test | 37 / 27 | 0.776 | 0.754 | +0.022 [+0.003, +0.040] |
| Drama, dino_clip_fb, val | 44 / 20 | 0.772 | 0.757 | +0.015 [-0.005, +0.034] |
| Drama, qwen_fb, test | 37 / 27 | 0.772 | 0.748 | +0.024 [+0.004, +0.042] |
| Drama, qwen_fb, val | 44 / 20 | 0.768 | 0.753 | +0.015 [-0.006, +0.035] |
| Drama, vlm, test | 37 / 27 | 0.748 | 0.726 | +0.021 [+0.003, +0.038] |
| Drama, vlm, val | 44 / 20 | 0.736 | 0.734 | +0.002 [-0.027, +0.033] |
| Thriller, dino_clip_fb, test | 26 / 38 | 0.754 | 0.775 | -0.021 [-0.041, -0.000] |
| Thriller, dino_clip_fb, val | 22 / 42 | 0.761 | 0.771 | -0.010 [-0.028, +0.010] |
| Thriller, qwen_fb, test | 26 / 38 | 0.754 | 0.768 | -0.014 [-0.034, +0.008] |
| Thriller, qwen_fb, val | 22 / 42 | 0.761 | 0.764 | -0.003 [-0.023, +0.017] |
| Thriller, vlm, test | 26 / 38 | 0.736 | 0.741 | -0.005 [-0.023, +0.013] |
| Thriller, vlm, val | 22 / 42 | 0.744 | 0.731 | +0.014 [-0.016, +0.045] |
