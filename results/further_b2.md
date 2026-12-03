# B2: which movies are hard? (per-movie accuracy against movie properties)

Planned in advance (tasks.md 13 B2). One value per movie: balanced accuracy at the model's val cutoff, or AUC, on its main pairs. Spearman rho with a 95% CI from 1,000 movie resamples, on test (64 movies) and on val (64 other movies, a replication: nothing is chosen from it). Black and white = mean saturation below 0.05 (fixed beforehand); lowest movie mean saturation 0.257, so no val or test movie is black and white. Genre cells: pooled balanced accuracy of the pairs of movies with the genre minus those without, movie bootstrap. Per-movie values in `further_b2_movies.csv`. Small samples and about 100 cells read without correction: trust only a rho whose CI excludes 0 on both splits.

## Readings

- Mean scene length is the one movie property that replicates: movies with longer scenes are harder. Spearman rho of per-movie balanced accuracy with mean scene length is -0.474 [-0.644, -0.274] on test and -0.540 [-0.692, -0.338] on val for Qwen `_fb`, -0.480 and -0.553 for DINO+CLIP `_fb` (AUC the same, -0.470 to -0.542). Scene count is its mirror (+0.229 to +0.482). This is the pair-level finding (task 7: recall falls by 0.09 to 0.13 with scene length) seen per movie: long scenes hold more varied shots.
- The VLM follows on test (-0.493 [-0.657, -0.285]) but not on val (-0.078 [-0.344, +0.177]). On val it scored only the 4,443-pair subsample, about 70 pairs per movie against about 520 on test, so its per-movie values there are noisy; do not read the val VLM column as a contrast.
- People share is positive on test for all three models (+0.258 to +0.332) and on val for DINO+CLIP `_fb` (+0.324 [+0.075, +0.531]) and Qwen `_fb` AUC (+0.299), not for Qwen `_fb` balanced accuracy on val (+0.209 [-0.052, +0.438]): movies whose shots mostly show people tend to be easier, weaker evidence.
- No relation on either split for color diversity, saturation, dark-shot share, runtime or IMDb rating (every CI includes 0). Year is positive on test (+0.277, +0.293) but not on val (+0.077, +0.184): not replicated. No val or test movie is black and white (lowest mean saturation 0.257), so that question cannot be answered here.
- Genre: Action movies are harder and Drama movies easier for DINO+CLIP `_fb` on both splits (Action -0.033 [-0.053, -0.012] test, -0.020 [-0.039, -0.003] val; Drama +0.030 and +0.020); for Qwen `_fb` and the VLM the same signs with CIs that include 0 on at least one split. Genre is confounded with scene length: median mean scene length 15.1 shots in Action movies against 11.5 in the others, 11.7 in Drama against 16.0, so the genre cells are probably scene length again. Thriller shows nothing consistent.

## Spearman rho of per-movie balanced accuracy with movie properties

| property | qwen_fb, test | qwen_fb, val | dino_clip_fb, test | dino_clip_fb, val | vlm, test | vlm, val |
|---|---|---|---|---|---|---|
| color_diversity | -0.091 [-0.347, +0.163] | -0.023 [-0.248, +0.202] | -0.145 [-0.370, +0.104] | +0.043 [-0.192, +0.274] | -0.015 [-0.266, +0.238] | +0.013 [-0.250, +0.274] |
| saturation | -0.119 [-0.347, +0.132] | +0.035 [-0.208, +0.279] | -0.108 [-0.350, +0.133] | +0.156 [-0.092, +0.394] | -0.159 [-0.399, +0.079] | -0.021 [-0.288, +0.243] |
| scenes | +0.269 [+0.034, +0.494] | +0.446 [+0.228, +0.636] | +0.229 [+0.000, +0.450] | +0.482 [+0.256, +0.669] | +0.333 [+0.092, +0.561] | +0.046 [-0.216, +0.324] |
| scene_len | -0.474 [-0.644, -0.274] | -0.540 [-0.692, -0.338] | -0.480 [-0.654, -0.266] | -0.553 [-0.712, -0.352] | -0.493 [-0.657, -0.285] | -0.078 [-0.344, +0.177] |
| dark_share | -0.003 [-0.275, +0.245] | -0.076 [-0.340, +0.171] | +0.049 [-0.214, +0.306] | -0.042 [-0.329, +0.198] | -0.011 [-0.248, +0.225] | +0.028 [-0.232, +0.274] |
| people_share | +0.258 [+0.023, +0.489] | +0.209 [-0.052, +0.438] | +0.332 [+0.115, +0.512] | +0.324 [+0.075, +0.531] | +0.318 [+0.067, +0.547] | +0.113 [-0.162, +0.367] |
| year | +0.277 [+0.039, +0.504] | +0.077 [-0.210, +0.351] | +0.293 [+0.043, +0.534] | +0.184 [-0.104, +0.456] | +0.242 [-0.015, +0.485] | +0.084 [-0.181, +0.326] |
| runtime | +0.025 [-0.220, +0.279] | -0.027 [-0.272, +0.232] | +0.137 [-0.128, +0.382] | +0.003 [-0.251, +0.268] | +0.166 [-0.108, +0.422] | -0.138 [-0.392, +0.112] |
| rating | +0.030 [-0.241, +0.263] | -0.019 [-0.271, +0.242] | +0.050 [-0.201, +0.269] | -0.056 [-0.307, +0.221] | +0.038 [-0.223, +0.302] | +0.091 [-0.164, +0.331] |

## Spearman rho of per-movie AUC with movie properties

| property | qwen_fb, test | qwen_fb, val | dino_clip_fb, test | dino_clip_fb, val | vlm, test | vlm, val |
|---|---|---|---|---|---|---|
| color_diversity | -0.041 [-0.298, +0.211] | -0.112 [-0.331, +0.138] | -0.114 [-0.354, +0.136] | +0.070 [-0.161, +0.293] | -0.053 [-0.298, +0.211] | +0.008 [-0.263, +0.269] |
| saturation | -0.115 [-0.367, +0.147] | +0.035 [-0.222, +0.297] | -0.121 [-0.353, +0.121] | +0.129 [-0.130, +0.371] | -0.107 [-0.347, +0.136] | +0.081 [-0.184, +0.340] |
| scenes | +0.275 [+0.029, +0.492] | +0.371 [+0.142, +0.589] | +0.234 [-0.005, +0.464] | +0.390 [+0.153, +0.607] | +0.281 [+0.025, +0.512] | +0.044 [-0.204, +0.294] |
| scene_len | -0.470 [-0.640, -0.254] | -0.506 [-0.678, -0.299] | -0.474 [-0.648, -0.258] | -0.542 [-0.718, -0.324] | -0.465 [-0.632, -0.259] | -0.122 [-0.391, +0.133] |
| dark_share | -0.005 [-0.250, +0.231] | +0.032 [-0.211, +0.263] | +0.044 [-0.209, +0.291] | +0.088 [-0.174, +0.310] | +0.050 [-0.202, +0.279] | +0.032 [-0.233, +0.277] |
| people_share | +0.270 [+0.036, +0.494] | +0.299 [+0.059, +0.503] | +0.354 [+0.139, +0.535] | +0.317 [+0.068, +0.517] | +0.309 [+0.055, +0.535] | +0.196 [-0.051, +0.442] |
| year | +0.265 [+0.009, +0.503] | +0.125 [-0.147, +0.383] | +0.333 [+0.079, +0.564] | +0.206 [-0.062, +0.468] | +0.275 [+0.015, +0.507] | +0.115 [-0.149, +0.353] |
| runtime | +0.053 [-0.208, +0.305] | -0.112 [-0.363, +0.171] | +0.126 [-0.127, +0.357] | -0.066 [-0.314, +0.203] | +0.148 [-0.136, +0.398] | -0.200 [-0.452, +0.074] |
| rating | +0.030 [-0.214, +0.244] | -0.084 [-0.333, +0.194] | +0.027 [-0.230, +0.251] | -0.018 [-0.287, +0.270] | +0.039 [-0.208, +0.275] | -0.013 [-0.268, +0.229] |

## Genre and black-and-white cells (balanced accuracy)

| genre, model, split | movies with / without | bal with | bal without | with minus without |
|---|---|---|---|---|
| Action, dino_clip_fb, test | 20 / 44 | 0.724 | 0.757 | -0.033 [-0.053, -0.012] |
| Action, dino_clip_fb, val | 19 / 45 | 0.734 | 0.754 | -0.020 [-0.039, -0.003] |
| Action, qwen_fb, test | 20 / 44 | 0.739 | 0.757 | -0.018 [-0.039, +0.003] |
| Action, qwen_fb, val | 19 / 45 | 0.742 | 0.755 | -0.013 [-0.031, +0.006] |
| Action, vlm, test | 20 / 44 | 0.727 | 0.745 | -0.018 [-0.036, +0.002] |
| Action, vlm, val | 19 / 45 | 0.723 | 0.741 | -0.018 [-0.052, +0.011] |
| Drama, dino_clip_fb, test | 37 / 27 | 0.759 | 0.729 | +0.030 [+0.010, +0.048] |
| Drama, dino_clip_fb, val | 44 / 20 | 0.755 | 0.735 | +0.020 [+0.003, +0.035] |
| Drama, qwen_fb, test | 37 / 27 | 0.758 | 0.743 | +0.015 [-0.005, +0.033] |
| Drama, qwen_fb, val | 44 / 20 | 0.754 | 0.744 | +0.010 [-0.010, +0.029] |
| Drama, vlm, test | 37 / 27 | 0.748 | 0.726 | +0.021 [+0.003, +0.038] |
| Drama, vlm, val | 44 / 20 | 0.736 | 0.734 | +0.002 [-0.027, +0.033] |
| Thriller, dino_clip_fb, test | 26 / 38 | 0.729 | 0.758 | -0.029 [-0.050, -0.006] |
| Thriller, dino_clip_fb, val | 22 / 42 | 0.748 | 0.748 | -0.000 [-0.019, +0.017] |
| Thriller, qwen_fb, test | 26 / 38 | 0.748 | 0.754 | -0.005 [-0.025, +0.016] |
| Thriller, qwen_fb, val | 22 / 42 | 0.749 | 0.751 | -0.002 [-0.020, +0.016] |
| Thriller, vlm, test | 26 / 38 | 0.736 | 0.741 | -0.005 [-0.023, +0.013] |
| Thriller, vlm, val | 22 / 42 | 0.744 | 0.731 | +0.014 [-0.016, +0.045] |
