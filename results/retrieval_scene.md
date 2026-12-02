# Retrieval (task 9)

64 test movies, 5201 anchors (at most 100 per movie, anchor sampling: scene, scenes with 2 or more shots), pool = all other labeled shots of the movie (median 1777, range 605 to 3040), relevant = other shots of the anchor's scene (median 8, mean 16.6). Mean over anchors, 95% CI by resampling movies (1000x). `random` and `temporal` are references, not models: `temporal` ranks by distance in shot index.

## Overall

| method | mAP | hit@1 | hit@5 | hit@10 |
|---|---|---|---|---|
| random | 0.015 [0.013, 0.016] | 0.010 [0.007, 0.012] | 0.044 [0.038, 0.051] | 0.089 [0.079, 0.099] |
| temporal | 0.810 [0.805, 0.815] | 0.821 [0.809, 0.833] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] |
| cos_dino | 0.229 [0.216, 0.242] | 0.516 [0.493, 0.539] | 0.644 [0.623, 0.665] | 0.699 [0.679, 0.718] |
| cos_clip | 0.170 [0.160, 0.181] | 0.438 [0.415, 0.464] | 0.585 [0.562, 0.610] | 0.644 [0.621, 0.668] |
| cos_qwen | 0.222 [0.209, 0.235] | 0.494 [0.469, 0.519] | 0.655 [0.632, 0.678] | 0.714 [0.693, 0.735] |
| mlp_dino_fb | 0.263 [0.247, 0.278] | 0.521 [0.498, 0.546] | 0.667 [0.644, 0.690] | 0.727 [0.705, 0.749] |
| mlp_clip_fb | 0.202 [0.189, 0.214] | 0.456 [0.431, 0.483] | 0.624 [0.601, 0.649] | 0.693 [0.671, 0.716] |
| mlp_dino_clip_fb | 0.282 [0.264, 0.298] | 0.539 [0.514, 0.565] | 0.690 [0.667, 0.714] | 0.751 [0.729, 0.774] |
| mlp_qwen_fb | 0.264 [0.247, 0.280] | 0.499 [0.473, 0.525] | 0.674 [0.652, 0.697] | 0.738 [0.718, 0.760] |

## Paired differences (same anchors, same movie resamples)

| difference | mAP | hit@1 | hit@5 | hit@10 |
|---|---|---|---|---|
| mlp_dino_fb - cos_dino | +0.034 [+0.029, +0.038] | +0.005 [-0.003, +0.013] | +0.023 [+0.015, +0.031] | +0.028 [+0.021, +0.035] |
| mlp_clip_fb - cos_clip | +0.032 [+0.028, +0.035] | +0.019 [+0.009, +0.028] | +0.040 [+0.032, +0.049] | +0.049 [+0.041, +0.056] |
| mlp_qwen_fb - cos_qwen | +0.042 [+0.036, +0.047] | +0.005 [-0.004, +0.013] | +0.019 [+0.011, +0.027] | +0.025 [+0.017, +0.033] |
| mlp_qwen_fb - mlp_dino_clip_fb | -0.018 [-0.025, -0.010] | -0.040 [-0.053, -0.027] | -0.016 [-0.027, -0.005] | -0.013 [-0.025, -0.002] |
| mlp_dino_clip_fb - mlp_dino_fb | +0.019 [+0.016, +0.022] | +0.017 [+0.011, +0.023] | +0.023 [+0.017, +0.030] | +0.025 [+0.019, +0.031] |

## mAP by number of relevant shots (scene length minus 1)

anchors per bin: 1 = 750, 2-4 = 1107, 5-9 = 1009, 10+ = 2335

| method | 1 | 2-4 | 5-9 | 10+ |
|---|---|---|---|---|
| random | 0.005 | 0.007 | 0.008 | 0.024 |
| temporal | 0.737 | 0.788 | 0.818 | 0.841 |
| cos_dino | 0.174 | 0.203 | 0.224 | 0.262 |
| cos_clip | 0.144 | 0.159 | 0.162 | 0.187 |
| cos_qwen | 0.205 | 0.209 | 0.209 | 0.240 |
| mlp_dino_fb | 0.191 | 0.228 | 0.252 | 0.307 |
| mlp_clip_fb | 0.169 | 0.188 | 0.192 | 0.223 |
| mlp_dino_clip_fb | 0.213 | 0.246 | 0.274 | 0.324 |
| mlp_qwen_fb | 0.232 | 0.232 | 0.243 | 0.298 |

## hit@1 by number of relevant shots (scene length minus 1)

anchors per bin: 1 = 750, 2-4 = 1107, 5-9 = 1009, 10+ = 2335

| method | 1 | 2-4 | 5-9 | 10+ |
|---|---|---|---|---|
| random | 0.000 | 0.002 | 0.002 | 0.020 |
| temporal | 0.475 | 0.732 | 0.879 | 0.949 |
| cos_dino | 0.124 | 0.292 | 0.523 | 0.746 |
| cos_clip | 0.100 | 0.258 | 0.410 | 0.643 |
| cos_qwen | 0.148 | 0.297 | 0.494 | 0.699 |
| mlp_dino_fb | 0.131 | 0.315 | 0.530 | 0.740 |
| mlp_clip_fb | 0.107 | 0.282 | 0.435 | 0.661 |
| mlp_dino_clip_fb | 0.145 | 0.330 | 0.557 | 0.756 |
| mlp_qwen_fb | 0.165 | 0.304 | 0.482 | 0.706 |

## Readings

- Absolute numbers are much lower when scenes, not shots, are the unit. DINO+CLIP `_fb`: hit@1 0.539 [0.514, 0.565] against 0.748 [0.723, 0.770] with shot-weighted anchors, mAP 0.282 [0.264, 0.298] against 0.338 [0.319, 0.356]; random mAP 0.015 against 0.039. Short scenes are much harder: hit@1 0.145 with 1 relevant shot against 0.756 with 10 or more. The shot-weighted headline overstates a typical scene, so report both tables.
- The conclusions of the shot-weighted table hold. mAP gains of the MLP over cosine are clear for all three families (DINO +0.034 [+0.029, +0.038], CLIP +0.032 [+0.028, +0.035], Qwen +0.042 [+0.036, +0.047]); on hit@1 DINO +0.005 [-0.003, +0.013] and Qwen +0.005 [-0.004, +0.013] are inside the noise, only CLIP gains (+0.019 [+0.009, +0.028]). DINO+CLIP `_fb` is first on all four metrics among the learned models.
- Qwen `_fb` stays below DINO+CLIP `_fb`: mAP -0.018 [-0.025, -0.010], hit@1 -0.040 [-0.053, -0.027]. The gap is smaller than shot-weighted (-0.027 and -0.058), same sign. DINO and Qwen `_fb` have mAP 0.263 and 0.264 (not tested paired), hit@1 0.521 and 0.499.
- In the 1-relevant bin Qwen `_fb` has the highest cells (mAP 0.232 against 0.213, hit@1 0.165 against 0.145 for DINO+CLIP `_fb`). The bins have no CIs (750 anchors), so this is a hint only.
- 5,201 anchors, fewer than the 6,400 shot-weighted ones: a movie with fewer than 100 scenes of 2 or more shots contributes one anchor per scene. Not run here: VLM and histogram baselines, same reasons as in `retrieval.md`.
