# Retrieval (task 9)

64 test movies, 6400 anchors (at most 100 per movie, shots of scenes with 2 or more shots), pool = all other labeled shots of the movie (median 1541, range 605 to 3040), relevant = other shots of the anchor's scene (median 29, mean 53.0). Mean over anchors, 95% CI by resampling movies (1000x). `random` and `temporal` are references, not models: `temporal` ranks by distance in shot index.

## Overall

| method | mAP | hit@1 | hit@5 | hit@10 |
|---|---|---|---|---|
| random | 0.039 [0.034, 0.045] | 0.037 [0.030, 0.046] | 0.145 [0.127, 0.167] | 0.239 [0.212, 0.270] |
| temporal | 0.836 [0.833, 0.840] | 0.940 [0.933, 0.947] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] |
| cos_dino | 0.275 [0.260, 0.289] | 0.734 [0.709, 0.758] | 0.848 [0.831, 0.864] | 0.888 [0.875, 0.900] |
| cos_clip | 0.206 [0.194, 0.220] | 0.638 [0.611, 0.666] | 0.794 [0.774, 0.812] | 0.844 [0.826, 0.860] |
| cos_qwen | 0.254 [0.239, 0.269] | 0.695 [0.670, 0.719] | 0.840 [0.823, 0.856] | 0.884 [0.870, 0.897] |
| mlp_dino_fb | 0.319 [0.300, 0.336] | 0.740 [0.717, 0.763] | 0.863 [0.848, 0.878] | 0.902 [0.889, 0.914] |
| mlp_clip_fb | 0.244 [0.229, 0.260] | 0.655 [0.628, 0.683] | 0.819 [0.801, 0.838] | 0.870 [0.855, 0.885] |
| mlp_dino_clip_fb | 0.338 [0.319, 0.356] | 0.748 [0.723, 0.770] | 0.875 [0.861, 0.888] | 0.907 [0.895, 0.918] |
| mlp_qwen_fb | 0.311 [0.292, 0.330] | 0.690 [0.664, 0.714] | 0.845 [0.828, 0.861] | 0.894 [0.881, 0.906] |

## Paired differences (same anchors, same movie resamples)

| difference | mAP | hit@1 | hit@5 | hit@10 |
|---|---|---|---|---|
| mlp_dino_fb - cos_dino | +0.044 [+0.039, +0.048] | +0.006 [-0.000, +0.013] | +0.015 [+0.009, +0.021] | +0.014 [+0.009, +0.019] |
| mlp_clip_fb - cos_clip | +0.037 [+0.034, +0.041] | +0.017 [+0.009, +0.025] | +0.025 [+0.017, +0.033] | +0.026 [+0.019, +0.034] |
| mlp_qwen_fb - cos_qwen | +0.057 [+0.052, +0.062] | -0.005 [-0.013, +0.004] | +0.005 [-0.001, +0.011] | +0.010 [+0.004, +0.015] |
| mlp_qwen_fb - mlp_dino_clip_fb | -0.027 [-0.034, -0.020] | -0.058 [-0.070, -0.047] | -0.030 [-0.040, -0.021] | -0.014 [-0.022, -0.006] |
| mlp_dino_clip_fb - mlp_dino_fb | +0.019 [+0.017, +0.022] | +0.008 [+0.002, +0.014] | +0.012 [+0.006, +0.019] | +0.005 [+0.000, +0.011] |

## mAP by number of relevant shots (scene length minus 1)

anchors per bin: 1 = 120, 2-4 = 339, 5-9 = 625, 10+ = 5316

| method | 1 | 2-4 | 5-9 | 10+ |
|---|---|---|---|---|
| random | 0.021 | 0.006 | 0.011 | 0.045 |
| temporal | 0.746 | 0.793 | 0.820 | 0.842 |
| cos_dino | 0.181 | 0.239 | 0.238 | 0.284 |
| cos_clip | 0.158 | 0.181 | 0.173 | 0.213 |
| cos_qwen | 0.182 | 0.227 | 0.210 | 0.262 |
| mlp_dino_fb | 0.193 | 0.255 | 0.271 | 0.331 |
| mlp_clip_fb | 0.181 | 0.207 | 0.197 | 0.253 |
| mlp_dino_clip_fb | 0.199 | 0.272 | 0.293 | 0.351 |
| mlp_qwen_fb | 0.197 | 0.253 | 0.250 | 0.324 |

## hit@1 by number of relevant shots (scene length minus 1)

anchors per bin: 1 = 120, 2-4 = 339, 5-9 = 625, 10+ = 5316

| method | 1 | 2-4 | 5-9 | 10+ |
|---|---|---|---|---|
| random | 0.017 | 0.000 | 0.005 | 0.044 |
| temporal | 0.492 | 0.755 | 0.864 | 0.971 |
| cos_dino | 0.133 | 0.375 | 0.547 | 0.792 |
| cos_clip | 0.108 | 0.289 | 0.438 | 0.696 |
| cos_qwen | 0.125 | 0.324 | 0.483 | 0.756 |
| mlp_dino_fb | 0.133 | 0.357 | 0.557 | 0.800 |
| mlp_clip_fb | 0.133 | 0.310 | 0.450 | 0.713 |
| mlp_dino_clip_fb | 0.142 | 0.363 | 0.571 | 0.807 |
| mlp_qwen_fb | 0.142 | 0.339 | 0.491 | 0.748 |

## Readings

- Appearance finds the first scene mate but not the rest. DINO+CLIP `_fb` has hit@1 0.748 [0.723, 0.770] but mAP 0.338 [0.319, 0.356], against random 0.037 and 0.039. The `temporal` reference (closest shot index first, not a model) reaches hit@1 0.940 and mAP 0.836, so ranking by look alone leaves most scene mates behind frames of other scenes. Why those frames outrank them (similar color or set is the likely cause) was not checked by eye for retrieval.
- The learned MLP beats cosine on mAP for every family, clear of 0: DINO +0.044 [+0.039, +0.048], CLIP +0.037 [+0.034, +0.041], Qwen +0.057 [+0.052, +0.062]. On hit@1 it does not: DINO +0.006 [-0.000, +0.013], Qwen -0.005 [-0.013, +0.004], only CLIP gains (+0.017 [+0.009, +0.025]). The MLP improves the deeper ranks, not the top hit.
- DINO+CLIP `_fb` is the best learned model on all four metrics. Over DINO alone: mAP +0.019 [+0.017, +0.022], hit@1 +0.008 [+0.002, +0.014]. Qwen `_fb` is below it: mAP -0.027 [-0.034, -0.020], hit@1 -0.058 [-0.070, -0.047]. This reverses the pair-classification order (Qwen `_fb` 0.751 and DINO+CLIP `_fb` 0.746 balanced accuracy on test), so the headline of the pair task is not the headline of retrieval. The headline rule (val AUC on pairs, see NOTES) is not changed by this, report both.
- By scene length, hit@1 rises from bin to bin for every model and cosine row. mAP is higher in the 10+ bin than in the 1 bin for all of them, but not bin to bin (cos_dino 0.239 then 0.238 for 2-4 and 5-9, mlp_clip_fb 0.207 then 0.197). Chance moves too (random mAP 0.021 with 1 relevant shot, 0.045 with 10 or more). DINO+CLIP hit@1 goes from 0.142 (1 relevant, 120 anchors) to 0.807 (10+, 5,316 anchors). The per-bin cells have no CI, the 1 and 2-4 bins are small.
- Anchors are sampled by shot, so long scenes dominate: 5,316 of 6,400 anchors (0.83) sit in scenes with 11 or more shots, and the overall numbers mostly describe those. The pool is the whole movie (median 1,541 shots), a much harder setting than the balanced pair task, so retrieval numbers are not comparable to pair accuracy.
- Not run: the zero-shot VLM (10.5M pairs in total (about 165k per movie), at roughly 0.2 s per pair that is weeks, not feasible) and the histogram baseline (no histograms for the pool shots).
