# A4: separation of untrained similarity scores by family and tier (test pairs)

Planned in advance (tasks.md 13 A4). Each row: all test same-scene pairs against the tier's negatives. d' is scale-free, so it compares families whose cosines live on different ranges. `clip_cos` = CLIP with its center crop (the default processor), `clip_full_cos` = CLIP on the full frame (task 11). 95% CIs from 1,000 movie resamples. Place: 18 test movies.

## Readings

- Here `dino_cos` is the DINOv3 cosine and `qwen_cos` the cosine of the Qwen3-VL-Embedding-8B features (4096-d); `clip_cos`, `clip_full_cos`, `place_cos` and `hist` are unchanged.
- The 8B cosine beats the DINOv3 cosine in every tier: neighbor AUC 0.748 [0.735, 0.759] against 0.738 (+0.010 [+0.004, +0.015]), far 0.796 [0.786, 0.805] against 0.779 (+0.016 [+0.010, +0.022]), other-movie 0.910 [0.901, 0.919] against 0.874 (+0.036 [+0.031, +0.042]). d' agrees: 0.954 / 1.185 / 1.855 against DINOv3 0.918 / 1.119 / 1.586. The 2B cosine was below the DINOv3 cosine on neighbor and far (-0.027 and -0.035 AUC, `results/task14/v3/task13/further_a4.md`) and above it only against other movies (+0.013), so the larger model moves the untrained score from behind DINOv3 to ahead of it.
- The gap grows with the easiness of the tier (+0.010, +0.016, +0.036): the 8B cosine helps most when the negative is from another movie, where color and style differ most, and least on the neighbor scene. Neighbor negatives are still the hardest tier for every score (8B 0.748, DINOv3 0.738, histogram 0.715, CLIP full frame 0.700, place 0.683, CLIP 0.680).
- The 8B cosine is also above the color histogram in every tier, with non-overlapping CIs (neighbor 0.748 against 0.715, far 0.796 against 0.770, other-movie 0.910 against 0.857). CLIP and place are below DINOv3 in every tier except against other movies, where CLIP is level (-0.001 [-0.010, +0.007]) and CLIP on the full frame is above (+0.013 [+0.004, +0.021]).

## Separation by tier and score

| tier, score | movies | pairs | same scene mean (sd) | negative mean (sd) | d' | AUC | AUC minus DINO cosine |
|---|---|---|---|---|---|---|---|
| neighbor, dino_cos | 64 | 24942 | 0.396 (0.229) | 0.216 (0.158) | 0.918 [0.864, 0.972] | 0.738 [0.725, 0.751] |  |
| neighbor, clip_cos | 64 | 24942 | 0.763 (0.097) | 0.701 (0.093) | 0.650 [0.611, 0.688] | 0.680 [0.669, 0.691] | -0.058 [-0.065, -0.051] |
| neighbor, clip_full_cos | 64 | 24942 | 0.794 (0.089) | 0.731 (0.087) | 0.718 [0.677, 0.761] | 0.700 [0.689, 0.711] | -0.038 [-0.044, -0.031] |
| neighbor, qwen_cos | 64 | 24942 | 0.487 (0.198) | 0.319 (0.151) | 0.954 [0.901, 1.007] | 0.748 [0.735, 0.759] | +0.010 [+0.004, +0.015] |
| neighbor, place_cos | 18 | 6447 | 0.762 (0.105) | 0.693 (0.101) | 0.674 [0.580, 0.770] | 0.683 [0.659, 0.708] | -0.046 [-0.058, -0.033] |
| neighbor, hist | 64 | 24942 | 0.488 (0.194) | 0.339 (0.176) | 0.806 [0.754, 0.857] | 0.715 [0.702, 0.727] | -0.023 [-0.034, -0.013] |
| far, dino_cos | 64 | 24960 | 0.396 (0.229) | 0.187 (0.134) | 1.119 [1.075, 1.168] | 0.779 [0.769, 0.790] |  |
| far, clip_cos | 64 | 24960 | 0.763 (0.097) | 0.692 (0.086) | 0.779 [0.740, 0.818] | 0.715 [0.706, 0.725] | -0.064 [-0.072, -0.056] |
| far, clip_full_cos | 64 | 24960 | 0.794 (0.089) | 0.722 (0.081) | 0.854 [0.812, 0.896] | 0.737 [0.727, 0.746] | -0.043 [-0.050, -0.035] |
| far, qwen_cos | 64 | 24960 | 0.487 (0.198) | 0.287 (0.133) | 1.185 [1.137, 1.233] | 0.796 [0.786, 0.805] | +0.016 [+0.010, +0.022] |
| far, place_cos | 18 | 6360 | 0.762 (0.105) | 0.679 (0.097) | 0.822 [0.718, 0.930] | 0.718 [0.693, 0.744] | -0.058 [-0.069, -0.045] |
| far, hist | 64 | 24960 | 0.488 (0.194) | 0.299 (0.165) | 1.052 [0.998, 1.108] | 0.770 [0.758, 0.781] | -0.010 [-0.021, +0.001] |
| other_movie, dino_cos | 64 | 19834 | 0.396 (0.229) | 0.117 (0.099) | 1.586 [1.515, 1.655] | 0.874 [0.863, 0.884] |  |
| other_movie, clip_cos | 64 | 19834 | 0.763 (0.097) | 0.620 (0.083) | 1.580 [1.490, 1.668] | 0.873 [0.859, 0.885] | -0.001 [-0.010, +0.007] |
| other_movie, clip_full_cos | 64 | 19834 | 0.794 (0.089) | 0.652 (0.081) | 1.667 [1.569, 1.764] | 0.887 [0.873, 0.899] | +0.013 [+0.004, +0.021] |
| other_movie, qwen_cos | 64 | 19834 | 0.487 (0.198) | 0.195 (0.102) | 1.855 [1.783, 1.933] | 0.910 [0.901, 0.919] | +0.036 [+0.031, +0.042] |
| other_movie, place_cos | 18 | 4526 | 0.762 (0.105) | 0.642 (0.093) | 1.208 [1.059, 1.385] | 0.800 [0.771, 0.833] | -0.072 [-0.095, -0.046] |
| other_movie, hist | 64 | 19834 | 0.488 (0.194) | 0.225 (0.144) | 1.540 [1.448, 1.630] | 0.857 [0.842, 0.870] | -0.017 [-0.030, -0.005] |
