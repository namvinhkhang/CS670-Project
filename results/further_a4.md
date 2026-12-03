# A4: separation of untrained similarity scores by family and tier (test pairs)

Planned in advance (tasks.md 13 A4). Each row: all test same-scene pairs against the tier's negatives. d' is scale-free, so it compares families whose cosines live on different ranges. `clip_cos` = CLIP with its center crop (the default processor), `clip_full_cos` = CLIP on the full frame (task 11). 95% CIs from 1,000 movie resamples. Place: 18 test movies.

## Readings

- CLIP's untrained cosine separates scenes worse than DINO's at both in-movie tiers, in AUC and in d', so the gap is in the scores, not in the cutoff: neighbor AUC 0.680 against 0.716 (difference -0.036 [-0.044, -0.028]), d' 0.650 against 0.831; far AUC 0.715 against 0.750 (-0.034 [-0.042, -0.026]), d' 0.779 against 0.980.
- The center crop explains more than half of it: CLIP on the full frame cuts the AUC gap to -0.016 [-0.023, -0.008] (neighbor) and -0.013 [-0.021, -0.004] (far), d' 0.718 and 0.854. The rest is the features: full-frame CLIP is still below DINO.
- Against other movies the order flips: CLIP 0.873 and CLIP full frame 0.887 against DINO 0.839 (+0.034 [+0.023, +0.045] and +0.048 [+0.038, +0.058]), Qwen +0.048. CLIP and Qwen tell movies apart better than DINO and scenes inside a movie worse (Qwen ties DINO inside movies, -0.006 and -0.005). This matches A3: CLIP and Qwen carry about twice DINO's movie share of variance (0.163 to 0.187 against 0.073). Their features weight what a movie is about and how it looks overall, DINO weights the layout of the frame.
- CLIP's cosines sit in a narrow high band (same scene 0.763, sd 0.097; neighbor negatives 0.701, sd 0.093) against DINO's wide one (0.447, sd 0.197; 0.303, sd 0.146). d' removes that scale, so the narrow band is not the cause, but it is why one cosine cutoff transfers poorly between families.
- The histogram matches DINO cosine on neighbors (-0.001 [-0.012, +0.009]) and beats it on far negatives (+0.020 [+0.010, +0.030]). Place cosine is below DINO on its 18 movies at every tier (-0.024 to -0.044).

## Separation by tier and score

| tier, score | movies | pairs | same scene mean (sd) | negative mean (sd) | d' | AUC | AUC minus DINO cosine |
|---|---|---|---|---|---|---|---|
| neighbor, dino_cos | 64 | 24942 | 0.447 (0.197) | 0.303 (0.146) | 0.831 [0.782, 0.879] | 0.716 [0.704, 0.728] |  |
| neighbor, clip_cos | 64 | 24942 | 0.763 (0.097) | 0.701 (0.093) | 0.650 [0.611, 0.688] | 0.680 [0.669, 0.691] | -0.036 [-0.044, -0.028] |
| neighbor, clip_full_cos | 64 | 24942 | 0.794 (0.089) | 0.731 (0.087) | 0.718 [0.677, 0.761] | 0.700 [0.689, 0.711] | -0.016 [-0.023, -0.008] |
| neighbor, qwen_cos | 64 | 24942 | 0.604 (0.178) | 0.471 (0.158) | 0.788 [0.742, 0.835] | 0.711 [0.699, 0.722] | -0.006 [-0.013, +0.003] |
| neighbor, place_cos | 18 | 6447 | 0.762 (0.105) | 0.693 (0.101) | 0.674 [0.580, 0.770] | 0.683 [0.659, 0.708] | -0.024 [-0.035, -0.015] |
| neighbor, hist | 64 | 24942 | 0.488 (0.194) | 0.339 (0.176) | 0.806 [0.754, 0.857] | 0.715 [0.702, 0.727] | -0.001 [-0.012, +0.009] |
| far, dino_cos | 64 | 24960 | 0.447 (0.197) | 0.283 (0.131) | 0.980 [0.937, 1.024] | 0.750 [0.739, 0.761] |  |
| far, clip_cos | 64 | 24960 | 0.763 (0.097) | 0.692 (0.086) | 0.779 [0.740, 0.818] | 0.715 [0.706, 0.725] | -0.034 [-0.042, -0.026] |
| far, clip_full_cos | 64 | 24960 | 0.794 (0.089) | 0.722 (0.081) | 0.854 [0.812, 0.896] | 0.737 [0.727, 0.746] | -0.013 [-0.021, -0.004] |
| far, qwen_cos | 64 | 24960 | 0.604 (0.178) | 0.451 (0.146) | 0.936 [0.888, 0.986] | 0.745 [0.734, 0.756] | -0.005 [-0.013, +0.004] |
| far, place_cos | 18 | 6360 | 0.762 (0.105) | 0.679 (0.097) | 0.822 [0.718, 0.930] | 0.718 [0.693, 0.744] | -0.033 [-0.043, -0.023] |
| far, hist | 64 | 24960 | 0.488 (0.194) | 0.299 (0.165) | 1.052 [0.998, 1.108] | 0.770 [0.758, 0.781] | +0.020 [+0.010, +0.030] |
| other_movie, dino_cos | 64 | 19834 | 0.447 (0.197) | 0.221 (0.114) | 1.399 [1.341, 1.460] | 0.839 [0.828, 0.850] |  |
| other_movie, clip_cos | 64 | 19834 | 0.763 (0.097) | 0.620 (0.083) | 1.580 [1.490, 1.668] | 0.873 [0.859, 0.885] | +0.034 [+0.023, +0.045] |
| other_movie, clip_full_cos | 64 | 19834 | 0.794 (0.089) | 0.652 (0.081) | 1.667 [1.569, 1.764] | 0.887 [0.873, 0.899] | +0.048 [+0.038, +0.058] |
| other_movie, qwen_cos | 64 | 19834 | 0.604 (0.178) | 0.338 (0.121) | 1.741 [1.645, 1.836] | 0.887 [0.874, 0.899] | +0.048 [+0.038, +0.059] |
| other_movie, place_cos | 18 | 4526 | 0.762 (0.105) | 0.642 (0.093) | 1.208 [1.059, 1.385] | 0.800 [0.771, 0.833] | -0.044 [-0.061, -0.025] |
| other_movie, hist | 64 | 19834 | 0.488 (0.194) | 0.225 (0.144) | 1.540 [1.448, 1.630] | 0.857 [0.842, 0.870] | +0.018 [+0.007, +0.028] |
