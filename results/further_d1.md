# D1: background against people color, costume and lighting (test, main pairs)

Planned in advance (tasks.md 13 D1). Frames at 128x72, 8x4x4 HSV bins, detector person boxes (score >= 0.5). `people` subset: both shots have at least 184 person pixels (2% of the frame) and some background (25036 of 33268 test pairs). Spearman of `full` with the 64x36 `pair_hist.csv` similarity on test pairs 0.996. Cutoffs on val pairs of the same subset; differences are cue minus `full` on identical pairs; part 2 AUC = P(cue of an error > cue of a correct call in the same color bin), bins = quintiles of val main `hist_sim` (edges 0.230, 0.360, 0.469, 0.586). 95% CIs from 1,000 movie resamples. `rho` = Spearman of the model score with the cue on that group's pairs (negatives for false same): a cue correlated with the score differs between errors and correct calls even if the model does not use it, so read AUCs with rho. 17 models x 4 cues x 3 groups are read without correction.

## Readings

- The color signal is spread over the whole frame, not held by the background. On the 25,036 test pairs with people in both shots, the background-only histogram reaches 0.666 balanced accuracy against 0.694 for the whole frame (-0.028 [-0.034, -0.021], AUC -0.036), and the people-only histogram 0.678 (-0.016 [-0.021, -0.011]). The person region (detector boxes, which include some background around each person) is as informative as the rest; neither part alone recovers the whole frame.
- Background color alone (0.666) is far below the learned models (DINO+CLIP `_fb` 0.746, Qwen `_fb` 0.751 on all pairs), so "the background signal" of the blackout experiments (task 8b: removing the moved mask costs more than removing people) is not background color alone: the retrained models use background structure beyond its color histogram, in line with A1.
- Lighting is a weak cue on its own: brightness difference 0.609 (-0.072 [-0.079, -0.064] against the whole-frame histogram), contrast difference 0.577 (-0.104).
- Inside fixed color bins, the cues explain little of the errors. False-same errors have slightly more similar brightness than correct rejections (AUC 0.525 to 0.611, most CIs above 0.5; place models highest, 0.596 to 0.611) and slightly more similar people colors (0.499 to 0.557, except the place models on far negatives, 0.467 to 0.484). Background color separates errors most for the DINO-based MLPs (0.531 to 0.568, CIs above 0.5); for CLIP, Qwen, the VLM and DINO cosine it stays near 0.5 (0.481 to 0.528).
- Missed-same errors have less similar cues than correctly found positives on every cue (AUC 0.369 to 0.463), most of all the people colors (DINO cosine 0.369, the DINO, CLIP, DINO+CLIP and Qwen MLPs 0.404 to 0.421): same-scene pairs whose people look different in color (costume, a different person) are missed more, which matches the cast result of B3.
- All of these AUCs must be read with rho: every cue correlates with every model's score (rho +0.05 to +0.56), and a cue that follows the score differs between errors and correct calls even if the model does not use it. The effects are small (no false-same AUC above 0.611), so costume and lighting are minor contributors beyond color, not explanations of the errors.

## Part 1: each cue alone as a scorer

| subset, cue, slice | pairs | cue bal | full bal | cue minus full, bal | cue AUC | full AUC | cue minus full, AUC |
|---|---|---|---|---|---|---|---|
| all, full, all | 33268 | 0.681 | 0.681 | +0.000 [+0.000, +0.000] | 0.743 | 0.743 | +0.000 [+0.000, +0.000] |
| all, full, neighbor | 24942 | 0.658 | 0.658 | +0.000 [+0.000, +0.000] | 0.715 | 0.715 | +0.000 [+0.000, +0.000] |
| all, full, far | 24960 | 0.703 | 0.703 | +0.000 [+0.000, +0.000] | 0.771 | 0.771 | +0.000 [+0.000, +0.000] |
| all, bright, all | 33268 | 0.609 | 0.681 | -0.072 [-0.079, -0.064] | 0.647 | 0.743 | -0.096 [-0.105, -0.087] |
| all, bright, neighbor | 24942 | 0.594 | 0.658 | -0.064 [-0.072, -0.057] | 0.628 | 0.715 | -0.087 [-0.097, -0.078] |
| all, bright, far | 24960 | 0.624 | 0.703 | -0.079 [-0.090, -0.069] | 0.666 | 0.771 | -0.105 [-0.118, -0.093] |
| all, contrast, all | 33268 | 0.577 | 0.681 | -0.104 [-0.111, -0.096] | 0.598 | 0.743 | -0.145 [-0.153, -0.135] |
| all, contrast, neighbor | 24942 | 0.564 | 0.658 | -0.094 [-0.102, -0.085] | 0.585 | 0.715 | -0.130 [-0.140, -0.120] |
| all, contrast, far | 24960 | 0.589 | 0.703 | -0.114 [-0.124, -0.104] | 0.612 | 0.771 | -0.159 [-0.170, -0.147] |
| people, full, all | 25036 | 0.694 | 0.694 | +0.000 [+0.000, +0.000] | 0.765 | 0.765 | +0.000 [+0.000, +0.000] |
| people, full, neighbor | 18792 | 0.671 | 0.671 | +0.000 [+0.000, +0.000] | 0.733 | 0.733 | +0.000 [+0.000, +0.000] |
| people, full, far | 19023 | 0.716 | 0.716 | +0.000 [+0.000, +0.000] | 0.795 | 0.795 | +0.000 [+0.000, +0.000] |
| people, bg, all | 25036 | 0.666 | 0.694 | -0.028 [-0.034, -0.021] | 0.728 | 0.765 | -0.036 [-0.042, -0.031] |
| people, bg, neighbor | 18792 | 0.643 | 0.671 | -0.028 [-0.036, -0.019] | 0.697 | 0.733 | -0.036 [-0.042, -0.029] |
| people, bg, far | 19023 | 0.688 | 0.716 | -0.028 [-0.035, -0.021] | 0.758 | 0.795 | -0.037 [-0.044, -0.031] |
| people, person, all | 25036 | 0.678 | 0.694 | -0.016 [-0.021, -0.011] | 0.743 | 0.765 | -0.021 [-0.025, -0.018] |
| people, person, neighbor | 18792 | 0.655 | 0.671 | -0.015 [-0.021, -0.010] | 0.713 | 0.733 | -0.020 [-0.024, -0.015] |
| people, person, far | 19023 | 0.700 | 0.716 | -0.016 [-0.023, -0.010] | 0.772 | 0.795 | -0.023 [-0.028, -0.019] |
| people, bright, all | 25036 | 0.614 | 0.694 | -0.080 [-0.087, -0.072] | 0.659 | 0.765 | -0.106 [-0.116, -0.096] |
| people, bright, neighbor | 18792 | 0.597 | 0.671 | -0.073 [-0.083, -0.064] | 0.634 | 0.733 | -0.098 [-0.109, -0.087] |
| people, bright, far | 19023 | 0.631 | 0.716 | -0.086 [-0.096, -0.076] | 0.682 | 0.795 | -0.113 [-0.126, -0.101] |
| people, contrast, all | 25036 | 0.584 | 0.694 | -0.110 [-0.118, -0.100] | 0.609 | 0.765 | -0.156 [-0.166, -0.146] |
| people, contrast, neighbor | 18792 | 0.571 | 0.671 | -0.099 [-0.109, -0.089] | 0.594 | 0.733 | -0.139 [-0.150, -0.128] |
| people, contrast, far | 19023 | 0.596 | 0.716 | -0.120 [-0.130, -0.109] | 0.623 | 0.795 | -0.172 [-0.184, -0.159] |

## Part 2: false same, neighbor, cue AUC errors against correct calls inside color bins

| model | errors (all / people) | bg | person | bright | contrast |
|---|---|---|---|---|---|
| dino_cos | 1832 / 1702 | 0.499 [0.478, 0.519] (rho +0.25) | 0.557 [0.541, 0.575] (rho +0.34) | 0.560 [0.542, 0.576] (rho +0.28) | 0.537 [0.518, 0.558] (rho +0.16) |
| vlm | 2101 / 1686 | 0.517 [0.498, 0.536] (rho +0.26) | 0.534 [0.516, 0.553] (rho +0.29) | 0.566 [0.546, 0.585] (rho +0.24) | 0.539 [0.524, 0.556] (rho +0.11) |
| dino | 2463 / 1897 | 0.554 [0.538, 0.573] (rho +0.36) | 0.534 [0.516, 0.551] (rho +0.36) | 0.558 [0.541, 0.577] (rho +0.25) | 0.533 [0.515, 0.552] (rho +0.13) |
| dino_fb | 2265 / 1750 | 0.558 [0.540, 0.578] (rho +0.37) | 0.534 [0.517, 0.553] (rho +0.37) | 0.559 [0.541, 0.577] (rho +0.26) | 0.539 [0.523, 0.555] (rho +0.13) |
| dino_fbc | 2345 / 1797 | 0.553 [0.535, 0.572] (rho +0.34) | 0.538 [0.519, 0.556] (rho +0.34) | 0.559 [0.541, 0.578] (rho +0.23) | 0.545 [0.527, 0.563] (rho +0.13) |
| clip | 2415 / 1892 | 0.514 [0.493, 0.536] (rho +0.18) | 0.541 [0.524, 0.560] (rho +0.24) | 0.537 [0.519, 0.553] (rho +0.17) | 0.520 [0.506, 0.534] (rho +0.10) |
| clip_fb | 2547 / 1994 | 0.519 [0.502, 0.538] (rho +0.21) | 0.542 [0.526, 0.558] (rho +0.26) | 0.548 [0.529, 0.567] (rho +0.19) | 0.531 [0.515, 0.548] (rho +0.11) |
| clip_fbc | 2590 / 1989 | 0.524 [0.509, 0.540] (rho +0.18) | 0.533 [0.518, 0.550] (rho +0.22) | 0.525 [0.510, 0.539] (rho +0.14) | 0.528 [0.513, 0.543] (rho +0.11) |
| dino_clip | 2607 / 2004 | 0.542 [0.526, 0.559] (rho +0.34) | 0.544 [0.528, 0.560] (rho +0.36) | 0.554 [0.539, 0.569] (rho +0.25) | 0.529 [0.515, 0.545] (rho +0.13) |
| dino_clip_fb | 2448 / 1852 | 0.553 [0.534, 0.574] (rho +0.35) | 0.548 [0.531, 0.566] (rho +0.37) | 0.558 [0.541, 0.577] (rho +0.25) | 0.534 [0.520, 0.549] (rho +0.13) |
| dino_clip_fbc | 2332 / 1769 | 0.538 [0.520, 0.557] (rho +0.32) | 0.546 [0.527, 0.566] (rho +0.34) | 0.550 [0.533, 0.568] (rho +0.23) | 0.543 [0.528, 0.558] (rho +0.13) |
| qwen | 2925 / 2238 | 0.528 [0.508, 0.549] (rho +0.23) | 0.517 [0.498, 0.536] (rho +0.23) | 0.547 [0.529, 0.564] (rho +0.19) | 0.522 [0.507, 0.538] (rho +0.10) |
| qwen_fb | 2481 / 1891 | 0.527 [0.508, 0.548] (rho +0.23) | 0.523 [0.505, 0.544] (rho +0.25) | 0.550 [0.533, 0.567] (rho +0.21) | 0.527 [0.514, 0.541] (rho +0.11) |
| qwen_fbc | 2506 / 1862 | 0.528 [0.508, 0.547] (rho +0.21) | 0.527 [0.507, 0.547] (rho +0.23) | 0.552 [0.533, 0.569] (rho +0.19) | 0.528 [0.515, 0.540] (rho +0.11) |
| place | 632 / 411 | 0.534 [0.488, 0.584] (rho +0.31) | 0.535 [0.492, 0.576] (rho +0.32) | 0.604 [0.568, 0.642] (rho +0.33) | 0.538 [0.507, 0.568] (rho +0.15) |
| place_fb | 894 / 564 | 0.545 [0.500, 0.598] (rho +0.31) | 0.533 [0.503, 0.568] (rho +0.30) | 0.596 [0.559, 0.636] (rho +0.32) | 0.528 [0.496, 0.560] (rho +0.15) |
| place_fbc | 613 / 429 | 0.545 [0.496, 0.598] (rho +0.31) | 0.550 [0.516, 0.580] (rho +0.34) | 0.606 [0.572, 0.645] (rho +0.31) | 0.563 [0.529, 0.599] (rho +0.18) |

## Part 2: false same, far, cue AUC errors against correct calls inside color bins

| model | errors (all / people) | bg | person | bright | contrast |
|---|---|---|---|---|---|
| dino_cos | 1383 / 1315 | 0.481 [0.458, 0.504] (rho +0.20) | 0.547 [0.528, 0.569] (rho +0.31) | 0.578 [0.558, 0.597] (rho +0.23) | 0.545 [0.524, 0.565] (rho +0.11) |
| vlm | 1141 / 920 | 0.485 [0.465, 0.506] (rho +0.15) | 0.522 [0.498, 0.545] (rho +0.18) | 0.576 [0.553, 0.597] (rho +0.20) | 0.521 [0.499, 0.544] (rho +0.06) |
| dino | 1605 / 1234 | 0.551 [0.532, 0.571] (rho +0.31) | 0.530 [0.509, 0.551] (rho +0.32) | 0.565 [0.545, 0.586] (rho +0.23) | 0.518 [0.498, 0.538] (rho +0.10) |
| dino_fb | 1394 / 1078 | 0.568 [0.549, 0.588] (rho +0.32) | 0.540 [0.517, 0.560] (rho +0.31) | 0.572 [0.552, 0.592] (rho +0.23) | 0.526 [0.505, 0.548] (rho +0.10) |
| dino_fbc | 1374 / 1063 | 0.546 [0.525, 0.567] (rho +0.28) | 0.546 [0.526, 0.568] (rho +0.28) | 0.554 [0.535, 0.572] (rho +0.21) | 0.522 [0.505, 0.539] (rho +0.09) |
| clip | 1685 / 1347 | 0.482 [0.463, 0.503] (rho +0.11) | 0.526 [0.509, 0.543] (rho +0.16) | 0.555 [0.538, 0.572] (rho +0.15) | 0.511 [0.491, 0.531] (rho +0.05) |
| clip_fb | 1780 / 1420 | 0.501 [0.480, 0.522] (rho +0.12) | 0.520 [0.501, 0.539] (rho +0.17) | 0.569 [0.551, 0.587] (rho +0.17) | 0.516 [0.497, 0.536] (rho +0.06) |
| clip_fbc | 1645 / 1295 | 0.491 [0.472, 0.512] (rho +0.11) | 0.511 [0.490, 0.530] (rho +0.14) | 0.555 [0.538, 0.572] (rho +0.13) | 0.516 [0.498, 0.533] (rho +0.05) |
| dino_clip | 1614 / 1236 | 0.540 [0.517, 0.561] (rho +0.29) | 0.540 [0.522, 0.558] (rho +0.30) | 0.580 [0.561, 0.600] (rho +0.23) | 0.521 [0.501, 0.543] (rho +0.09) |
| dino_clip_fb | 1476 / 1126 | 0.550 [0.526, 0.575] (rho +0.29) | 0.540 [0.521, 0.561] (rho +0.30) | 0.570 [0.550, 0.591] (rho +0.24) | 0.538 [0.517, 0.559] (rho +0.10) |
| dino_clip_fbc | 1273 / 969 | 0.531 [0.510, 0.553] (rho +0.26) | 0.539 [0.516, 0.560] (rho +0.26) | 0.558 [0.538, 0.579] (rho +0.22) | 0.524 [0.506, 0.541] (rho +0.09) |
| qwen | 1985 / 1532 | 0.508 [0.489, 0.531] (rho +0.13) | 0.509 [0.494, 0.526] (rho +0.14) | 0.559 [0.539, 0.578] (rho +0.16) | 0.517 [0.497, 0.535] (rho +0.07) |
| qwen_fb | 1561 / 1223 | 0.519 [0.499, 0.542] (rho +0.14) | 0.510 [0.491, 0.530] (rho +0.15) | 0.574 [0.555, 0.591] (rho +0.18) | 0.514 [0.493, 0.534] (rho +0.07) |
| qwen_fbc | 1481 / 1137 | 0.524 [0.503, 0.544] (rho +0.12) | 0.499 [0.477, 0.521] (rho +0.13) | 0.557 [0.539, 0.572] (rho +0.16) | 0.523 [0.505, 0.541] (rho +0.07) |
| place | 399 / 241 | 0.565 [0.524, 0.607] (rho +0.29) | 0.484 [0.433, 0.542] (rho +0.26) | 0.611 [0.576, 0.645] (rho +0.33) | 0.548 [0.506, 0.585] (rho +0.14) |
| place_fb | 602 / 373 | 0.563 [0.521, 0.610] (rho +0.27) | 0.472 [0.437, 0.504] (rho +0.24) | 0.604 [0.573, 0.634] (rho +0.30) | 0.519 [0.473, 0.562] (rho +0.12) |
| place_fbc | 339 / 216 | 0.556 [0.518, 0.594] (rho +0.27) | 0.467 [0.424, 0.519] (rho +0.26) | 0.608 [0.569, 0.647] (rho +0.30) | 0.534 [0.493, 0.573] (rho +0.12) |

## Part 2: missed same, cue AUC errors against correct calls inside color bins

| model | errors (all / people) | bg | person | bright | contrast |
|---|---|---|---|---|---|
| dino_cos | 7662 / 4852 | 0.464 [0.449, 0.478] (rho +0.43) | 0.369 [0.354, 0.386] (rho +0.56) | 0.446 [0.435, 0.457] (rho +0.35) | 0.443 [0.432, 0.454] (rho +0.30) |
| vlm | 5446 / 3621 | 0.445 [0.430, 0.461] (rho +0.43) | 0.402 [0.384, 0.419] (rho +0.51) | 0.444 [0.431, 0.459] (rho +0.32) | 0.451 [0.437, 0.463] (rho +0.27) |
| dino | 5030 / 3477 | 0.428 [0.413, 0.440] (rho +0.47) | 0.407 [0.393, 0.421] (rho +0.52) | 0.455 [0.443, 0.467] (rho +0.32) | 0.450 [0.437, 0.462] (rho +0.28) |
| dino_fb | 5106 / 3516 | 0.427 [0.415, 0.439] (rho +0.48) | 0.406 [0.390, 0.421] (rho +0.54) | 0.452 [0.439, 0.464] (rho +0.33) | 0.450 [0.436, 0.463] (rho +0.29) |
| dino_fbc | 4845 / 3341 | 0.432 [0.418, 0.446] (rho +0.46) | 0.420 [0.405, 0.436] (rho +0.52) | 0.451 [0.437, 0.464] (rho +0.33) | 0.448 [0.433, 0.464] (rho +0.29) |
| clip | 6375 / 4609 | 0.436 [0.421, 0.449] (rho +0.34) | 0.406 [0.393, 0.419] (rho +0.40) | 0.457 [0.444, 0.470] (rho +0.24) | 0.453 [0.442, 0.464] (rho +0.22) |
| clip_fb | 5670 / 4048 | 0.437 [0.424, 0.449] (rho +0.37) | 0.408 [0.393, 0.424] (rho +0.42) | 0.455 [0.444, 0.468] (rho +0.25) | 0.457 [0.445, 0.468] (rho +0.23) |
| clip_fbc | 5539 / 4008 | 0.442 [0.427, 0.456] (rho +0.36) | 0.408 [0.395, 0.420] (rho +0.41) | 0.460 [0.447, 0.473] (rho +0.24) | 0.460 [0.448, 0.472] (rho +0.22) |
| dino_clip | 4611 / 3191 | 0.425 [0.412, 0.438] (rho +0.46) | 0.407 [0.395, 0.421] (rho +0.51) | 0.447 [0.434, 0.460] (rho +0.32) | 0.447 [0.436, 0.458] (rho +0.28) |
| dino_clip_fb | 4519 / 3124 | 0.424 [0.411, 0.436] (rho +0.47) | 0.404 [0.389, 0.418] (rho +0.53) | 0.452 [0.440, 0.464] (rho +0.33) | 0.447 [0.434, 0.459] (rho +0.29) |
| dino_clip_fbc | 4630 / 3202 | 0.432 [0.419, 0.446] (rho +0.46) | 0.413 [0.398, 0.426] (rho +0.52) | 0.457 [0.443, 0.470] (rho +0.32) | 0.453 [0.440, 0.466] (rho +0.28) |
| qwen | 3936 / 2776 | 0.429 [0.415, 0.442] (rho +0.39) | 0.420 [0.404, 0.438] (rho +0.43) | 0.459 [0.448, 0.468] (rho +0.26) | 0.451 [0.439, 0.462] (rho +0.23) |
| qwen_fb | 4226 / 2964 | 0.429 [0.415, 0.443] (rho +0.39) | 0.421 [0.405, 0.439] (rho +0.44) | 0.460 [0.447, 0.471] (rho +0.26) | 0.454 [0.443, 0.465] (rho +0.23) |
| qwen_fbc | 4227 / 3014 | 0.442 [0.428, 0.456] (rho +0.38) | 0.421 [0.405, 0.437] (rho +0.44) | 0.463 [0.450, 0.475] (rho +0.26) | 0.452 [0.440, 0.463] (rho +0.24) |
| place | 1503 / 988 | 0.406 [0.383, 0.430] (rho +0.45) | 0.446 [0.418, 0.468] (rho +0.46) | 0.420 [0.397, 0.440] (rho +0.34) | 0.439 [0.415, 0.464] (rho +0.28) |
| place_fb | 1033 / 664 | 0.399 [0.375, 0.424] (rho +0.45) | 0.463 [0.439, 0.490] (rho +0.47) | 0.402 [0.380, 0.429] (rho +0.35) | 0.438 [0.417, 0.459] (rho +0.28) |
| place_fbc | 1439 / 903 | 0.414 [0.384, 0.446] (rho +0.45) | 0.447 [0.417, 0.481] (rho +0.48) | 0.410 [0.384, 0.435] (rho +0.36) | 0.440 [0.414, 0.463] (rho +0.29) |
