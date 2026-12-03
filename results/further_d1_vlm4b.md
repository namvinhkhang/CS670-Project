# D1: background against people color, costume and lighting (test, main pairs)

Planned in advance (tasks.md 13 D1). Frames at 128x72, 8x4x4 HSV bins, detector person boxes (score >= 0.5). `people` subset: both shots have at least 184 person pixels (2% of the frame) and some background (25036 of 33268 test pairs). Spearman of `full` with the 64x36 `pair_hist.csv` similarity on test pairs 0.996. Cutoffs on val pairs of the same subset; differences are cue minus `full` on identical pairs; part 2 AUC = P(cue of an error > cue of a correct call in the same color bin), bins = quintiles of val main `hist_sim` (edges 0.230, 0.360, 0.469, 0.586). 95% CIs from 1,000 movie resamples. `rho` = Spearman of the model score with the cue on that group's pairs (negatives for false same): a cue correlated with the score differs between errors and correct calls even if the model does not use it, so read AUCs with rho. 17 models x 4 cues x 3 groups are read without correction.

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
| vlm4b | 1869 / 1448 | 0.511 [0.492, 0.530] (rho +0.21) | 0.521 [0.503, 0.540] (rho +0.27) | 0.582 [0.561, 0.603] (rho +0.24) | 0.534 [0.519, 0.548] (rho +0.11) |

## Part 2: false same, far, cue AUC errors against correct calls inside color bins

| model | errors (all / people) | bg | person | bright | contrast |
|---|---|---|---|---|---|
| dino_cos | 1383 / 1315 | 0.481 [0.458, 0.504] (rho +0.20) | 0.547 [0.528, 0.569] (rho +0.31) | 0.578 [0.558, 0.597] (rho +0.23) | 0.545 [0.524, 0.565] (rho +0.11) |
| vlm | 1141 / 920 | 0.485 [0.465, 0.506] (rho +0.15) | 0.522 [0.498, 0.545] (rho +0.18) | 0.576 [0.553, 0.597] (rho +0.20) | 0.521 [0.499, 0.544] (rho +0.06) |
| vlm4b | 954 / 743 | 0.489 [0.466, 0.511] (rho +0.11) | 0.513 [0.491, 0.537] (rho +0.17) | 0.595 [0.568, 0.619] (rho +0.18) | 0.538 [0.514, 0.561] (rho +0.05) |

## Part 2: missed same, cue AUC errors against correct calls inside color bins

| model | errors (all / people) | bg | person | bright | contrast |
|---|---|---|---|---|---|
| dino_cos | 7662 / 4852 | 0.464 [0.449, 0.478] (rho +0.43) | 0.369 [0.354, 0.386] (rho +0.56) | 0.446 [0.435, 0.457] (rho +0.35) | 0.443 [0.432, 0.454] (rho +0.30) |
| vlm | 5446 / 3621 | 0.445 [0.430, 0.461] (rho +0.43) | 0.402 [0.384, 0.419] (rho +0.51) | 0.444 [0.431, 0.459] (rho +0.32) | 0.451 [0.437, 0.463] (rho +0.27) |
| vlm4b | 5605 / 3801 | 0.455 [0.439, 0.468] (rho +0.39) | 0.409 [0.394, 0.426] (rho +0.48) | 0.437 [0.423, 0.449] (rho +0.32) | 0.451 [0.437, 0.464] (rho +0.27) |
