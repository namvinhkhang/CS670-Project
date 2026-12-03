# B1: cross-movie scale problem (test, main pairs, 64 movies, 33,268 pairs)

Planned in advance (tasks.md 13 B1). Pooled AUC ranks all test pairs together; per-movie AUC ranks pairs inside one movie, then the mean over movies. Balanced accuracy uses each model's val cutoff. `own cutoff per movie` is an ORACLE bound that uses test labels: per movie, anchor scenes split at random into two halves, the best cutoff of one half applied to the other (cross-fitted). 95% CIs from 1,000 movie resamples. `_fbc` = per-movie centering (transductive ablation).

## Readings

- There is no cross-movie scale problem. Mean per-movie AUC minus pooled AUC is between -0.003 and +0.005 for every model: -0.003 to +0.001 for the learned models (pooled is if anything slightly higher), +0.005 for DINO cosine [+0.002, +0.008] and the histogram [+0.001, +0.009], +0.002 [-0.001, +0.006] for the VLM. Scores of different movies sit on the same scale.
- A cutoff per movie does not help. The cross-fitted per-movie cutoff (an oracle bound that uses test labels) changes balanced accuracy by -0.005 to +0.002: for example Qwen `_fb` -0.005 [-0.008, -0.001], DINO+CLIP `_fb` -0.005 [-0.008, -0.002], VLM +0.002 [-0.002, +0.007]. A cutoff fitted on half a movie (about 260 pairs) is noisier than the single val cutoff, and there is no movie offset for it to remove.
- Movies do differ in difficulty: per-movie balanced accuracy has sd 0.033 to 0.046, and the 10th to 90th percentile spans about 0.10 (Qwen `_fb` 0.699 to 0.801, DINO+CLIP `_fb` 0.684 to 0.805). That spread is about which movies are hard (B2), not about score scale.
- So the centering gain is not a scale fix: DINO+CLIP `_fbc` mean per-movie AUC 0.827 against 0.824 for `_fb`, Qwen `_fbc` 0.830 against 0.827, the gain shows inside movies. Centering changes the features before the MLP (it removes the movie mean from each shot), which changes the ranking within a movie, consistent with its gain being on far negatives only (`eval_centering.md`).

## Pooled against per-movie

| model | pooled AUC | mean per-movie AUC | within minus pooled | pooled bal | per-movie bal mean (sd) | per-movie bal p10 to p90 | bal, own cutoff per movie | own minus global cutoff |
|---|---|---|---|---|---|---|---|---|
| dino_cos | 0.733 | 0.738 | +0.005 [+0.002, +0.008] | 0.673 | 0.672 (0.033) | 0.632 to 0.713 | 0.668 | -0.005 [-0.009, -0.001] |
| hist | 0.742 | 0.747 | +0.005 [+0.001, +0.009] | 0.680 | 0.678 (0.041) | 0.631 to 0.737 | 0.681 | +0.001 [-0.005, +0.006] |
| vlm | 0.816 | 0.818 | +0.002 [-0.001, +0.006] | 0.739 | 0.737 (0.037) | 0.688 to 0.786 | 0.741 | +0.002 [-0.002, +0.007] |
| dino | 0.803 | 0.801 | -0.002 [-0.005, +0.001] | 0.727 | 0.725 (0.041) | 0.675 to 0.782 | 0.723 | -0.004 [-0.007, -0.001] |
| dino_fb | 0.815 | 0.813 | -0.002 [-0.005, +0.001] | 0.737 | 0.735 (0.043) | 0.685 to 0.793 | 0.732 | -0.004 [-0.008, -0.001] |
| clip | 0.757 | 0.759 | +0.001 [-0.002, +0.004] | 0.685 | 0.684 (0.034) | 0.652 to 0.730 | 0.683 | -0.002 [-0.006, +0.001] |
| clip_fb | 0.773 | 0.773 | +0.000 [-0.003, +0.003] | 0.700 | 0.698 (0.037) | 0.652 to 0.748 | 0.696 | -0.003 [-0.007, +0.000] |
| dino_clip | 0.813 | 0.812 | -0.002 [-0.004, +0.001] | 0.735 | 0.733 (0.044) | 0.681 to 0.787 | 0.734 | -0.001 [-0.004, +0.003] |
| dino_clip_fb | 0.826 | 0.824 | -0.001 [-0.005, +0.002] | 0.746 | 0.744 (0.046) | 0.684 to 0.805 | 0.741 | -0.005 [-0.008, -0.002] |
| qwen | 0.812 | 0.812 | -0.000 [-0.004, +0.003] | 0.734 | 0.732 (0.040) | 0.695 to 0.780 | 0.734 | -0.000 [-0.004, +0.003] |
| qwen_fb | 0.828 | 0.827 | -0.001 [-0.005, +0.002] | 0.751 | 0.749 (0.043) | 0.699 to 0.801 | 0.747 | -0.005 [-0.008, -0.001] |
| dino_clip_fbc | 0.830 | 0.827 | -0.003 [-0.006, -0.000] | 0.752 | 0.750 (0.041) | 0.697 to 0.801 | 0.751 | -0.002 [-0.005, +0.002] |
| qwen_fbc | 0.832 | 0.830 | -0.003 [-0.007, +0.000] | 0.753 | 0.752 (0.038) | 0.697 to 0.793 | 0.749 | -0.005 [-0.008, -0.001] |
