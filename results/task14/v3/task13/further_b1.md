# B1: cross-movie scale problem (test, main pairs, 64 movies, 33,268 pairs)

Planned in advance (tasks.md 13 B1). Pooled AUC ranks all test pairs together; per-movie AUC ranks pairs inside one movie, then the mean over movies. Balanced accuracy uses each model's val cutoff. `own cutoff per movie` is an ORACLE bound that uses test labels: per movie, anchor scenes split at random into two halves, the best cutoff of one half applied to the other (cross-fitted). 95% CIs from 1,000 movie resamples. `_fbc` = per-movie centering (transductive ablation).

## Pooled against per-movie

| model | pooled AUC | mean per-movie AUC | within minus pooled | pooled bal | per-movie bal mean (sd) | per-movie bal p10 to p90 | bal, own cutoff per movie | own minus global cutoff |
|---|---|---|---|---|---|---|---|---|
| dino_cos | 0.759 | 0.763 | +0.004 [+0.001, +0.008] | 0.695 | 0.693 (0.039) | 0.646 to 0.734 | 0.697 | +0.001 [-0.004, +0.007] |
| hist | 0.742 | 0.747 | +0.005 [+0.001, +0.009] | 0.680 | 0.678 (0.041) | 0.631 to 0.737 | 0.681 | +0.001 [-0.005, +0.006] |
| vlm | 0.816 | 0.818 | +0.002 [-0.001, +0.006] | 0.739 | 0.737 (0.037) | 0.688 to 0.786 | 0.741 | +0.002 [-0.002, +0.007] |
| dino | 0.828 | 0.826 | -0.002 [-0.005, +0.001] | 0.750 | 0.746 (0.043) | 0.687 to 0.803 | 0.747 | -0.002 [-0.005, +0.001] |
| dino_fb | 0.840 | 0.838 | -0.002 [-0.005, +0.001] | 0.763 | 0.760 (0.045) | 0.701 to 0.814 | 0.761 | -0.002 [-0.005, +0.001] |
| clip | 0.757 | 0.759 | +0.001 [-0.002, +0.004] | 0.685 | 0.684 (0.034) | 0.652 to 0.730 | 0.683 | -0.002 [-0.006, +0.001] |
| clip_fb | 0.773 | 0.773 | +0.000 [-0.003, +0.003] | 0.700 | 0.698 (0.037) | 0.652 to 0.748 | 0.696 | -0.003 [-0.007, +0.000] |
| dino_clip | 0.832 | 0.831 | -0.002 [-0.005, +0.001] | 0.752 | 0.750 (0.040) | 0.702 to 0.801 | 0.753 | +0.001 [-0.003, +0.004] |
| dino_clip_fb | 0.845 | 0.843 | -0.002 [-0.005, +0.001] | 0.767 | 0.765 (0.045) | 0.712 to 0.814 | 0.764 | -0.003 [-0.006, -0.000] |
| qwen | 0.812 | 0.812 | -0.000 [-0.004, +0.003] | 0.734 | 0.732 (0.040) | 0.695 to 0.780 | 0.734 | -0.000 [-0.004, +0.003] |
| qwen_fb | 0.828 | 0.827 | -0.001 [-0.005, +0.002] | 0.751 | 0.749 (0.043) | 0.699 to 0.801 | 0.747 | -0.005 [-0.008, -0.001] |
| dino_clip_fbc | 0.848 | 0.845 | -0.002 [-0.005, +0.000] | 0.769 | 0.767 (0.040) | 0.713 to 0.817 | 0.766 | -0.003 [-0.006, -0.000] |
| qwen_fbc | 0.832 | 0.830 | -0.003 [-0.007, +0.000] | 0.753 | 0.752 (0.038) | 0.697 to 0.793 | 0.749 | -0.005 [-0.008, -0.001] |
