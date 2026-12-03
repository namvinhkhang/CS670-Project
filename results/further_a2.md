# A2: which pair-feature channel does the MLP use? (val first, then test main pairs)

Planned in advance (tasks.md 13 A2). `product` = the MLP sees only f(a)*f(b), `diff` = only |f(a)-f(b)|, `both` = the standard model (both halves). Same frozen hyperparameters, standardization and 5 seeds; `_fb` = fresh pairs + noise 0.5, 100 epochs. Val AUC is what a choice would rest on; test columns are descriptive, differences on identical test pairs with 95% CIs from 1,000 movie resamples. For unit vectors the two halves carry related information (|a-b|^2 summed = 2 - 2 * sum of a*b), so a tie is possible by construction.

## Readings

- The product channel carries almost all of the signal. With only f(a)*f(b) the val AUC is a little lower than with both halves for every model (DINO 0.8008 against 0.8048, DINO `_fb` 0.8086 against 0.8166, DINO+CLIP `_fb` 0.8220 against 0.8285, Qwen `_fb` 0.8233 against 0.8292), and on test the product-only model loses -0.001 to -0.007 balanced accuracy (Qwen plain ties, -0.001 [-0.005, +0.002]; the `_fb` models -0.005 to -0.007, CIs below 0).
- The absolute difference alone is clearly weaker: val AUC 0.7750 to 0.8007 against 0.8048 to 0.8292 for both, test balanced accuracy -0.021 to -0.028 (DINO `_fb` -0.028 [-0.033, -0.023], Qwen `_fb` -0.022 [-0.026, -0.017], DINO+CLIP `_fb` -0.022 [-0.027, -0.018]). It loses more on far negatives (-0.025 to -0.032) than on neighbor negatives (-0.014 to -0.023).
- So the MLP mostly reads per-dimension agreement, the terms whose plain sum is the cosine, and weights them non-linearly; the difference half adds a small, consistent extra (0.005 to 0.007 balanced accuracy for the `_fb` models). Together with A1 (the MLP beats cosine plus color by 0.035 to 0.046), the learned gain is a learned weighting of which feature dimensions must agree, which a single cosine with equal weights cannot express.
- No choice follows from this: both halves stay in the model (best val AUC for every family and setting).

## Channels against both halves

| model, channels | val AUC (ensemble) | val AUC (seed mean) | test bal | test AUC | minus both, bal, all | minus both, bal, neighbor | minus both, bal, far | minus both, AUC, all |
|---|---|---|---|---|---|---|---|---|
| dino, both | 0.8048 | 0.8033 | 0.727 | 0.803 |  |  |  |  |
| dino, product | 0.8008 | 0.7987 | 0.723 | 0.798 | -0.004 [-0.006, -0.001] | -0.003 [-0.007, +0.001] | -0.004 [-0.007, -0.001] | -0.004 [-0.006, -0.002] |
| dino, diff | 0.7750 | 0.7730 | 0.701 | 0.774 | -0.025 [-0.030, -0.021] | -0.019 [-0.025, -0.013] | -0.032 [-0.036, -0.027] | -0.028 [-0.032, -0.025] |
| dino_fb, both | 0.8166 | 0.8131 | 0.737 | 0.815 |  |  |  |  |
| dino_fb, product | 0.8086 | 0.8064 | 0.731 | 0.806 | -0.005 [-0.008, -0.003] | -0.006 [-0.010, -0.002] | -0.005 [-0.008, -0.001] | -0.008 [-0.010, -0.007] |
| dino_fb, diff | 0.7866 | 0.7838 | 0.709 | 0.786 | -0.028 [-0.033, -0.023] | -0.023 [-0.029, -0.018] | -0.032 [-0.038, -0.027] | -0.029 [-0.033, -0.025] |
| dino_clip, both | 0.8154 | 0.8136 | 0.735 | 0.813 |  |  |  |  |
| dino_clip, product | 0.8117 | 0.8091 | 0.730 | 0.809 | -0.005 [-0.008, -0.001] | -0.003 [-0.007, +0.001] | -0.006 [-0.010, -0.003] | -0.004 [-0.006, -0.002] |
| dino_clip, diff | 0.7872 | 0.7856 | 0.713 | 0.787 | -0.021 [-0.026, -0.016] | -0.014 [-0.020, -0.008] | -0.028 [-0.033, -0.023] | -0.026 [-0.029, -0.023] |
| dino_clip_fb, both | 0.8285 | 0.8247 | 0.746 | 0.826 |  |  |  |  |
| dino_clip_fb, product | 0.8220 | 0.8195 | 0.739 | 0.819 | -0.007 [-0.009, -0.004] | -0.008 [-0.012, -0.005] | -0.005 [-0.009, -0.001] | -0.007 [-0.008, -0.005] |
| dino_clip_fb, diff | 0.8007 | 0.7967 | 0.724 | 0.801 | -0.022 [-0.027, -0.018] | -0.019 [-0.024, -0.013] | -0.026 [-0.031, -0.021] | -0.025 [-0.029, -0.022] |
| qwen, both | 0.8117 | 0.8100 | 0.734 | 0.812 |  |  |  |  |
| qwen, product | 0.8093 | 0.8072 | 0.733 | 0.808 | -0.001 [-0.005, +0.002] | -0.000 [-0.004, +0.004] | -0.002 [-0.007, +0.002] | -0.005 [-0.007, -0.002] |
| qwen, diff | 0.7785 | 0.7763 | 0.710 | 0.784 | -0.024 [-0.029, -0.019] | -0.017 [-0.023, -0.011] | -0.032 [-0.037, -0.026] | -0.028 [-0.032, -0.025] |
| qwen_fb, both | 0.8292 | 0.8243 | 0.751 | 0.828 |  |  |  |  |
| qwen_fb, product | 0.8233 | 0.8202 | 0.744 | 0.821 | -0.007 [-0.010, -0.004] | -0.009 [-0.012, -0.005] | -0.006 [-0.010, -0.002] | -0.007 [-0.009, -0.005] |
| qwen_fb, diff | 0.8003 | 0.7944 | 0.730 | 0.806 | -0.022 [-0.026, -0.017] | -0.018 [-0.024, -0.013] | -0.025 [-0.030, -0.021] | -0.022 [-0.025, -0.019] |
