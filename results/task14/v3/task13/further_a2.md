# A2: which pair-feature channel does the MLP use? (val first, then test main pairs)

Planned in advance (tasks.md 13 A2). `product` = the MLP sees only f(a)*f(b), `diff` = only |f(a)-f(b)|, `both` = the standard model (both halves). Same frozen hyperparameters, standardization and 5 seeds; `_fb` = fresh pairs + noise 0.5, 100 epochs. Val AUC is what a choice would rest on; test columns are descriptive, differences on identical test pairs with 95% CIs from 1,000 movie resamples. For unit vectors the two halves carry related information (|a-b|^2 summed = 2 - 2 * sum of a*b), so a tie is possible by construction.

## Channels against both halves

| model, channels | val AUC (ensemble) | val AUC (seed mean) | test bal | test AUC | minus both, bal, all | minus both, bal, neighbor | minus both, bal, far | minus both, AUC, all |
|---|---|---|---|---|---|---|---|---|
| dino, both | 0.8282 | 0.8269 | 0.750 | 0.828 |  |  |  |  |
| dino, product | 0.8220 | 0.8195 | 0.744 | 0.821 | -0.005 [-0.009, -0.001] | -0.002 [-0.006, +0.002] | -0.008 [-0.013, -0.003] | -0.007 [-0.009, -0.005] |
| dino, diff | 0.8042 | 0.8022 | 0.731 | 0.804 | -0.019 [-0.022, -0.015] | -0.014 [-0.019, -0.009] | -0.024 [-0.028, -0.019] | -0.024 [-0.026, -0.021] |
| dino_fb, both | 0.8395 | 0.8364 | 0.763 | 0.840 |  |  |  |  |
| dino_fb, product | 0.8289 | 0.8268 | 0.754 | 0.829 | -0.009 [-0.012, -0.006] | -0.009 [-0.013, -0.005] | -0.008 [-0.013, -0.004] | -0.011 [-0.013, -0.009] |
| dino_fb, diff | 0.8140 | 0.8114 | 0.738 | 0.815 | -0.025 [-0.029, -0.021] | -0.023 [-0.027, -0.019] | -0.027 [-0.032, -0.022] | -0.025 [-0.029, -0.022] |
| dino_clip, both | 0.8333 | 0.8320 | 0.752 | 0.832 |  |  |  |  |
| dino_clip, product | 0.8281 | 0.8254 | 0.748 | 0.826 | -0.004 [-0.008, -0.000] | -0.004 [-0.008, +0.001] | -0.005 [-0.009, -0.000] | -0.006 [-0.008, -0.005] |
| dino_clip, diff | 0.8095 | 0.8081 | 0.735 | 0.811 | -0.017 [-0.021, -0.014] | -0.015 [-0.020, -0.010] | -0.019 [-0.024, -0.015] | -0.022 [-0.025, -0.019] |
| dino_clip_fb, both | 0.8463 | 0.8423 | 0.767 | 0.845 |  |  |  |  |
| dino_clip_fb, product | 0.8370 | 0.8345 | 0.755 | 0.835 | -0.012 [-0.015, -0.009] | -0.009 [-0.013, -0.005] | -0.014 [-0.018, -0.011] | -0.010 [-0.011, -0.008] |
| dino_clip_fb, diff | 0.8214 | 0.8177 | 0.744 | 0.823 | -0.023 [-0.027, -0.019] | -0.017 [-0.022, -0.013] | -0.028 [-0.033, -0.024] | -0.023 [-0.026, -0.020] |
| qwen, both | 0.8117 | 0.8100 | 0.734 | 0.812 |  |  |  |  |
| qwen, product | 0.8093 | 0.8072 | 0.733 | 0.808 | -0.001 [-0.005, +0.002] | -0.000 [-0.004, +0.004] | -0.002 [-0.007, +0.002] | -0.005 [-0.007, -0.002] |
| qwen, diff | 0.7785 | 0.7763 | 0.710 | 0.784 | -0.024 [-0.029, -0.019] | -0.017 [-0.023, -0.011] | -0.032 [-0.037, -0.026] | -0.028 [-0.032, -0.025] |
| qwen_fb, both | 0.8292 | 0.8243 | 0.751 | 0.828 |  |  |  |  |
| qwen_fb, product | 0.8233 | 0.8202 | 0.744 | 0.821 | -0.007 [-0.010, -0.004] | -0.009 [-0.012, -0.005] | -0.006 [-0.010, -0.002] | -0.007 [-0.009, -0.005] |
| qwen_fb, diff | 0.8003 | 0.7944 | 0.730 | 0.806 | -0.022 [-0.026, -0.017] | -0.018 [-0.024, -0.013] | -0.025 [-0.030, -0.021] | -0.022 [-0.025, -0.019] |
