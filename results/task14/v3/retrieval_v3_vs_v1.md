# Retrieval: paired differences between two runs

a = `results/task14/v3/retrieval_v3.csv`, b = `results/retrieval.csv`, 6400 identical anchors on 64 test movies. Per-anchor difference, mean over anchors, 95% CI from 1000 resamples of the movies.

| difference | mAP | hit@1 | hit@5 | hit@10 |
|---|---|---|---|---|
| cos_dinov3 (a) - cos_dino (b) | +0.043 [+0.038, +0.050] | +0.020 [+0.012, +0.029] | +0.020 [+0.013, +0.027] | +0.016 [+0.010, +0.022] |
| mlp_dinov3_fb (a) - mlp_dino_fb (b) | +0.045 [+0.039, +0.050] | +0.021 [+0.011, +0.030] | +0.015 [+0.008, +0.022] | +0.014 [+0.007, +0.020] |
| mlp_dinov3_clip_fb (a) - mlp_dino_clip_fb (b) | +0.033 [+0.029, +0.037] | +0.012 [+0.003, +0.021] | +0.010 [+0.005, +0.015] | +0.012 [+0.006, +0.017] |
| mlp_clip_fb (a) - mlp_clip_fb (b) | -0.000 [-0.000, -0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |
