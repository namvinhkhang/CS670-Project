# Retrieval: paired differences between two runs

a = `results/qwen8b/t16/retrieval_8b.csv`, b = `results/task14/v3/retrieval_v3.csv`, 6400 identical anchors on 64 test movies. Per-anchor difference, mean over anchors, 95% CI from 1000 resamples of the movies.

| difference | mAP | hit@1 | hit@5 | hit@10 |
|---|---|---|---|---|
| mlp_qwen8b_fb (a) - mlp_qwen_fb (b) | +0.040 [+0.035, +0.045] | +0.041 [+0.032, +0.050] | +0.023 [+0.015, +0.031] | +0.015 [+0.009, +0.021] |
| cos_qwen8b (a) - cos_qwen (b) | +0.044 [+0.041, +0.048] | +0.040 [+0.032, +0.050] | +0.025 [+0.019, +0.032] | +0.022 [+0.016, +0.028] |
| mlp_dinov3_clip_fb (a) - mlp_dinov3_clip_fb (b) | -0.000 [-0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |
