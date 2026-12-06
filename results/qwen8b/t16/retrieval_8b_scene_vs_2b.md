# Retrieval: paired differences between two runs

a = `results/qwen8b/t16/retrieval_8b_scene.csv`, b = `results/retrieval_scene.csv`, 5201 identical anchors on 64 test movies. Per-anchor difference, mean over anchors, 95% CI from 1000 resamples of the movies.

| difference | mAP | hit@1 | hit@5 | hit@10 |
|---|---|---|---|---|
| mlp_qwen8b_fb (a) - mlp_qwen_fb (b) | +0.033 [+0.028, +0.037] | +0.038 [+0.027, +0.048] | +0.031 [+0.020, +0.043] | +0.031 [+0.021, +0.041] |
| cos_qwen8b (a) - cos_qwen (b) | +0.034 [+0.029, +0.039] | +0.035 [+0.025, +0.045] | +0.031 [+0.023, +0.039] | +0.034 [+0.026, +0.042] |
| cos_clip (a) - cos_clip (b) | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |
