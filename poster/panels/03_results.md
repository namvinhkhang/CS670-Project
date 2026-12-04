## 3 · Results, 64 test movies

![](../figures/p3_results.png)

- **Beats the VLM 4B:** +0.023 [+0.017, +0.029]; ensemble +0.034.
- **One keyframe:** MLP DINOv3+CLIP 0.767, VLM 4B 0.020 lower; three keyframes add 0.008 to 0.015 to every scorer.
- **DINOv3 over DINO:** +0.021 to +0.026 for each pair scorer.
- **Search:** a same-scene shot ranks first for 76% of queries (random 4%).

<!-- sources: results/task14/v3/task14.md (kf3: diff dinov3_clip_fb minus vlm4b +0.023 [+0.017, +0.029], ens3 +0.034 [+0.029, +0.039]; kf_one_three +0.008 to +0.015; v3v1 +0.022 cosine, +0.026 MLP _fb, +0.021 MLP +CLIP _fb; vlm4b img_1 +0.020 [+0.014, +0.026]); results/task14/v3/eval/eval_after_v3.md (MLP DINOv3+CLIP 0.767); results/task14/v3/retrieval_v3.md (mlp_dinov3_clip_fb hit@1 0.760, random 0.037) -->
