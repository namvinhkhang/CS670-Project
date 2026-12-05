## 3 · Results, 64 test movies

![](../figures/p3_results.png)

- **Two MLPs tie, both beat the VLM 4B:** DINOv3+CLIP +0.023, Qwen-Emb 8B +0.019; ensemble +0.036.
- **One keyframe:** 0.767 and 0.762 against 0.747 for the VLM 4B.
- **DINOv3 over DINO:** +0.021 to +0.026 for each pair scorer.
- **Search:** a same-scene shot ranks first for 76% of queries (random 4%).

<!-- sources: results/qwen8b/qwen8b.md (kf3: diff qwen8b_fb_kf3 minus vlm4b_kf3 +0.019 [+0.013, +0.025]; ens3_8b minus vlm4b +0.036; img_1 MLP Qwen 8B _fb 0.762, VLM 4B 0.747); results/task14/v3/task14.md (kf3: diff dinov3_clip_fb minus vlm4b +0.023 [+0.017, +0.029]; kf_one_three +0.008 to +0.015; v3v1 +0.022 cosine, +0.026 MLP _fb, +0.021 MLP +CLIP _fb; vlm4b img_1 +0.020 [+0.014, +0.026]); results/task14/v3/eval/eval_after_v3.md (MLP DINOv3+CLIP 0.767); results/task14/v3/retrieval_v3.md (mlp_dinov3_clip_fb hit@1 0.760, random 0.037) -->
