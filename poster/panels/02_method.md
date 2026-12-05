## 2 · Method

**Hypothesis:** one frame's setting (place, light, set) marks its scene.

![](../figures/p2_pipeline.png)

- Frozen DINOv3, CLIP or Qwen-Emb (2B, 8B) per keyframe.
- MLP trained with fresh pairs each epoch and feature noise.
- Settings tuned once on val, then frozen for every encoder.

<!-- sources: scripts/train_pair_mlp.py (hidden 256, dropout 0.5, --fresh-pairs --noise 0.5); scripts/vlm_baseline.py; results/qwen8b/decision.txt (8B _fb 0.8440, 2B _fb 0.8292) -->
