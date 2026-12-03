## 2 · Method

**Hypothesis:** the setting in one frame (place, light, set) identifies the scene, with no time order.

![](../figures/p2_pipeline.png)

- Middle keyframe per shot; DINO, CLIP or Qwen-Emb, frozen.
- MLP trained with fresh pairs each epoch and feature noise.

<!-- sources: scripts/train_pair_mlp.py (hidden 256, dropout 0.5, --fresh-pairs --noise 0.5); scripts/vlm_baseline.py -->
