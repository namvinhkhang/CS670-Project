## 2 · Method

**Hypothesis:** one frame's setting (place, light, set) marks its scene.

![](../figures/p2_pipeline.png)

- Frozen DINOv3, CLIP or Qwen-Emb (2B, 8B) per keyframe.
- MLP trained with fresh pairs each epoch and feature noise.
- Encoder chosen on val: DINOv3 0.840 AUC, DINO 0.817.

<!-- sources: scripts/train_pair_mlp.py (hidden 256, dropout 0.5, --fresh-pairs --noise 0.5); scripts/vlm_baseline.py; results/task14/v3/task14_readings.md rule (val AUC DINOv3 _fb 0.840, DINO v1 _fb 0.817); results/qwen8b/decision.txt (8B _fb 0.8440, 2B _fb 0.8292) -->
