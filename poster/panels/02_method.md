## 2 · Method and hypothesis

**Hypothesis:** a frame's setting (place, light, set) marks its scene.

![](../figures/p2_pipeline.png)

- Each keyframe: frozen DINOv3, CLIP or Qwen 8B encoder.
- Symmetric pair features: product (which dimensions agree) and absolute difference (how far they differ).
- An MLP gives P(same scene).
- Frozen encoders save compute; fresh pairs and noise curb overfitting.
- Settings tuned once on validation, then frozen for every encoder.
- Baselines: random, cosine, HSV histogram, zero-shot VLM.

<!-- sources: scripts/models/train_pair_mlp.py (hidden 256, dropout 0.5, --fresh-pairs --noise 0.5); scripts/models/vlm_baseline.py; results/qwen8b/decision.txt (8B _fb 0.8440, 2B _fb 0.8292) -->
