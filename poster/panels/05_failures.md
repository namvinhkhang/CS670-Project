## 5 · Where it fails

![](../figures/p5_failure_curves.png)

![](../figures/p6_failure_examples.png)

- Next scene is the hardest negative (DINOv3+CLIP 0.736, 8B 0.729), harder in one story segment (−0.052).
- Recall falls from 0.814 to 0.600 with shot distance and from 0.965 to 0.516 with color change; wide vs. close-up is the hardest framing (0.739).
![](../figures/p7_humans.png)

- **Labels cap it:** on 75 pairs both people answered, people and models tie. Where both people contradict the label, MLP DINOv3+CLIP agrees with the label on only 1 of 12.

<!-- sources (MLP DINOv3+CLIP _fb unless noted, one keyframe; Qwen 8B neighbor 0.729, far 0.795 from results/qwen8b/slices_8b.md): results/task14/v3/eval/eval_after_v3.md (neighbor 0.736, far 0.798; gap_1-2 0.814, gap_21+ 0.600; sim_ge0.7 0.965, sim_lt0.3 0.516); results/task14/v3/task14.md story (same-story minus different-story neighbor -0.052); results/task14/v3/eval/eval_det_slices_v3.md (wide+close 0.739, lowest cell); figure p7_humans: results/qwen8b/human_check_8b.md (both_answered_all: a 0.747, b 0.813, qwen8b_fb 0.720, vlm4b 0.733; the 2B scored 0.760 and is not drawn) and DINOv3+CLIP 56/75 = 0.747 computed by make_poster_figures from preds and the val cutoff; results/task14/v3/task13/further_c2.md (agree, both wrong: DINOv3+CLIP agrees with the label on 1/12) -->
