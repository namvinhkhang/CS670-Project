## 6 · Failure cases and limitations

### Failure cases

![](../figures/p5_failure_curves.png)

![](../figures/p6_failure_examples.png)

- **Next scene:** DINOv3+CLIP 0.736, 8B 0.729.
- **Shot distance:** recall falls from 0.814 to 0.600; wide against close-up is the hardest framing (0.739).
- **Color change:** recall falls from 0.965 to 0.516.

![](../figures/p7_humans.png)

### Limitations

- At most three 240p keyframes per shot, no temporal context.
- Ambiguous labeled pairs: on 75 pairs both people answered, people and models tie, and where both people contradict the label, MLP DINOv3+CLIP agrees with it on only 1 of 12.
- One dataset; more movies still help (+0.005 to +0.008 AUC per doubling).

<!-- sources (MLP DINOv3+CLIP _fb unless noted, one keyframe; Qwen 8B neighbor 0.729, far 0.795 from results/qwen8b/slices_8b.md): results/task14/v3/eval/eval_after_v3.md (neighbor 0.736, far 0.798; gap_1-2 0.814, gap_21+ 0.600; sim_ge0.7 0.965, sim_lt0.3 0.516); results/task14/v3/task14.md story (same-story minus different-story neighbor -0.052); results/task14/v3/eval/eval_det_slices_v3.md (wide+close 0.739, lowest cell); figure p7_humans: results/qwen8b/human_check_8b.md (both_answered_all: a 0.747, b 0.813, qwen8b_fb 0.720, vlm4b 0.733; the 2B scored 0.760 and is not drawn) and DINOv3+CLIP 56/75 = 0.747 computed by make_poster_figures from preds and the val cutoff; results/task14/v3/task13/further_c2.md (agree, both wrong: DINOv3+CLIP agrees with the label on 1/12) -->
<!-- sources: results/task14/v3/task14_readings.md lcurve (+0.005 to +0.007 test AUC per doubling, DINOv3 families; Qwen 8B +0.0065 and +0.0079, results/qwen8b/t16/learning_curve_8b.csv) -->
