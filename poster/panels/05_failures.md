## 5 · Where it fails

![](../figures/p5_failure_curves.png)

![](../figures/p6_failure_examples.png)

- Hardest negative: the next scene, 0.724 against 0.779 for distant ones (MLP Qwen-Emb).
- Recall drops with shot distance and color change; wide vs. close-up is hardest.
- **Labels cap it:** two people score 0.75 and 0.81, models 0.71 to 0.76 (same 75 pairs, a tie).

<!-- sources: results/eval_vlm4b_test.csv (qwen_fb neighbor 0.7237, far 0.7792; gap and sim slices in the figure); results/eval_det_slices.md (wide+close lowest cell for every model); results/human_check/scores_vlm4b.md (both_answered_all: a 0.747, b 0.813, models 0.707 to 0.760). Figure p7_humans.png shows the human numbers (backup, not on the poster). -->
