# Task 16: Qwen3-VL-Embedding-8B person blackout with area-matched control (test)

33,268 test main pairs, 64 movies, 5-seed mean logits, drops are variant minus original on the same pairs, 95% CIs resample the test movies (1,000 resamples). Person boxes come from torchvision Faster R-CNN (COCO, score >= 0.5, run at 480 px on `img_1`). `pre_*`: the model trained on original frames, scored on altered frames. `re_*`: a model retrained (same frozen setting) on altered frames. Modes: `person` all detected people black; `largest` only the largest person black; `keep` only the people kept, the background black; `*_shift` is the area-matched control of the mode before it: the same mask moved by a random wrap-around offset (it can still land on people). Frames without a detected person are identical in all conditions.

On the 64 test movies, 33021 of 37430 shots (88.2%) have at least one detected person at score >= 0.5. On those shots the fraction of the frame that is black (removed) is, per mode, person: mean 55.9%, median 58.0%, 90th percentile 91.1%; person_shift: mean 55.9%, median 58.0%, 90th percentile 91.1%. (`random` boxes can overlap each other, so their union is smaller than the person boxes; the `_shift` controls move the same mask and keep the area exactly. For `keep*` modes the black part is the background.)

## Pretrained model on altered frames: balanced accuracy drop, all test pairs

| model | original bal | pre_person | pre_person_shift |
|---|---|---|---|
| Qwen 8B plain | 0.754 | -0.078 [-0.086, -0.071] | -0.072 [-0.079, -0.065] |
| Qwen 8B fallback (_fb) | 0.762 | -0.085 [-0.093, -0.076] | -0.075 [-0.082, -0.068] |

Only the `person` and `person_shift` masks were run for the 8B (no `largest`, `keep` or random control), as for the 2B. The pretrained 8B loses more balanced accuracy than the pretrained 2B when frames are altered: `_fb` -0.085 [-0.093, -0.076] for people and -0.075 [-0.082, -0.068] for the moved mask (2B: -0.070 and -0.060, `results/blackout_q.md`), plain -0.078 and -0.072 (2B -0.061 and -0.057).

## Pretrained model on altered frames: ROC-AUC drop, all test pairs

| model | original auc | pre_person | pre_person_shift |
|---|---|---|---|
| Qwen 8B plain | 0.834 | -0.094 [-0.103, -0.085] | -0.087 [-0.095, -0.080] |
| Qwen 8B fallback (_fb) | 0.842 | -0.096 [-0.105, -0.087] | -0.087 [-0.094, -0.080] |

## Model retrained on altered frames: balanced accuracy drop, all test pairs

| model | original bal | re_person | re_person_shift |
|---|---|---|---|
| Qwen 8B plain | 0.754 | -0.045 [-0.052, -0.037] | -0.056 [-0.062, -0.050] |
| Qwen 8B fallback (_fb) | 0.762 | -0.049 [-0.056, -0.042] | -0.056 [-0.062, -0.049] |

## Model retrained on altered frames: ROC-AUC drop, all test pairs

| model | original auc | re_person | re_person_shift |
|---|---|---|---|
| Qwen 8B plain | 0.834 | -0.051 [-0.058, -0.044] | -0.062 [-0.068, -0.057] |
| Qwen 8B fallback (_fb) | 0.842 | -0.050 [-0.057, -0.044] | -0.059 [-0.065, -0.054] |

After retraining, removing the people costs less than moving the same mask elsewhere, as for the 2B and DINOv3. ROC-AUC drop, person against person_shift: plain -0.051 [-0.058, -0.044] against -0.062 [-0.068, -0.057], fallback -0.050 [-0.057, -0.044] against -0.059 [-0.065, -0.054].

## Mode minus its control (positive = the mode scores higher than its control), all test pairs, ROC-AUC

| model | original auc | pre_person_minus_person_shift | re_person_minus_person_shift |
|---|---|---|---|
| Qwen 8B plain | 0.834 | -0.007 [-0.012, -0.003] | +0.012 [+0.006, +0.017] |
| Qwen 8B fallback (_fb) | 0.842 | -0.009 [-0.015, -0.004] | +0.009 [+0.004, +0.015] |

Person minus person_shift after retraining is +0.012 [+0.006, +0.017] AUC (plain) and +0.009 [+0.004, +0.015] (fallback), balanced accuracy +0.011 [+0.005, +0.016] and +0.006 [+0.001, +0.013]: the region of people carries less same-scene signal than an equal-area region elsewhere. The 2B gave +0.015 [+0.010, +0.019] and +0.011 [+0.006, +0.015] AUC, so the 8B effect is slightly smaller with overlapping CIs, at the size of DINOv3 (+0.011 and +0.008, `results/task14/v3/blackout_v3.md`). Without retraining the moved mask costs slightly less than the people mask (-0.007 [-0.012, -0.003] plain, -0.009 [-0.015, -0.004] fallback), the sign the 2B showed for the fallback model only.
2 contrasts per setting are read without correction; the moved mask can land on other people, which makes the control conservative.

## Mode minus its control, all test pairs, balanced accuracy

| model | original bal | pre_person_minus_person_shift | re_person_minus_person_shift |
|---|---|---|---|
| Qwen 8B plain | 0.754 | -0.007 [-0.012, -0.002] | +0.011 [+0.005, +0.016] |
| Qwen 8B fallback (_fb) | 0.762 | -0.010 [-0.016, -0.004] | +0.006 [+0.001, +0.013] |

## Sanity: pairs where no frame was altered

1,049 test pairs have no detected person in either shot, so their features are identical in every condition. The largest absolute AUC change of a pretrained model on them is 0.0004 (0 for deterministic extractors such as DINO and CLIP, small but nonzero for Qwen bf16 embeddings). Retrained models differ there only by retraining noise: ROC-AUC change -0.008 to -0.000.

The 8B bf16 embeddings are not bit-identical for unaltered shots either (batch composition), so `eval_blackout.py` ran with `--tol 0.5`, as for the 2B; its assert on the 1,049 unaltered test pairs passed, and the AUC effect there is below 0.001, far under the drops above.
