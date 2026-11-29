# Task 8 follow-up: Qwen3-VL-Embedding person blackout with area-matched control (test)

33,268 test main pairs, 64 movies, 5-seed mean logits, drops are variant minus original on the same pairs, 95% CIs resample the test movies (1,000 resamples). Person boxes come from torchvision Faster R-CNN (COCO, score >= 0.5, run at 480 px on `img_1`). `pre_*`: the model trained on original frames, scored on altered frames. `re_*`: a model retrained (same frozen setting) on altered frames. Modes: `person` all detected people black; `largest` only the largest person black; `keep` only the people kept, the background black; `*_shift` is the area-matched control of the mode before it: the same mask moved by a random wrap-around offset (it can still land on people). Frames without a detected person are identical in all conditions.

On the 64 test movies, 33021 of 37430 shots (88.2%) have at least one detected person at score >= 0.5. On those shots the fraction of the frame that is black (removed) is, per mode, person: mean 55.9%, median 58.0%, 90th percentile 91.1%; person_shift: mean 55.9%, median 58.0%, 90th percentile 91.1%. (`random` boxes can overlap each other, so their union is smaller than the person boxes; the `_shift` controls move the same mask and keep the area exactly. For `keep*` modes the black part is the background.)

## Pretrained model on altered frames: balanced accuracy drop, all test pairs

| model | original bal | pre_person | pre_person_shift |
|---|---|---|---|
| Qwen emb. plain | 0.734 | -0.061 [-0.069, -0.052] | -0.057 [-0.064, -0.050] |
| Qwen emb. fallback (_fb) | 0.751 | -0.070 [-0.079, -0.062] | -0.060 [-0.067, -0.053] |

## Pretrained model on altered frames: ROC-AUC drop, all test pairs

| model | original auc | pre_person | pre_person_shift |
|---|---|---|---|
| Qwen emb. plain | 0.812 | -0.071 [-0.080, -0.062] | -0.069 [-0.076, -0.062] |
| Qwen emb. fallback (_fb) | 0.828 | -0.076 [-0.085, -0.067] | -0.069 [-0.076, -0.063] |

## Model retrained on altered frames: balanced accuracy drop, all test pairs

| model | original bal | re_person | re_person_shift |
|---|---|---|---|
| Qwen emb. plain | 0.734 | -0.031 [-0.038, -0.024] | -0.041 [-0.047, -0.035] |
| Qwen emb. fallback (_fb) | 0.751 | -0.040 [-0.047, -0.033] | -0.046 [-0.052, -0.040] |

## Model retrained on altered frames: ROC-AUC drop, all test pairs

| model | original auc | re_person | re_person_shift |
|---|---|---|---|
| Qwen emb. plain | 0.812 | -0.032 [-0.039, -0.025] | -0.047 [-0.053, -0.041] |
| Qwen emb. fallback (_fb) | 0.828 | -0.037 [-0.044, -0.030] | -0.048 [-0.054, -0.043] |

Qwen follows the DINO pattern after retraining: removing the people costs less than moving the same mask elsewhere. ROC-AUC drop, person against person_shift: plain -0.032 [-0.039, -0.025] against -0.047 [-0.053, -0.041], fallback -0.037 [-0.044, -0.030] against -0.048 [-0.054, -0.043].

## Mode minus its control (positive = the mode scores higher than its control), all test pairs, ROC-AUC

| model | original auc | pre_person_minus_person_shift | re_person_minus_person_shift |
|---|---|---|---|
| Qwen emb. plain | 0.812 | -0.002 [-0.007, +0.002] | +0.015 [+0.010, +0.019] |
| Qwen emb. fallback (_fb) | 0.828 | -0.007 [-0.012, -0.002] | +0.011 [+0.006, +0.015] |

Person minus person_shift after retraining is +0.015 [+0.010, +0.019] AUC (plain) and +0.011 [+0.006, +0.015] (fallback), so the region of people carries less same-scene signal than an equal-area region elsewhere, as for DINO and DINO+CLIP and unlike CLIP. Without retraining the two masks cost the same within the noise (plain -0.002 [-0.007, +0.002]) or the moved mask costs slightly less (fallback -0.007 [-0.012, -0.002]).
Only the `person` mask was run for Qwen (no `largest` or `keep`), and 2 contrasts per setting are read without correction.

## Mode minus its control, all test pairs, balanced accuracy

| model | original bal | pre_person_minus_person_shift | re_person_minus_person_shift |
|---|---|---|---|
| Qwen emb. plain | 0.734 | -0.004 [-0.009, +0.002] | +0.009 [+0.004, +0.015] |
| Qwen emb. fallback (_fb) | 0.751 | -0.010 [-0.016, -0.004] | +0.006 [+0.001, +0.012] |

## Sanity: pairs where no frame was altered

1,049 test pairs have no detected person in either shot, so their features are identical in every condition. The largest absolute AUC change of a pretrained model on them is 0.0007 (0 for deterministic extractors such as DINO and CLIP, small but nonzero for Qwen bf16 embeddings). Retrained models differ there only by retraining noise: ROC-AUC change -0.006 to +0.008.

Qwen embeddings are not bit-identical for unaltered shots: bf16 output moves with batch composition. Cosine between the original and the person-run feature of the same shot, on shots without a detected person (60 movies, 1,455 shots): mean 0.9993, minimum 0.9952. Shots with a person sit at a mean of 0.53. On the 1,049 unaltered test pairs the pretrained score moves by at most 0.30 logits (mean 0.04, logit sd about 1.9). That is why `eval_blackout.py` was run with `--tol 0.5` for Qwen (DINO and CLIP pass at 1e-3). The AUC effect is below 0.001, far under the drops above.
