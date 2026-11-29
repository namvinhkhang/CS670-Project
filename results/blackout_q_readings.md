## re_auc
Qwen follows the DINO pattern after retraining: removing the people costs less than moving the same mask elsewhere. ROC-AUC drop, person against person_shift: plain -0.032 [-0.039, -0.025] against -0.047 [-0.053, -0.041], fallback -0.037 [-0.044, -0.030] against -0.048 [-0.054, -0.043].

## specific
Person minus person_shift after retraining is +0.015 [+0.010, +0.019] AUC (plain) and +0.011 [+0.006, +0.015] (fallback), so the region of people carries less same-scene signal than an equal-area region elsewhere, as for DINO and DINO+CLIP and unlike CLIP. Without retraining the two masks cost the same within the noise (plain -0.002 [-0.007, +0.002]) or the moved mask costs slightly less (fallback -0.007 [-0.012, -0.002]).
Only the `person` mask was run for Qwen (no `largest` or `keep`), and 2 contrasts per setting are read without correction.

## sanity
Qwen embeddings are not bit-identical for unaltered shots: bf16 output moves with batch composition. Cosine between the original and the person-run feature of the same shot, on shots without a detected person (60 movies, 1,455 shots): mean 0.9993, minimum 0.9952. Shots with a person sit at a mean of 0.53. On the 1,049 unaltered test pairs the pretrained score moves by at most 0.30 logits (mean 0.04, logit sd about 1.9). That is why `eval_blackout.py` was run with `--tol 0.5` for Qwen (DINO and CLIP pass at 1e-3). The AUC effect is below 0.001, far under the drops above.
