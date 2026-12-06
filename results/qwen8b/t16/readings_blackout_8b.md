## pre
Only the `person` and `person_shift` masks were run for the 8B (no `largest`, `keep` or random control), as for the 2B. The pretrained 8B loses more balanced accuracy than the pretrained 2B when frames are altered: `_fb` -0.085 [-0.093, -0.076] for people and -0.075 [-0.082, -0.068] for the moved mask (2B: -0.070 and -0.060, `results/blackout_q.md`), plain -0.078 and -0.072 (2B -0.061 and -0.057).

## re_auc
After retraining, removing the people costs less than moving the same mask elsewhere, as for the 2B and DINOv3. ROC-AUC drop, person against person_shift: plain -0.051 [-0.058, -0.044] against -0.062 [-0.068, -0.057], fallback -0.050 [-0.057, -0.044] against -0.059 [-0.065, -0.054].

## specific
Person minus person_shift after retraining is +0.012 [+0.006, +0.017] AUC (plain) and +0.009 [+0.004, +0.015] (fallback), balanced accuracy +0.011 [+0.005, +0.016] and +0.006 [+0.001, +0.013]: the region of people carries less same-scene signal than an equal-area region elsewhere. The 2B gave +0.015 [+0.010, +0.019] and +0.011 [+0.006, +0.015] AUC, so the 8B effect is slightly smaller with overlapping CIs, at the size of DINOv3 (+0.011 and +0.008, `results/task14/v3/blackout_v3.md`). Without retraining the moved mask costs slightly less than the people mask (-0.007 [-0.012, -0.003] plain, -0.009 [-0.015, -0.004] fallback), the sign the 2B showed for the fallback model only.
2 contrasts per setting are read without correction; the moved mask can land on other people, which makes the control conservative.

## sanity
The 8B bf16 embeddings are not bit-identical for unaltered shots either (batch composition), so `eval_blackout.py` ran with `--tol 0.5`, as for the 2B; its assert on the 1,049 unaltered test pairs passed, and the AUC effect there is below 0.001, far under the drops above.
