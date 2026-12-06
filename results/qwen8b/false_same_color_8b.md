# Color lure of the errors, all models (test, main pairs)

Histogram similarity cutoff 0.414 (max balanced accuracy on all val main pairs). Each model: 5-seed mean logit where it has seeds, cutoff = max balanced accuracy on its val pairs. AUC = chance that an error has higher color similarity than a correct call of the same label and tier (0.5 = no color difference; below 0.5 = errors have LOWER color similarity), 95% CI from 1,000 movie resamples (same resamples for every model). `hist right` = share of the model's errors the histogram baseline calls correctly. `rho` = Spearman of model score with color similarity on test negatives. Place covers 18 test movies, so compare it only with itself. Full numbers: `false_same_color.csv`.

## false same, neighbor

| model | movies | pairs | errors | median sim, errors | median sim, correct | AUC color, errors vs correct | hist right | rho |
|---|---|---|---|---|---|---|---|---|
| qwen8b | 64 | 8308 | 2406 | 0.418 | 0.313 | 0.663 [0.647, 0.679] | 0.490 | 0.282 |
| qwen8b_fb | 64 | 8308 | 2536 | 0.423 | 0.309 | 0.671 [0.654, 0.688] | 0.482 | 0.285 |
| qwen8b_fbc | 64 | 8308 | 2409 | 0.415 | 0.313 | 0.652 [0.634, 0.669] | 0.497 | 0.251 |
| qwen8b_cos | 64 | 8308 | 2409 | 0.424 | 0.309 | 0.672 [0.654, 0.690] | 0.477 | 0.296 |
| qwen_fb | 64 | 8308 | 2481 | 0.411 | 0.313 | 0.645 [0.627, 0.665] | 0.507 | 0.233 |
| dinov3_clip_fb | 64 | 8308 | 2432 | 0.431 | 0.307 | 0.686 [0.668, 0.704] | 0.461 | 0.279 |
| vlm4b | 64 | 8308 | 1869 | 0.438 | 0.318 | 0.675 [0.657, 0.696] | 0.449 | 0.242 |

## false same, far

| model | movies | pairs | errors | median sim, errors | median sim, correct | AUC color, errors vs correct | hist right | rho |
|---|---|---|---|---|---|---|---|---|
| qwen8b | 64 | 8326 | 1447 | 0.375 | 0.280 | 0.639 [0.623, 0.656] | 0.585 | 0.282 |
| qwen8b_fb | 64 | 8326 | 1443 | 0.382 | 0.278 | 0.652 [0.630, 0.673] | 0.567 | 0.285 |
| qwen8b_fbc | 64 | 8326 | 1244 | 0.376 | 0.282 | 0.636 [0.619, 0.654] | 0.588 | 0.251 |
| qwen8b_cos | 64 | 8326 | 1756 | 0.367 | 0.277 | 0.632 [0.615, 0.651] | 0.595 | 0.296 |
| qwen_fb | 64 | 8326 | 1561 | 0.352 | 0.281 | 0.606 [0.585, 0.629] | 0.631 | 0.233 |
| dinov3_clip_fb | 64 | 8326 | 1398 | 0.380 | 0.278 | 0.644 [0.623, 0.665] | 0.586 | 0.279 |
| vlm4b | 64 | 8326 | 954 | 0.376 | 0.286 | 0.626 [0.599, 0.654] | 0.586 | 0.242 |

## missed same, same_scene

| model | movies | pairs | errors | median sim, errors | median sim, correct | AUC color, errors vs correct | hist right | rho |
|---|---|---|---|---|---|---|---|---|
| qwen8b | 64 | 16634 | 4316 | 0.389 | 0.535 | 0.282 [0.269, 0.295] | 0.444 | 0.282 |
| qwen8b_fb | 64 | 16634 | 3935 | 0.381 | 0.533 | 0.275 [0.262, 0.288] | 0.426 | 0.285 |
| qwen8b_fbc | 64 | 16634 | 4037 | 0.382 | 0.532 | 0.283 [0.269, 0.297] | 0.435 | 0.251 |
| qwen8b_cos | 64 | 16634 | 5684 | 0.391 | 0.551 | 0.257 [0.245, 0.269] | 0.447 | 0.296 |
| qwen_fb | 64 | 16634 | 4226 | 0.396 | 0.530 | 0.301 [0.285, 0.317] | 0.463 | 0.233 |
| dinov3_clip_fb | 64 | 16634 | 3928 | 0.374 | 0.533 | 0.264 [0.253, 0.277] | 0.409 | 0.279 |
| vlm4b | 64 | 16634 | 5605 | 0.400 | 0.546 | 0.277 [0.265, 0.289] | 0.465 | 0.242 |

## Readings (task 16, by hand from the tables above)

- Every false-same CI is above 0.5, as for the 2B and the other scorers: the 8B `_fb` neighbor 0.671 [0.654, 0.688], far 0.652 [0.630, 0.673] (2B `_fb`: 0.645 [0.627, 0.665] and 0.606 [0.585, 0.629]).
- The 8B's higher AUC goes with a higher score-color correlation (rho 0.285 against 0.233 for the 2B `_fb`), so, as in the 2B analysis, the AUC alone does not say the 8B is more color-driven.
- The histogram baseline calls 0.482 of the 8B `_fb` neighbor errors correctly (2B `_fb` 0.507, DINOv3+CLIP `_fb` 0.461, VLM 4B 0.449) and 0.567 of the far errors (0.631, 0.586, 0.586): the 8B's errors are not more color-explained than the other scorers'.
- Centering (`qwen8b_fbc`) lowers the lure slightly (neighbor AUC 0.652 [0.634, 0.669], rho 0.251), the plain 8B and 8B cosine sit at 0.663 and 0.672.
- Missed-same errors sit at lower color similarity for every model (8B `_fb` AUC 0.275 [0.262, 0.288]): the 8B misses same-scene pairs that differ in color.
- No rater split of the 8B errors: that waits for the rating sheet (`results/error_analysis_8b/recheck/`).
