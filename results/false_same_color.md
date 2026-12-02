# Color lure of the errors, all models (test, main pairs)

Histogram similarity cutoff 0.414 (max balanced accuracy on all val main pairs). Each model: 5-seed mean logit where it has seeds, cutoff = max balanced accuracy on its val pairs. AUC = chance that an error has higher color similarity than a correct call of the same label and tier (0.5 = no color difference; below 0.5 = errors have LOWER color similarity), 95% CI from 1,000 movie resamples (same resamples for every model). `hist right` = share of the model's errors the histogram baseline calls correctly. `rho` = Spearman of model score with color similarity on test negatives. Place covers 18 test movies, so compare it only with itself. Full numbers: `false_same_color.csv`.

## Readings

- Read with the caveat at the end: every model's score correlates with color (rho 0.198 to 0.410), and false-same errors are by definition the negatives it scored highest, so AUCs above 0.5 are expected and are not a separate finding. Measured: neighbor AUC 0.623 (clip_fbc) to 0.717 (dino_fb), far 0.580 (qwen) to 0.696 (dino_fb); missed-same errors 0.222 (dino_cos) to 0.329 (clip_fbc), the mirror image.
- The AUC is highest for DINO features and lowest for CLIP and Qwen. Neighbor: dino_fb 0.717, dino_cos 0.714, dino 0.704 against clip 0.632, qwen 0.641, qwen_fb 0.645. That order is the order of rho (dino_cos 0.410, DINO MLPs 0.333 to 0.371, CLIP and Qwen 0.198 to 0.237), so it restates how much each score tracks color.
  The informative cell is the VLM, which breaks that order: its neighbor AUC 0.693 is at the DINO level (far 0.646) although its rho is only 0.267, so its false-same errors lean on color more than its overall score does.
- The histogram baseline gets 0.410 (dino_cos) to 0.531 (clip_fbc) of the neighbor false-same errors right, and 0.522 (dino_fb) to 0.657 (qwen) of the far ones. So roughly half the false-same errors of any model are pairs that color alone rejects. For CLIP and Qwen it is over half in both tiers, which means their errors are less color-driven than DINO's.
- Fallbacks and centering do not change the color lure: dino 0.704, dino_fb 0.717, dino_fbc 0.696 on neighbor, with overlapping CIs. The same holds for the other families. These are not paired tests.
- Caveat: model score and color similarity correlate (rho 0.198 to 0.410), so errors with higher color similarity are expected by construction, and the cross-model order follows rho. Neither is evidence of a color lure beyond that correlation; the VLM row and the `hist right` shares are. Place covers 18 test movies only.

## false same, neighbor

| model | movies | pairs | errors | median sim, errors | median sim, correct | AUC color, errors vs correct | hist right | rho |
|---|---|---|---|---|---|---|---|---|
| dino | 64 | 8308 | 2463 | 0.438 | 0.302 | 0.704 [0.687, 0.719] | 0.449 | 0.371 |
| dino_fb | 64 | 8308 | 2265 | 0.448 | 0.304 | 0.717 [0.700, 0.733] | 0.425 | 0.368 |
| dino_fbc | 64 | 8308 | 2345 | 0.435 | 0.306 | 0.696 [0.678, 0.713] | 0.455 | 0.333 |
| clip | 64 | 8308 | 2415 | 0.405 | 0.316 | 0.632 [0.617, 0.647] | 0.520 | 0.219 |
| clip_fb | 64 | 8308 | 2547 | 0.406 | 0.313 | 0.638 [0.620, 0.656] | 0.518 | 0.237 |
| clip_fbc | 64 | 8308 | 2590 | 0.399 | 0.316 | 0.623 [0.605, 0.639] | 0.531 | 0.198 |
| dino_clip | 64 | 8308 | 2607 | 0.431 | 0.302 | 0.693 [0.676, 0.710] | 0.464 | 0.354 |
| dino_clip_fb | 64 | 8308 | 2448 | 0.435 | 0.304 | 0.697 [0.678, 0.714] | 0.453 | 0.351 |
| dino_clip_fbc | 64 | 8308 | 2332 | 0.435 | 0.307 | 0.690 [0.673, 0.707] | 0.452 | 0.318 |
| qwen | 64 | 8308 | 2925 | 0.405 | 0.309 | 0.641 [0.624, 0.660] | 0.523 | 0.223 |
| qwen_fb | 64 | 8308 | 2481 | 0.411 | 0.313 | 0.645 [0.627, 0.665] | 0.507 | 0.233 |
| qwen_fbc | 64 | 8308 | 2506 | 0.403 | 0.316 | 0.627 [0.609, 0.644] | 0.525 | 0.211 |
| place | 18 | 2178 | 632 | 0.427 | 0.306 | 0.696 [0.662, 0.733] | 0.478 | 0.347 |
| place_fb | 18 | 2178 | 894 | 0.405 | 0.294 | 0.674 [0.641, 0.706] | 0.528 | 0.332 |
| place_fbc | 18 | 2178 | 613 | 0.434 | 0.305 | 0.712 [0.679, 0.739] | 0.457 | 0.351 |
| dino_cos | 64 | 8308 | 1832 | 0.452 | 0.311 | 0.714 [0.699, 0.731] | 0.410 | 0.410 |
| vlm | 64 | 8308 | 2101 | 0.441 | 0.311 | 0.693 [0.675, 0.711] | 0.443 | 0.267 |

## false same, far

| model | movies | pairs | errors | median sim, errors | median sim, correct | AUC color, errors vs correct | hist right | rho |
|---|---|---|---|---|---|---|---|---|
| dino | 64 | 8326 | 1605 | 0.391 | 0.274 | 0.677 [0.658, 0.695] | 0.559 | 0.371 |
| dino_fb | 64 | 8326 | 1394 | 0.406 | 0.274 | 0.696 [0.679, 0.712] | 0.522 | 0.368 |
| dino_fbc | 64 | 8326 | 1374 | 0.394 | 0.276 | 0.675 [0.658, 0.692] | 0.549 | 0.333 |
| clip | 64 | 8326 | 1685 | 0.348 | 0.283 | 0.593 [0.574, 0.613] | 0.642 | 0.219 |
| clip_fb | 64 | 8326 | 1780 | 0.357 | 0.278 | 0.612 [0.595, 0.629] | 0.620 | 0.237 |
| clip_fbc | 64 | 8326 | 1645 | 0.351 | 0.283 | 0.596 [0.581, 0.612] | 0.632 | 0.198 |
| dino_clip | 64 | 8326 | 1614 | 0.391 | 0.273 | 0.677 [0.660, 0.694] | 0.558 | 0.354 |
| dino_clip_fb | 64 | 8326 | 1476 | 0.399 | 0.274 | 0.683 [0.665, 0.699] | 0.535 | 0.351 |
| dino_clip_fbc | 64 | 8326 | 1273 | 0.394 | 0.277 | 0.671 [0.652, 0.691] | 0.544 | 0.318 |
| qwen | 64 | 8326 | 1985 | 0.339 | 0.282 | 0.580 [0.562, 0.600] | 0.657 | 0.223 |
| qwen_fb | 64 | 8326 | 1561 | 0.352 | 0.281 | 0.606 [0.585, 0.629] | 0.631 | 0.233 |
| qwen_fbc | 64 | 8326 | 1481 | 0.354 | 0.283 | 0.601 [0.587, 0.618] | 0.626 | 0.211 |
| place | 18 | 2091 | 399 | 0.357 | 0.269 | 0.649 [0.605, 0.688] | 0.604 | 0.347 |
| place_fb | 18 | 2091 | 602 | 0.350 | 0.259 | 0.651 [0.611, 0.691] | 0.641 | 0.332 |
| place_fbc | 18 | 2091 | 339 | 0.391 | 0.269 | 0.666 [0.618, 0.710] | 0.569 | 0.351 |
| dino_cos | 64 | 8326 | 1383 | 0.399 | 0.274 | 0.695 [0.673, 0.718] | 0.534 | 0.410 |
| vlm | 64 | 8326 | 1141 | 0.383 | 0.283 | 0.646 [0.623, 0.670] | 0.571 | 0.267 |

## missed same, same_scene

| model | movies | pairs | errors | median sim, errors | median sim, correct | AUC color, errors vs correct | hist right | rho |
|---|---|---|---|---|---|---|---|---|
| dino | 64 | 16634 | 5030 | 0.380 | 0.545 | 0.252 [0.240, 0.264] | 0.428 | 0.371 |
| dino_fb | 64 | 16634 | 5106 | 0.377 | 0.547 | 0.244 [0.232, 0.256] | 0.417 | 0.368 |
| dino_fbc | 64 | 16634 | 4845 | 0.376 | 0.544 | 0.249 [0.237, 0.262] | 0.417 | 0.333 |
| clip | 64 | 16634 | 6375 | 0.427 | 0.540 | 0.328 [0.313, 0.341] | 0.528 | 0.219 |
| clip_fb | 64 | 16634 | 5670 | 0.417 | 0.538 | 0.319 [0.305, 0.332] | 0.506 | 0.237 |
| clip_fbc | 64 | 16634 | 5539 | 0.423 | 0.535 | 0.329 [0.316, 0.342] | 0.518 | 0.198 |
| dino_clip | 64 | 16634 | 4611 | 0.379 | 0.540 | 0.259 [0.247, 0.272] | 0.424 | 0.354 |
| dino_clip_fb | 64 | 16634 | 4519 | 0.376 | 0.540 | 0.254 [0.242, 0.266] | 0.415 | 0.351 |
| dino_clip_fbc | 64 | 16634 | 4630 | 0.381 | 0.540 | 0.260 [0.248, 0.273] | 0.428 | 0.318 |
| qwen | 64 | 16634 | 3936 | 0.398 | 0.526 | 0.310 [0.293, 0.326] | 0.467 | 0.223 |
| qwen_fb | 64 | 16634 | 4226 | 0.396 | 0.530 | 0.301 [0.285, 0.317] | 0.463 | 0.233 |
| qwen_fbc | 64 | 16634 | 4227 | 0.400 | 0.528 | 0.309 [0.294, 0.326] | 0.471 | 0.211 |
| place | 18 | 4269 | 1503 | 0.371 | 0.516 | 0.273 [0.257, 0.288] | 0.404 | 0.347 |
| place_fb | 18 | 4269 | 1033 | 0.350 | 0.502 | 0.274 [0.254, 0.293] | 0.375 | 0.332 |
| place_fbc | 18 | 4269 | 1439 | 0.362 | 0.517 | 0.263 [0.240, 0.285] | 0.382 | 0.351 |
| dino_cos | 64 | 16634 | 7662 | 0.397 | 0.578 | 0.222 [0.212, 0.231] | 0.460 | 0.410 |
| vlm | 64 | 16634 | 5446 | 0.389 | 0.547 | 0.262 [0.248, 0.275] | 0.442 | 0.267 |

## Sampled false-same errors of `qwen_fb` in the blind recheck, by the rater's place answer

Descriptive, tiny cells.

| place | n | median_color_sim | histogram_also_says_same |
|---|---|---|---|
| diff_place | 20 | 0.310 | 6 |
| no_place | 3 | 0.153 | 0 |
| same_place | 4 | 0.629 | 4 |
