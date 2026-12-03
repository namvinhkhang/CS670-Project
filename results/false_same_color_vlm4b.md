# Color lure of the errors, all models (test, main pairs)

Histogram similarity cutoff 0.414 (max balanced accuracy on all val main pairs). Each model: 5-seed mean logit where it has seeds, cutoff = max balanced accuracy on its val pairs. AUC = chance that an error has higher color similarity than a correct call of the same label and tier (0.5 = no color difference; below 0.5 = errors have LOWER color similarity), 95% CI from 1,000 movie resamples (same resamples for every model). `hist right` = share of the model's errors the histogram baseline calls correctly. `rho` = Spearman of model score with color similarity on test negatives. Place covers 18 test movies, so compare it only with itself. Full numbers: `false_same_color.csv`.

## false same, neighbor

| model | movies | pairs | errors | median sim, errors | median sim, correct | AUC color, errors vs correct | hist right | rho |
|---|---|---|---|---|---|---|---|---|
| vlm | 64 | 8308 | 2101 | 0.441 | 0.311 | 0.693 [0.675, 0.711] | 0.443 | 0.267 |
| vlm4b | 64 | 8308 | 1869 | 0.438 | 0.318 | 0.675 [0.657, 0.696] | 0.449 | 0.242 |

## false same, far

| model | movies | pairs | errors | median sim, errors | median sim, correct | AUC color, errors vs correct | hist right | rho |
|---|---|---|---|---|---|---|---|---|
| vlm | 64 | 8326 | 1141 | 0.383 | 0.283 | 0.646 [0.623, 0.670] | 0.571 | 0.267 |
| vlm4b | 64 | 8326 | 954 | 0.376 | 0.286 | 0.626 [0.599, 0.654] | 0.586 | 0.242 |

## missed same, same_scene

| model | movies | pairs | errors | median sim, errors | median sim, correct | AUC color, errors vs correct | hist right | rho |
|---|---|---|---|---|---|---|---|---|
| vlm | 64 | 16634 | 5446 | 0.389 | 0.547 | 0.262 [0.248, 0.275] | 0.442 | 0.267 |
| vlm4b | 64 | 16634 | 5605 | 0.400 | 0.546 | 0.277 [0.265, 0.289] | 0.465 | 0.242 |
