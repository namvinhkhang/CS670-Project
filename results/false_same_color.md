# False same as a color lure (test, main pairs)

Model `results/preds_qwen_fb_?.csv` (5-seed mean logit), cutoff -0.077; histogram similarity cutoff 0.414; both max balanced accuracy on val. Spearman of model score with histogram similarity on test negatives: 0.233. AUC = chance that an error has higher color similarity than a correct call of the same label and tier (0.5 = no difference).

| group | n pairs | n errors | median color sim, errors | median color sim, correct | AUC color sim, errors vs correct | share of errors the histogram baseline gets right |
|---|---|---|---|---|---|---|
| false same, neighbor | 8308 | 2481 | 0.411 | 0.313 | 0.645 [0.627, 0.665] | 0.507 |
| false same, far | 8326 | 1561 | 0.352 | 0.281 | 0.606 [0.585, 0.629] | 0.631 |
| missed same, same_scene | 16634 | 4226 | 0.396 | 0.530 | 0.301 [0.285, 0.317] | 0.463 |

The 27 sampled false-same errors of the blind recheck, by the rater's place answer (descriptive, tiny cells):

| place | n | median_color_sim | histogram_also_says_same |
|---|---|---|---|
| diff_place | 20 | 0.310 | 6 |
| no_place | 3 | 0.153 | 0 |
| same_place | 4 | 0.629 | 4 |
