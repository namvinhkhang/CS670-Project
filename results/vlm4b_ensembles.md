# Ensembles with the 2B or the 4B VLM (test)

Test movies (64), all pairs of the main set. Cutoffs are fit on val only. Cells: value (±half-width of the 95% CI from resampling test movies 1000 times). MLP rows are the mean logit of 5 seeds. `*` on a difference means the CI excludes 0.

Both: logistic regression on VLM + Qwen `_fb` + DINO+CLIP `_fb`, fitted and cut on the val pairs that VLM scored (2B: 4,443, 4B: 4,000; `further_c1.py [--vlm vlm4b] --preds-dir results`).

## Overall and negative tier, balanced accuracy

Positives against all negatives, against neighbor-scene negatives, against far negatives, and the reference other-movie negatives (the VLM was not scored on those).

| model | all (n=33268) | neighbor (n=24942) | far (n=24960) | other_movie (n=16634) |
|---|---|---|---|---|
| ensemble VLM 2B + both MLPs | 0.767 (±0.010) | 0.737 (±0.013) | 0.796 (±0.009) |  |
| ensemble VLM 4B + both MLPs | 0.771 (±0.010) | 0.742 (±0.012) | 0.801 (±0.009) |  |



## Overall and negative tier, ROC-AUC

Same pairs, threshold free.

| model | all (n=33268) | neighbor (n=24942) | far (n=24960) |
|---|---|---|---|
| ensemble VLM 2B + both MLPs | 0.849 (±0.010) | 0.814 (±0.014) | 0.884 (±0.008) |
| ensemble VLM 4B + both MLPs | 0.855 (±0.010) | 0.820 (±0.014) | 0.890 (±0.009) |



## Near-identical different-scene pairs removed, balanced accuracy

Column = histogram-similarity cutoff above which a different-scene pair counts as near-identical and is dropped. The whole sweep is shown, no cutoff is chosen.

| model | ni_0.60 (n=32388) | ni_0.65 (n=32815) | ni_0.70 (n=33069) | ni_0.75 (n=33185) | ni_0.80 (n=33241) | ni_0.85 (n=33259) | ni_0.90 (n=33265) | ni_0.95 (n=33268) |
|---|---|---|---|---|---|---|---|---|
| ensemble VLM 2B + both MLPs | 0.776 (±0.010) | 0.772 (±0.010) | 0.769 (±0.010) | 0.768 (±0.010) | 0.767 (±0.010) | 0.767 (±0.010) | 0.767 (±0.010) | 0.767 (±0.010) |
| ensemble VLM 4B + both MLPs | 0.781 (±0.010) | 0.777 (±0.010) | 0.774 (±0.010) | 0.773 (±0.010) | 0.772 (±0.010) | 0.772 (±0.010) | 0.772 (±0.010) | 0.771 (±0.010) |



## Same-scene pairs by shot gap inside the scene, recall

Share of same-scene pairs called same, by the number of shots between the two frames.

| model | gap_1-2 (n=7088) | gap_3-7 (n=5379) | gap_8-20 (n=3026) | gap_21+ (n=1141) |
|---|---|---|---|---|
| ensemble VLM 2B + both MLPs | 0.770 (±0.016) | 0.713 (±0.021) | 0.665 (±0.026) | 0.556 (±0.048) |
| ensemble VLM 4B + both MLPs | 0.762 (±0.016) | 0.707 (±0.022) | 0.659 (±0.026) | 0.562 (±0.044) |



## Same-scene pairs by scene length, recall

Share of same-scene pairs called same, by the number of shots in the scene.

| model | len_2-3 (n=1869) | len_4-9 (n=5437) | len_10-29 (n=6258) | len_30+ (n=3070) |
|---|---|---|---|---|
| ensemble VLM 2B + both MLPs | 0.767 (±0.029) | 0.741 (±0.019) | 0.718 (±0.020) | 0.647 (±0.033) |
| ensemble VLM 4B + both MLPs | 0.758 (±0.028) | 0.731 (±0.021) | 0.713 (±0.021) | 0.647 (±0.032) |



## Same-scene pairs by color-histogram similarity, recall

Share of same-scene pairs called same, by HSV similarity of the pair (the histogram row is circular).

| model | sim_lt0.3 (n=2871) | sim_0.3-0.5 (n=5544) | sim_0.5-0.7 (n=5978) | sim_ge0.7 (n=2241) |
|---|---|---|---|---|
| ensemble VLM 2B + both MLPs | 0.436 (±0.035) | 0.642 (±0.022) | 0.831 (±0.015) | 0.963 (±0.011) |
| ensemble VLM 4B + both MLPs | 0.432 (±0.034) | 0.634 (±0.025) | 0.824 (±0.017) | 0.961 (±0.012) |



## Shot scale of the two shots, balanced accuracy

Largest person box share of the frame on img_1, cut at terciles of the train shots. Only pairs with boxes on both shots (about 27%), `boxes_both` is the reference for that subset.

| model | boxes_both (n=9151) | scale_wide+wide (n=1050) | scale_wide+medium (n=1844) | scale_wide+close (n=1685) | scale_medium+medium (n=1168) | scale_medium+close (n=1982) | scale_close+close (n=1422) | scale_same (n=3640) | scale_diff (n=5511) |
|---|---|---|---|---|---|---|---|---|---|
| ensemble VLM 2B + both MLPs | 0.784 (±0.015) | 0.788 (±0.025) | 0.782 (±0.023) | 0.763 (±0.026) | 0.805 (±0.020) | 0.783 (±0.021) | 0.764 (±0.031) | 0.785 (±0.019) | 0.779 (±0.018) |
| ensemble VLM 4B + both MLPs | 0.789 (±0.016) | 0.785 (±0.025) | 0.792 (±0.022) | 0.764 (±0.031) | 0.810 (±0.022) | 0.793 (±0.023) | 0.765 (±0.031) | 0.786 (±0.019) | 0.786 (±0.019) |



## People in view (img_1 boxes), balanced accuracy

Number of person boxes per shot (3 means 3 or more), unordered pair of the two shots.

| model | people_1+1 (n=3306) | people_1+2 (n=2496) | people_1+3 (n=1383) | people_2+2 (n=764) | people_2+3 (n=785) | people_3+3 (n=417) |
|---|---|---|---|---|---|---|
| ensemble VLM 2B + both MLPs | 0.763 (±0.022) | 0.783 (±0.020) | 0.771 (±0.021) | 0.828 (±0.024) | 0.802 (±0.032) | 0.796 (±0.043) |
| ensemble VLM 4B + both MLPs | 0.762 (±0.022) | 0.795 (±0.021) | 0.774 (±0.023) | 0.834 (±0.026) | 0.807 (±0.030) | 0.804 (±0.042) |



## Paired differences

Difference in balanced accuracy and AUC on identical pairs, both models scored on the same resampled movies. Place is compared on its own 98-movie pairs.

| model minus reference | reference | all, bal | neighbor, bal | far, bal | all, AUC |
|---|---|---|---|---|---|
| ensemble VLM 4B + both MLPs | ensemble VLM 2B + both MLPs | +0.005 [+0.002, +0.008]* | +0.005 [+0.001, +0.008]* | +0.005 [+0.002, +0.009]* | +0.006 [+0.005, +0.007]* |

The ensemble with the 4B beats the one with the 2B by +0.005 [+0.002, +0.008] balanced accuracy and +0.006 [+0.005, +0.007] AUC on identical test pairs, on neighbor and far negatives alike.
