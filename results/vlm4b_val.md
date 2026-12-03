# Qwen3-VL-4B against 2B, val pairs (the decision basis)

Val movies (64), the VLM val subsample (2B: 4,443 pairs, 4B: 4,000 of them). Diagnostic: each model's cutoff is fit on the evaluated val pairs themselves. Cells: value (±half-width of the 95% CI from resampling val movies 1000 times). Differences use only pairs both models scored (the identical 4,000). Decision rule fixed before any 4B result (NOTES): the 4B counts as better if its val AUC is higher by more than 0.005. `*` on a difference means the CI excludes 0.

## Overall and negative tier, balanced accuracy

Positives against all negatives, against neighbor-scene negatives, against far negatives, and the reference other-movie negatives (the VLM was not scored on those).

| model | all (n=4443) | neighbor (n=3338) | far (n=3327) | other_movie (n=2222) |
|---|---|---|---|---|
| zero-shot VLM 2B | 0.736 (±0.014) | 0.709 (±0.019) | 0.762 (±0.016) |  |
| zero-shot VLM 4B | 0.745 (±0.014) | 0.707 (±0.018) | 0.783 (±0.013) |  |



## Overall and negative tier, ROC-AUC

Same pairs, threshold free.

| model | all (n=4443) | neighbor (n=3338) | far (n=3327) |
|---|---|---|---|
| zero-shot VLM 2B | 0.809 (±0.015) | 0.773 (±0.019) | 0.845 (±0.016) |
| zero-shot VLM 4B | 0.826 (±0.014) | 0.781 (±0.019) | 0.872 (±0.015) |



## Near-identical different-scene pairs removed, balanced accuracy

Column = histogram-similarity cutoff above which a different-scene pair counts as near-identical and is dropped. The whole sweep is shown, no cutoff is chosen.

| model | ni_0.60 (n=4323) | ni_0.65 (n=4380) | ni_0.70 (n=4422) | ni_0.75 (n=4433) | ni_0.80 (n=4437) | ni_0.85 (n=4440) | ni_0.90 (n=4443) | ni_0.95 (n=4443) |
|---|---|---|---|---|---|---|---|---|
| zero-shot VLM 2B | 0.742 (±0.015) | 0.740 (±0.015) | 0.737 (±0.015) | 0.737 (±0.015) | 0.736 (±0.015) | 0.736 (±0.015) | 0.736 (±0.014) | 0.736 (±0.014) |
| zero-shot VLM 4B | 0.752 (±0.014) | 0.750 (±0.014) | 0.747 (±0.014) | 0.747 (±0.014) | 0.746 (±0.014) | 0.746 (±0.014) | 0.745 (±0.014) | 0.745 (±0.014) |



## Same-scene pairs by shot gap inside the scene, recall

Share of same-scene pairs called same, by the number of shots between the two frames.

| model | gap_1-2 (n=928) | gap_3-7 (n=715) | gap_8-20 (n=407) | gap_21+ (n=172) |
|---|---|---|---|---|
| zero-shot VLM 2B | 0.699 (±0.031) | 0.671 (±0.043) | 0.629 (±0.047) | 0.494 (±0.081) |
| zero-shot VLM 4B | 0.699 (±0.034) | 0.660 (±0.040) | 0.647 (±0.055) | 0.567 (±0.089) |



## Same-scene pairs by scene length, recall

Share of same-scene pairs called same, by the number of shots in the scene.

| model | len_2-3 (n=274) | len_4-9 (n=706) | len_10-29 (n=807) | len_30+ (n=435) |
|---|---|---|---|---|
| zero-shot VLM 2B | 0.650 (±0.065) | 0.677 (±0.037) | 0.677 (±0.041) | 0.616 (±0.059) |
| zero-shot VLM 4B | 0.627 (±0.067) | 0.676 (±0.040) | 0.674 (±0.039) | 0.664 (±0.055) |



## Same-scene pairs by color-histogram similarity, recall

Share of same-scene pairs called same, by HSV similarity of the pair (the histogram row is circular).

| model | sim_lt0.3 (n=350) | sim_0.3-0.5 (n=722) | sim_0.5-0.7 (n=823) | sim_ge0.7 (n=327) |
|---|---|---|---|---|
| zero-shot VLM 2B | 0.383 (±0.057) | 0.565 (±0.040) | 0.752 (±0.034) | 0.945 (±0.025) |
| zero-shot VLM 4B | 0.393 (±0.066) | 0.574 (±0.042) | 0.755 (±0.031) | 0.961 (±0.022) |



## Shot scale of the two shots, balanced accuracy

Largest person box share of the frame on img_1, cut at terciles of the train shots. Only pairs with boxes on both shots (about 27%), `boxes_both` is the reference for that subset.

| model | boxes_both (n=1317) | scale_wide+wide (n=144) | scale_wide+medium (n=303) | scale_wide+close (n=245) | scale_medium+medium (n=171) | scale_medium+close (n=284) | scale_close+close (n=170) | scale_same (n=485) | scale_diff (n=832) |
|---|---|---|---|---|---|---|---|---|---|
| zero-shot VLM 2B | 0.769 (±0.029) | 0.777 (±0.094) | 0.751 (±0.044) | 0.743 (±0.054) | 0.800 (±0.063) | 0.764 (±0.051) | 0.769 (±0.060) | 0.782 (±0.050) | 0.756 (±0.033) |
| zero-shot VLM 4B | 0.785 (±0.025) | 0.766 (±0.068) | 0.765 (±0.044) | 0.760 (±0.044) | 0.783 (±0.053) | 0.804 (±0.051) | 0.823 (±0.054) | 0.795 (±0.037) | 0.778 (±0.026) |



## People in view (img_1 boxes), balanced accuracy

Number of person boxes per shot (3 means 3 or more), unordered pair of the two shots.

| model | people_1+1 (n=418) | people_1+2 (n=377) | people_1+3 (n=212) | people_2+2 (n=122) | people_2+3 (n=120) | people_3+3 (n=68) |
|---|---|---|---|---|---|---|
| zero-shot VLM 2B | 0.737 (±0.050) | 0.765 (±0.033) | 0.780 (±0.066) | 0.819 (±0.069) | 0.801 (±0.084) | 0.790 (±0.102) |
| zero-shot VLM 4B | 0.768 (±0.045) | 0.774 (±0.042) | 0.772 (±0.066) | 0.840 (±0.063) | 0.810 (±0.069) | 0.763 (±0.093) |



## Paired differences

Difference in balanced accuracy and AUC on identical pairs, both models scored on the same resampled movies. Place is compared on its own 98-movie pairs.

| model minus reference | reference | all, bal | neighbor, bal | far, bal | all, AUC |
|---|---|---|---|---|---|
| zero-shot VLM 4B | zero-shot VLM 2B | +0.012 [+0.001, +0.023]* | +0.002 [-0.011, +0.016] | +0.022 [+0.010, +0.035]* | +0.020 [+0.013, +0.026]* |


