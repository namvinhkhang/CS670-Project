# Task 14: evaluation after the fallbacks with DINOv3 (test)

Test movies (64), all pairs of the main set. Cutoffs are fit on val only. Cells: value (±half-width of the 95% CI from resampling test movies 1000 times). MLP rows are the mean logit of 5 seeds. `*` on a difference means the CI excludes 0.

## Overall and negative tier, balanced accuracy

Positives against all negatives, against neighbor-scene negatives, against far negatives, and the reference other-movie negatives (the VLM was not scored on those).

| model | all (n=33268) | neighbor (n=24942) | far (n=24960) | other_movie (n=19834) |
|---|---|---|---|---|
| DINOv3 cosine | 0.695 (±0.008) | 0.676 (±0.010) | 0.715 (±0.008) | 0.776 (±0.012) |
| histogram | 0.680 (±0.010) | 0.657 (±0.010) | 0.703 (±0.010) | 0.777 (±0.014) |
| zero-shot VLM | 0.739 (±0.009) | 0.710 (±0.011) | 0.768 (±0.009) |  |
| MLP DINOv3 | 0.763 (±0.010) | 0.734 (±0.012) | 0.791 (±0.009) | 0.852 (±0.010) |
| MLP CLIP | 0.700 (±0.009) | 0.676 (±0.011) | 0.723 (±0.009) | 0.814 (±0.010) |
| MLP DINOv3+CLIP | 0.767 (±0.010) | 0.736 (±0.013) | 0.798 (±0.010) | 0.867 (±0.009) |
| MLP Qwen emb. | 0.751 (±0.010) | 0.724 (±0.012) | 0.779 (±0.009) | 0.853 (±0.009) |
| MLP place (98 movies) | 0.704 (±0.017) | 0.674 (±0.023) | 0.735 (±0.017) | 0.809 (±0.019) |

With DINOv3 and the fallbacks the two DINOv3 MLPs lead: MLP DINOv3+CLIP 0.767, MLP DINOv3 0.763, then MLP Qwen 0.751 and the zero-shot VLM 0.739; DINOv3 cosine and the histogram stay at 0.695 and 0.680.
Neighbor-scene negatives are the hardest tier for every model (MLP DINOv3+CLIP 0.736 neighbor, 0.798 far, 0.867 other-movie).
MLP CLIP (0.700) is 0.063 below MLP DINOv3. The place MLP (0.704, own 98 movies) is below DINOv3, and a DINOv3 `_fb` trained on the same 60 movies still leads it by +0.032 [+0.020, +0.043] (`task14.md`, place table), so with DINOv3 the place gap is not only training data.

## Overall and negative tier, ROC-AUC

Same pairs, threshold free.

| model | all (n=33268) | neighbor (n=24942) | far (n=24960) |
|---|---|---|---|
| DINOv3 cosine | 0.759 (±0.011) | 0.738 (±0.013) | 0.779 (±0.011) |
| histogram | 0.742 (±0.011) | 0.715 (±0.012) | 0.770 (±0.012) |
| zero-shot VLM | 0.816 (±0.010) | 0.780 (±0.012) | 0.851 (±0.009) |
| MLP DINOv3 | 0.840 (±0.010) | 0.807 (±0.013) | 0.873 (±0.009) |
| MLP CLIP | 0.773 (±0.010) | 0.743 (±0.013) | 0.802 (±0.010) |
| MLP DINOv3+CLIP | 0.845 (±0.010) | 0.811 (±0.014) | 0.879 (±0.009) |
| MLP Qwen emb. | 0.828 (±0.010) | 0.795 (±0.013) | 0.860 (±0.009) |
| MLP place (98 movies) | 0.779 (±0.018) | 0.741 (±0.026) | 0.819 (±0.015) |

By AUC the order is the same as by balanced accuracy: MLP DINOv3+CLIP 0.845, MLP DINOv3 0.840, MLP Qwen 0.828, VLM 0.816, place 0.779, CLIP 0.773, DINOv3 cosine 0.759, histogram 0.742.
Neighbor AUC is 0.068 below far AUC for MLP DINOv3+CLIP (0.811 against 0.879).

## Near-identical different-scene pairs removed, balanced accuracy

Column = histogram-similarity cutoff above which a different-scene pair counts as near-identical and is dropped. The whole sweep is shown, no cutoff is chosen.

| model | ni_0.60 (n=32388) | ni_0.65 (n=32815) | ni_0.70 (n=33069) | ni_0.75 (n=33185) | ni_0.80 (n=33241) | ni_0.85 (n=33259) | ni_0.90 (n=33265) | ni_0.95 (n=33268) |
|---|---|---|---|---|---|---|---|---|
| DINOv3 cosine | 0.705 (±0.008) | 0.701 (±0.008) | 0.698 (±0.008) | 0.697 (±0.008) | 0.696 (±0.008) | 0.696 (±0.008) | 0.696 (±0.008) | 0.695 (±0.008) |
| histogram | 0.699 (±0.010) | 0.690 (±0.010) | 0.684 (±0.010) | 0.682 (±0.010) | 0.680 (±0.009) | 0.680 (±0.010) | 0.680 (±0.010) | 0.680 (±0.010) |
| zero-shot VLM | 0.748 (±0.009) | 0.744 (±0.009) | 0.741 (±0.009) | 0.740 (±0.009) | 0.739 (±0.009) | 0.739 (±0.009) | 0.739 (±0.009) | 0.739 (±0.009) |
| MLP DINOv3 | 0.772 (±0.009) | 0.768 (±0.009) | 0.765 (±0.009) | 0.764 (±0.010) | 0.763 (±0.010) | 0.763 (±0.010) | 0.763 (±0.010) | 0.763 (±0.010) |
| MLP CLIP | 0.707 (±0.009) | 0.704 (±0.009) | 0.702 (±0.009) | 0.701 (±0.009) | 0.700 (±0.009) | 0.700 (±0.009) | 0.700 (±0.009) | 0.700 (±0.009) |
| MLP DINOv3+CLIP | 0.776 (±0.010) | 0.772 (±0.010) | 0.769 (±0.010) | 0.768 (±0.010) | 0.767 (±0.010) | 0.767 (±0.010) | 0.767 (±0.010) | 0.767 (±0.010) |
| MLP Qwen emb. | 0.759 (±0.009) | 0.756 (±0.010) | 0.754 (±0.010) | 0.753 (±0.010) | 0.752 (±0.010) | 0.752 (±0.010) | 0.751 (±0.010) | 0.751 (±0.010) |
| MLP place (98 movies) | 0.713 (±0.018) | 0.709 (±0.018) | 0.706 (±0.017) | 0.705 (±0.017) | 0.704 (±0.017) | 0.704 (±0.017) | 0.704 (±0.017) | 0.704 (±0.017) |

Dropping the near-identical negatives at cutoff 0.60 (880 negatives removed) raises balanced accuracy by 0.007 to 0.010 for every scorer except the histogram itself (+0.019, it defines the flag), and by less at higher cutoffs.
From 0.80 upward 27 or fewer negatives are flagged and the numbers stop moving; the order of the models is the same at every cutoff.
So color look-alike negatives remain a small part of the errors, as with DINO v1.

## Same-scene pairs by shot gap inside the scene, recall

Share of same-scene pairs called same, by the number of shots between the two frames.

| model | gap_1-2 (n=7088) | gap_3-7 (n=5379) | gap_8-20 (n=3026) | gap_21+ (n=1141) |
|---|---|---|---|---|
| DINOv3 cosine | 0.634 (±0.025) | 0.603 (±0.028) | 0.591 (±0.034) | 0.509 (±0.049) |
| histogram | 0.686 (±0.030) | 0.663 (±0.032) | 0.643 (±0.034) | 0.550 (±0.050) |
| zero-shot VLM | 0.715 (±0.019) | 0.669 (±0.025) | 0.637 (±0.030) | 0.518 (±0.042) |
| MLP DINOv3 | 0.787 (±0.017) | 0.741 (±0.020) | 0.686 (±0.026) | 0.585 (±0.044) |
| MLP CLIP | 0.710 (±0.018) | 0.654 (±0.019) | 0.604 (±0.026) | 0.513 (±0.050) |
| MLP DINOv3+CLIP | 0.814 (±0.015) | 0.765 (±0.017) | 0.706 (±0.024) | 0.600 (±0.041) |
| MLP Qwen emb. | 0.802 (±0.014) | 0.737 (±0.018) | 0.683 (±0.025) | 0.607 (±0.041) |
| MLP place (98 movies) | 0.811 (±0.014) | 0.754 (±0.029) | 0.707 (±0.054) | 0.599 (±0.082) |

Recall falls as the two frames get further apart: MLP DINOv3+CLIP 0.814 at 1 to 2 shots and 0.600 at 21 or more, MLP DINOv3 0.787 to 0.585, MLP Qwen 0.802 to 0.607, VLM 0.715 to 0.518.
Every learned model and the VLM lose about 0.2 between the closest and the farthest bin (0.195 to 0.214); DINOv3 cosine and the histogram lose less (0.125 and 0.136) from a lower start.
The stronger encoder did not remove the effect of the shot gap.

## Same-scene pairs by scene length, recall

Share of same-scene pairs called same, by the number of shots in the scene.

| model | len_2-3 (n=1869) | len_4-9 (n=5437) | len_10-29 (n=6258) | len_30+ (n=3070) |
|---|---|---|---|---|
| DINOv3 cosine | 0.587 (±0.041) | 0.600 (±0.026) | 0.634 (±0.028) | 0.581 (±0.037) |
| histogram | 0.648 (±0.041) | 0.665 (±0.033) | 0.687 (±0.029) | 0.611 (±0.039) |
| zero-shot VLM | 0.706 (±0.027) | 0.690 (±0.025) | 0.681 (±0.023) | 0.605 (±0.035) |
| MLP DINOv3 | 0.779 (±0.033) | 0.756 (±0.019) | 0.748 (±0.020) | 0.670 (±0.031) |
| MLP CLIP | 0.721 (±0.035) | 0.689 (±0.019) | 0.647 (±0.018) | 0.593 (±0.035) |
| MLP DINOv3+CLIP | 0.813 (±0.028) | 0.786 (±0.017) | 0.768 (±0.018) | 0.685 (±0.029) |
| MLP Qwen emb. | 0.803 (±0.024) | 0.769 (±0.017) | 0.746 (±0.019) | 0.671 (±0.030) |
| MLP place (98 movies) | 0.811 (±0.034) | 0.792 (±0.026) | 0.748 (±0.033) | 0.690 (±0.051) |

Recall is lower in long scenes: MLP DINOv3+CLIP 0.813 at 2 to 3 shots and 0.685 at 30 or more, MLP DINOv3 0.779 to 0.670, MLP Qwen 0.803 to 0.671, VLM 0.706 to 0.605.
The drop from the shortest to the longest scenes is 0.10 to 0.13 for the learned models and the VLM; DINOv3 cosine does not follow the trend (0.587, 0.600, 0.634, 0.581).
Long scenes span several camera setups, so one scene label is a looser notion of "same setting" there.

## Same-scene pairs by color-histogram similarity, recall

Share of same-scene pairs called same, by HSV similarity of the pair (the histogram row is circular).

| model | sim_lt0.3 (n=2871) | sim_0.3-0.5 (n=5544) | sim_0.5-0.7 (n=5978) | sim_ge0.7 (n=2241) |
|---|---|---|---|---|
| DINOv3 cosine | 0.282 (±0.029) | 0.492 (±0.031) | 0.746 (±0.016) | 0.942 (±0.014) |
| histogram | 0.000 (±0.000) | 0.502 (±0.016) | 1.000 (±0.000) | 1.000 (±0.000) |
| zero-shot VLM | 0.401 (±0.034) | 0.584 (±0.027) | 0.782 (±0.020) | 0.949 (±0.015) |
| MLP DINOv3 | 0.478 (±0.028) | 0.673 (±0.025) | 0.844 (±0.014) | 0.964 (±0.012) |
| MLP CLIP | 0.457 (±0.033) | 0.590 (±0.022) | 0.729 (±0.021) | 0.903 (±0.016) |
| MLP DINOv3+CLIP | 0.516 (±0.030) | 0.709 (±0.023) | 0.858 (±0.014) | 0.965 (±0.014) |
| MLP Qwen emb. | 0.538 (±0.036) | 0.693 (±0.022) | 0.820 (±0.017) | 0.946 (±0.017) |
| MLP place (98 movies) | 0.531 (±0.045) | 0.732 (±0.036) | 0.868 (±0.021) | 0.974 (±0.017) |

Recall still depends strongly on color similarity: MLP DINOv3+CLIP 0.516 below histogram similarity 0.3 and 0.965 above 0.7, MLP DINOv3 0.478 and 0.964, VLM 0.401 and 0.949.
MLP Qwen (0.538) and the place MLP (0.531, own pairs) hold up best below 0.3, but the gap to MLP DINOv3 is now 0.060 (with DINO v1 it was about 0.15).
Even the best model misses 46% of the same-scene pairs below 0.3; the histogram row is circular and should be ignored.

## Shot scale of the two shots, balanced accuracy

Largest person box share of the frame on img_1, cut at terciles of the train shots. Only pairs with boxes on both shots (about 27%), `boxes_both` is the reference for that subset.

| model | boxes_both (n=9151) | scale_wide+wide (n=1050) | scale_wide+medium (n=1844) | scale_wide+close (n=1685) | scale_medium+medium (n=1168) | scale_medium+close (n=1982) | scale_close+close (n=1422) | scale_same (n=3640) | scale_diff (n=5511) |
|---|---|---|---|---|---|---|---|---|---|
| DINOv3 cosine | 0.721 (±0.016) | 0.741 (±0.027) | 0.719 (±0.019) | 0.666 (±0.030) | 0.730 (±0.034) | 0.728 (±0.021) | 0.697 (±0.031) | 0.720 (±0.021) | 0.712 (±0.016) |
| histogram | 0.708 (±0.014) | 0.716 (±0.030) | 0.699 (±0.024) | 0.678 (±0.026) | 0.742 (±0.028) | 0.707 (±0.029) | 0.700 (±0.033) | 0.718 (±0.021) | 0.698 (±0.017) |
| zero-shot VLM | 0.758 (±0.013) | 0.773 (±0.022) | 0.778 (±0.024) | 0.741 (±0.027) | 0.769 (±0.020) | 0.748 (±0.024) | 0.726 (±0.025) | 0.754 (±0.018) | 0.757 (±0.017) |
| MLP DINOv3 | 0.778 (±0.015) | 0.771 (±0.026) | 0.779 (±0.018) | 0.729 (±0.028) | 0.802 (±0.024) | 0.782 (±0.021) | 0.783 (±0.033) | 0.786 (±0.020) | 0.768 (±0.015) |
| MLP CLIP | 0.712 (±0.017) | 0.741 (±0.027) | 0.708 (±0.023) | 0.679 (±0.025) | 0.716 (±0.028) | 0.702 (±0.028) | 0.706 (±0.034) | 0.721 (±0.022) | 0.700 (±0.018) |
| MLP DINOv3+CLIP | 0.783 (±0.015) | 0.776 (±0.027) | 0.781 (±0.020) | 0.741 (±0.029) | 0.803 (±0.025) | 0.784 (±0.022) | 0.792 (±0.029) | 0.792 (±0.021) | 0.772 (±0.016) |
| MLP Qwen emb. | 0.767 (±0.017) | 0.776 (±0.028) | 0.779 (±0.027) | 0.750 (±0.023) | 0.782 (±0.027) | 0.756 (±0.020) | 0.744 (±0.034) | 0.766 (±0.023) | 0.764 (±0.018) |
| MLP place (98 movies) | 0.732 (±0.026) | 0.717 (±0.072) | 0.704 (±0.052) | 0.730 (±0.044) | 0.813 (±0.056) | 0.724 (±0.042) | 0.697 (±0.064) | 0.736 (±0.040) | 0.721 (±0.032) |

Only 27% of pairs have MovieNet boxes on both shots, so cells hold about 1,000 to 2,000 pairs (CI half-width about 0.02 to 0.035); `eval_det_slices_v3.md` repeats this with detector boxes (79%).
Wide shot against close-up is the lowest of the six scale cells for MLP DINOv3 (0.729 against 0.786 for same-scale pairs), MLP DINOv3+CLIP (0.741 against 0.792), MLP CLIP, DINOv3 cosine and the histogram; for the VLM and MLP Qwen close+close is lower (0.726, 0.744).
The boxes subset is easier than all pairs (MLP DINOv3 0.778 against 0.763).

## People in view (img_1 boxes), balanced accuracy

Number of person boxes per shot (3 means 3 or more), unordered pair of the two shots.

| model | people_1+1 (n=3306) | people_1+2 (n=2496) | people_1+3 (n=1383) | people_2+2 (n=764) | people_2+3 (n=785) | people_3+3 (n=417) |
|---|---|---|---|---|---|---|
| DINOv3 cosine | 0.710 (±0.020) | 0.716 (±0.024) | 0.685 (±0.027) | 0.775 (±0.025) | 0.735 (±0.038) | 0.712 (±0.040) |
| histogram | 0.706 (±0.025) | 0.709 (±0.022) | 0.673 (±0.033) | 0.737 (±0.032) | 0.720 (±0.035) | 0.676 (±0.061) |
| zero-shot VLM | 0.721 (±0.018) | 0.761 (±0.022) | 0.759 (±0.027) | 0.824 (±0.025) | 0.782 (±0.024) | 0.798 (±0.056) |
| MLP DINOv3 | 0.763 (±0.020) | 0.767 (±0.020) | 0.761 (±0.026) | 0.836 (±0.025) | 0.797 (±0.028) | 0.796 (±0.045) |
| MLP CLIP | 0.699 (±0.024) | 0.701 (±0.023) | 0.673 (±0.027) | 0.769 (±0.036) | 0.744 (±0.036) | 0.717 (±0.044) |
| MLP DINOv3+CLIP | 0.768 (±0.023) | 0.775 (±0.021) | 0.771 (±0.027) | 0.834 (±0.024) | 0.807 (±0.028) | 0.771 (±0.047) |
| MLP Qwen emb. | 0.741 (±0.025) | 0.762 (±0.018) | 0.760 (±0.020) | 0.806 (±0.031) | 0.801 (±0.032) | 0.800 (±0.045) |
| MLP place (98 movies) | 0.710 (±0.033) | 0.739 (±0.037) | 0.736 (±0.057) | 0.709 (±0.095) | 0.723 (±0.118) | 0.766 (±0.077) |

Cells hold 417 to 3,306 pairs, so most differences are inside the noise.
Pairs with two people on each shot score highest for every model except the place MLP (MLP DINOv3 0.836, MLP DINOv3+CLIP 0.834, MLP Qwen 0.806, VLM 0.824).
The people count is not a strong lever, unlike the shot gap and color similarity.

## Paired differences

Difference in balanced accuracy and AUC on identical pairs, both models scored on the same resampled movies. Place is compared on its own 98-movie pairs.

| model minus reference | reference | all, bal | neighbor, bal | far, bal | all, AUC |
|---|---|---|---|---|---|
| DINOv3 cosine | MLP DINOv3 | -0.067 [-0.074, -0.061]* | -0.058 [-0.065, -0.050]* | -0.077 [-0.084, -0.070]* | -0.081 [-0.087, -0.075]* |
| histogram | MLP DINOv3 | -0.083 [-0.092, -0.074]* | -0.077 [-0.087, -0.066]* | -0.089 [-0.099, -0.080]* | -0.098 [-0.106, -0.089]* |
| zero-shot VLM | MLP DINOv3 | -0.024 [-0.030, -0.017]* | -0.024 [-0.031, -0.017]* | -0.024 [-0.031, -0.016]* | -0.024 [-0.029, -0.020]* |
| MLP CLIP | MLP DINOv3 | -0.063 [-0.070, -0.056]* | -0.058 [-0.065, -0.050]* | -0.069 [-0.077, -0.061]* | -0.067 [-0.073, -0.061]* |
| MLP DINOv3+CLIP | MLP DINOv3 | +0.004 [+0.001, +0.007]* | +0.002 [-0.002, +0.006] | +0.006 [+0.002, +0.011]* | +0.005 [+0.003, +0.007]* |
| MLP Qwen emb. | MLP DINOv3 | -0.011 [-0.018, -0.004]* | -0.010 [-0.018, -0.002]* | -0.012 [-0.020, -0.005]* | -0.012 [-0.018, -0.007]* |
| MLP place (98 movies) | MLP DINOv3 | -0.045 [-0.056, -0.034]* | -0.045 [-0.058, -0.032]* | -0.045 [-0.060, -0.030]* | -0.044 [-0.053, -0.035]* |
| DINOv3 cosine | zero-shot VLM | -0.043 [-0.052, -0.035]* | -0.034 [-0.042, -0.026]* | -0.053 [-0.063, -0.043]* | -0.057 [-0.064, -0.051]* |
| histogram | zero-shot VLM | -0.059 [-0.068, -0.051]* | -0.053 [-0.063, -0.043]* | -0.065 [-0.075, -0.056]* | -0.073 [-0.083, -0.064]* |
| MLP DINOv3 | zero-shot VLM | +0.024 [+0.017, +0.030]* | +0.024 [+0.017, +0.031]* | +0.024 [+0.016, +0.031]* | +0.024 [+0.020, +0.029]* |
| MLP CLIP | zero-shot VLM | -0.039 [-0.046, -0.033]* | -0.034 [-0.040, -0.027]* | -0.045 [-0.053, -0.038]* | -0.043 [-0.048, -0.037]* |
| MLP DINOv3+CLIP | zero-shot VLM | +0.028 [+0.021, +0.034]* | +0.026 [+0.018, +0.033]* | +0.030 [+0.023, +0.037]* | +0.029 [+0.025, +0.034]* |
| MLP Qwen emb. | zero-shot VLM | +0.013 [+0.007, +0.019]* | +0.014 [+0.007, +0.021]* | +0.011 [+0.005, +0.018]* | +0.012 [+0.008, +0.016]* |
| MLP place (98 movies) | zero-shot VLM | -0.022 [-0.037, -0.008]* | -0.022 [-0.043, -0.002]* | -0.022 [-0.037, -0.008]* | -0.025 [-0.035, -0.015]* |

After the fallbacks every DINOv3 MLP beats the zero-shot VLM 2B with a CI clear of 0: MLP DINOv3 +0.024 [+0.017, +0.030], MLP DINOv3+CLIP +0.028 [+0.021, +0.034], and MLP Qwen +0.013 [+0.007, +0.019]; by AUC +0.024, +0.029 and +0.012.
Adding CLIP to DINOv3 gives +0.004 [+0.001, +0.007] (AUC +0.005), MLP Qwen is 0.011 below MLP DINOv3 and MLP CLIP 0.063 below; every DINOv3 MLP is 0.067 or more above DINOv3 cosine and 0.083 or more above the histogram.
The place rows compare against a DINOv3 MLP trained on 190 movies (-0.045); on the same 60 movies DINOv3 minus place is +0.032 [+0.020, +0.043] (`_fb`) and +0.021 [+0.011, +0.032] (plain), so place features lose to DINOv3 at equal data (`task14.md`).
The DINOv3 runs reuse the frozen task 6 settings; the encoder was chosen by the pre-registered val rule, and nothing here was chosen on test.
