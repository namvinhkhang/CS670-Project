# Evaluation after the fallbacks (test)

Test movies (64), all pairs of the main set. Cutoffs are fit on val only. Cells: value (±half-width of the 95% CI from resampling test movies 1000 times). MLP rows are the mean logit of 5 seeds. `*` on a difference means the CI excludes 0.

## Overall and negative tier, balanced accuracy

Positives against all negatives, against neighbor-scene negatives, against far negatives, and the reference other-movie negatives (the VLM was not scored on those).

| model | all (n=33268) | neighbor (n=24942) | far (n=24960) | other_movie (n=19834) |
|---|---|---|---|---|
| DINO cosine | 0.673 (±0.008) | 0.659 (±0.009) | 0.687 (±0.008) | 0.739 (±0.011) |
| histogram | 0.680 (±0.010) | 0.657 (±0.010) | 0.703 (±0.010) | 0.777 (±0.014) |
| zero-shot VLM | 0.739 (±0.009) | 0.710 (±0.011) | 0.768 (±0.009) |  |
| MLP DINO | 0.737 (±0.010) | 0.710 (±0.012) | 0.763 (±0.010) | 0.820 (±0.010) |
| MLP CLIP | 0.700 (±0.009) | 0.676 (±0.011) | 0.723 (±0.009) | 0.814 (±0.010) |
| MLP DINO+CLIP | 0.746 (±0.010) | 0.717 (±0.014) | 0.775 (±0.010) | 0.847 (±0.009) |
| MLP Qwen emb. | 0.751 (±0.010) | 0.724 (±0.012) | 0.779 (±0.009) | 0.853 (±0.009) |
| MLP place (98 movies) | 0.704 (±0.017) | 0.674 (±0.023) | 0.735 (±0.017) | 0.809 (±0.019) |

With fresh training pairs and feature noise the trained models improve: MLP Qwen 0.751, DINO+CLIP 0.746, DINO 0.737, against 0.739 for the zero-shot VLM; DINO cosine and the histogram stay at 0.673 and 0.680.
Neighbor-scene negatives are still the hardest tier for every model (MLP Qwen 0.724 neighbor, 0.779 far, 0.853 other-movie), and the neighbor to far gap is about the same as before.
The CLIP MLP (0.700) is now above the histogram (0.680) but still about 0.04 below MLP DINO. The place MLP (0.704, on its own 98 movies) is below DINO, but a DINO `_fb` trained on the same 60 movies leads it by only +0.012 [-0.001, +0.027] (`eval_place_data_fb_test.csv`), so the gap is partly training data, not a clear feature difference.

## Overall and negative tier, ROC-AUC

Same pairs, threshold free.

| model | all (n=33268) | neighbor (n=24942) | far (n=24960) |
|---|---|---|---|
| DINO cosine | 0.733 (±0.010) | 0.716 (±0.012) | 0.750 (±0.011) |
| histogram | 0.742 (±0.011) | 0.715 (±0.012) | 0.770 (±0.012) |
| zero-shot VLM | 0.816 (±0.010) | 0.780 (±0.012) | 0.851 (±0.009) |
| MLP DINO | 0.815 (±0.011) | 0.784 (±0.015) | 0.846 (±0.010) |
| MLP CLIP | 0.773 (±0.010) | 0.743 (±0.013) | 0.802 (±0.010) |
| MLP DINO+CLIP | 0.826 (±0.011) | 0.792 (±0.015) | 0.859 (±0.010) |
| MLP Qwen emb. | 0.828 (±0.010) | 0.795 (±0.013) | 0.860 (±0.009) |
| MLP place (98 movies) | 0.779 (±0.018) | 0.741 (±0.026) | 0.819 (±0.015) |

By AUC MLP Qwen (0.828) and DINO+CLIP (0.826) are above the VLM (0.816), and MLP DINO (0.815) is level with it.
The order of models is the same by AUC and by balanced accuracy, except the VLM and MLP DINO, which are within 0.005 of each other on every tier.
Neighbor AUC is about 0.065 below far AUC for the best models (Qwen 0.795 against 0.860).

## Near-identical different-scene pairs removed, balanced accuracy

Column = histogram-similarity cutoff above which a different-scene pair counts as near-identical and is dropped. The whole sweep is shown, no cutoff is chosen.

| model | ni_0.60 (n=32388) | ni_0.65 (n=32815) | ni_0.70 (n=33069) | ni_0.75 (n=33185) | ni_0.80 (n=33241) | ni_0.85 (n=33259) | ni_0.90 (n=33265) | ni_0.95 (n=33268) |
|---|---|---|---|---|---|---|---|---|
| DINO cosine | 0.682 (±0.008) | 0.678 (±0.008) | 0.675 (±0.008) | 0.674 (±0.008) | 0.674 (±0.008) | 0.673 (±0.008) | 0.673 (±0.008) | 0.673 (±0.008) |
| histogram | 0.699 (±0.010) | 0.690 (±0.010) | 0.684 (±0.010) | 0.682 (±0.010) | 0.680 (±0.009) | 0.680 (±0.010) | 0.680 (±0.010) | 0.680 (±0.010) |
| zero-shot VLM | 0.748 (±0.009) | 0.744 (±0.009) | 0.741 (±0.009) | 0.740 (±0.009) | 0.739 (±0.009) | 0.739 (±0.009) | 0.739 (±0.009) | 0.739 (±0.009) |
| MLP DINO | 0.747 (±0.010) | 0.743 (±0.010) | 0.740 (±0.010) | 0.738 (±0.010) | 0.737 (±0.010) | 0.737 (±0.010) | 0.737 (±0.010) | 0.737 (±0.010) |
| MLP CLIP | 0.707 (±0.009) | 0.704 (±0.009) | 0.702 (±0.009) | 0.701 (±0.009) | 0.700 (±0.009) | 0.700 (±0.009) | 0.700 (±0.009) | 0.700 (±0.009) |
| MLP DINO+CLIP | 0.756 (±0.011) | 0.752 (±0.010) | 0.749 (±0.010) | 0.748 (±0.010) | 0.747 (±0.010) | 0.746 (±0.010) | 0.746 (±0.010) | 0.746 (±0.010) |
| MLP Qwen emb. | 0.759 (±0.009) | 0.756 (±0.010) | 0.754 (±0.010) | 0.753 (±0.010) | 0.752 (±0.010) | 0.752 (±0.010) | 0.751 (±0.010) | 0.751 (±0.010) |
| MLP place (98 movies) | 0.713 (±0.018) | 0.709 (±0.018) | 0.706 (±0.017) | 0.705 (±0.017) | 0.704 (±0.017) | 0.704 (±0.017) | 0.704 (±0.017) | 0.704 (±0.017) |

Dropping the near-identical negatives raises accuracy by at most about 0.01 for every model (cutoff 0.60, which removes 880 negatives), and by less at higher cutoffs.
From 0.80 upward 27 or fewer negatives are flagged and the numbers stop moving; the order of the four models shown in the table is unchanged at every cutoff.
So look-alike negatives chosen by color remain a small part of the errors.

## Same-scene pairs by shot gap inside the scene, recall

Share of same-scene pairs called same, by the number of shots between the two frames.

| model | gap_1-2 (n=7088) | gap_3-7 (n=5379) | gap_8-20 (n=3026) | gap_21+ (n=1141) |
|---|---|---|---|---|
| DINO cosine | 0.570 (±0.023) | 0.542 (±0.028) | 0.512 (±0.031) | 0.407 (±0.037) |
| histogram | 0.686 (±0.030) | 0.663 (±0.032) | 0.643 (±0.034) | 0.550 (±0.050) |
| zero-shot VLM | 0.715 (±0.019) | 0.669 (±0.025) | 0.637 (±0.030) | 0.518 (±0.042) |
| MLP DINO | 0.735 (±0.019) | 0.692 (±0.021) | 0.648 (±0.026) | 0.556 (±0.042) |
| MLP CLIP | 0.710 (±0.018) | 0.654 (±0.019) | 0.604 (±0.026) | 0.513 (±0.050) |
| MLP DINO+CLIP | 0.775 (±0.016) | 0.730 (±0.019) | 0.676 (±0.026) | 0.571 (±0.045) |
| MLP Qwen emb. | 0.802 (±0.014) | 0.737 (±0.018) | 0.683 (±0.025) | 0.607 (±0.041) |
| MLP place (98 movies) | 0.811 (±0.014) | 0.754 (±0.029) | 0.707 (±0.054) | 0.599 (±0.082) |

Recall still falls as the two frames get further apart: MLP DINO 0.735 at 1 to 2 shots and 0.556 at 21 or more; MLP Qwen 0.802 to about 0.61; VLM 0.715 to 0.518.
Every model loses about 0.2 from the closest to the farthest bin, so the fallbacks did not remove the effect of the shot gap.
Recall also moves with each model's cutoff, so before and after changes in recall are read together with balanced accuracy in the comparison file.

## Same-scene pairs by scene length, recall

Share of same-scene pairs called same, by the number of shots in the scene.

| model | len_2-3 (n=1869) | len_4-9 (n=5437) | len_10-29 (n=6258) | len_30+ (n=3070) |
|---|---|---|---|---|
| DINO cosine | 0.529 (±0.035) | 0.533 (±0.027) | 0.575 (±0.028) | 0.485 (±0.033) |
| histogram | 0.648 (±0.041) | 0.665 (±0.033) | 0.687 (±0.029) | 0.611 (±0.039) |
| zero-shot VLM | 0.706 (±0.027) | 0.690 (±0.025) | 0.681 (±0.023) | 0.605 (±0.035) |
| MLP DINO | 0.719 (±0.034) | 0.709 (±0.022) | 0.703 (±0.020) | 0.630 (±0.028) |
| MLP CLIP | 0.721 (±0.035) | 0.689 (±0.019) | 0.647 (±0.018) | 0.593 (±0.035) |
| MLP DINO+CLIP | 0.764 (±0.030) | 0.754 (±0.018) | 0.729 (±0.019) | 0.659 (±0.030) |
| MLP Qwen emb. | 0.803 (±0.024) | 0.769 (±0.017) | 0.746 (±0.019) | 0.671 (±0.030) |
| MLP place (98 movies) | 0.811 (±0.034) | 0.792 (±0.026) | 0.748 (±0.033) | 0.690 (±0.051) |

Recall is lower in long scenes: MLP DINO 0.719 at 2 to 3 shots and 0.630 at 30 or more; Qwen 0.803 to 0.671; VLM 0.706 to 0.605.
The drop from short to long scenes is 0.09 to 0.13 for the trained models and 0.10 for the VLM.
Long scenes cover several camera setups, so one scene label is a looser notion of "same setting" there; DINO cosine does not follow the trend.

## Same-scene pairs by color-histogram similarity, recall

Share of same-scene pairs called same, by HSV similarity of the pair (the histogram row is circular).

| model | sim_lt0.3 (n=2871) | sim_0.3-0.5 (n=5544) | sim_0.5-0.7 (n=5978) | sim_ge0.7 (n=2241) |
|---|---|---|---|---|
| DINO cosine | 0.195 (±0.022) | 0.411 (±0.022) | 0.680 (±0.018) | 0.923 (±0.017) |
| histogram | 0.000 (±0.000) | 0.502 (±0.016) | 1.000 (±0.000) | 1.000 (±0.000) |
| zero-shot VLM | 0.401 (±0.034) | 0.584 (±0.027) | 0.782 (±0.020) | 0.949 (±0.015) |
| MLP DINO | 0.392 (±0.030) | 0.613 (±0.022) | 0.810 (±0.015) | 0.964 (±0.010) |
| MLP CLIP | 0.457 (±0.033) | 0.590 (±0.022) | 0.729 (±0.021) | 0.903 (±0.016) |
| MLP DINO+CLIP | 0.454 (±0.028) | 0.657 (±0.021) | 0.837 (±0.014) | 0.965 (±0.010) |
| MLP Qwen emb. | 0.538 (±0.036) | 0.693 (±0.022) | 0.820 (±0.017) | 0.946 (±0.017) |
| MLP place (98 movies) | 0.531 (±0.045) | 0.732 (±0.036) | 0.868 (±0.021) | 0.974 (±0.017) |

Recall still depends strongly on color similarity: MLP DINO 0.392 below histogram similarity 0.3 and 0.964 above 0.7; VLM 0.401 and 0.949.
Qwen embeddings (0.538) and the place MLP (0.531, own pairs) hold up best on color-dissimilar pairs, about 0.15 above MLP DINO.
Even Qwen still misses 46% of same-scene pairs below 0.3; the histogram row is circular and should be ignored.

## Shot scale of the two shots, balanced accuracy

Largest person box share of the frame on img_1, cut at terciles of the train shots. Only pairs with boxes on both shots (about 27%), `boxes_both` is the reference for that subset.

| model | boxes_both (n=9151) | scale_wide+wide (n=1050) | scale_wide+medium (n=1844) | scale_wide+close (n=1685) | scale_medium+medium (n=1168) | scale_medium+close (n=1982) | scale_close+close (n=1422) | scale_same (n=3640) | scale_diff (n=5511) |
|---|---|---|---|---|---|---|---|---|---|
| DINO cosine | 0.701 (±0.014) | 0.695 (±0.029) | 0.684 (±0.024) | 0.623 (±0.021) | 0.722 (±0.026) | 0.715 (±0.019) | 0.702 (±0.028) | 0.706 (±0.019) | 0.684 (±0.016) |
| histogram | 0.708 (±0.014) | 0.716 (±0.030) | 0.699 (±0.024) | 0.678 (±0.026) | 0.742 (±0.028) | 0.707 (±0.029) | 0.700 (±0.033) | 0.718 (±0.021) | 0.698 (±0.017) |
| zero-shot VLM | 0.758 (±0.013) | 0.773 (±0.022) | 0.778 (±0.024) | 0.741 (±0.027) | 0.769 (±0.020) | 0.748 (±0.024) | 0.726 (±0.025) | 0.754 (±0.018) | 0.757 (±0.017) |
| MLP DINO | 0.758 (±0.017) | 0.750 (±0.035) | 0.747 (±0.024) | 0.713 (±0.028) | 0.786 (±0.023) | 0.761 (±0.023) | 0.770 (±0.027) | 0.770 (±0.021) | 0.745 (±0.018) |
| MLP CLIP | 0.712 (±0.017) | 0.741 (±0.027) | 0.708 (±0.023) | 0.679 (±0.025) | 0.716 (±0.028) | 0.702 (±0.028) | 0.706 (±0.034) | 0.721 (±0.022) | 0.700 (±0.018) |
| MLP DINO+CLIP | 0.765 (±0.018) | 0.766 (±0.028) | 0.756 (±0.023) | 0.734 (±0.031) | 0.779 (±0.026) | 0.771 (±0.023) | 0.760 (±0.030) | 0.768 (±0.022) | 0.757 (±0.019) |
| MLP Qwen emb. | 0.767 (±0.017) | 0.776 (±0.028) | 0.779 (±0.027) | 0.750 (±0.023) | 0.782 (±0.027) | 0.756 (±0.020) | 0.744 (±0.034) | 0.766 (±0.023) | 0.764 (±0.018) |
| MLP place (98 movies) | 0.732 (±0.026) | 0.717 (±0.072) | 0.704 (±0.052) | 0.730 (±0.044) | 0.813 (±0.056) | 0.724 (±0.042) | 0.697 (±0.064) | 0.736 (±0.040) | 0.721 (±0.032) |

Only about 27% of pairs have boxes on both shots, so cells hold about 1,000 to 2,000 pairs and the CI half-width is about 0.025: most differences between cells are inside the noise.
Wide shot against close-up is still the weakest cell for the DINO features (MLP DINO 0.713 against 0.770 for same-scale pairs, DINO cosine 0.623 against 0.706); Qwen (0.750 against 0.766) and the VLM (0.741 against 0.754) lose much less.
The boxes subset is easier than all pairs (MLP DINO about 0.76 against 0.737).

## People in view (img_1 boxes), balanced accuracy

Number of person boxes per shot (3 means 3 or more), unordered pair of the two shots.

| model | people_1+1 (n=3306) | people_1+2 (n=2496) | people_1+3 (n=1383) | people_2+2 (n=764) | people_2+3 (n=785) | people_3+3 (n=417) |
|---|---|---|---|---|---|---|
| DINO cosine | 0.700 (±0.021) | 0.690 (±0.022) | 0.643 (±0.029) | 0.760 (±0.033) | 0.709 (±0.034) | 0.683 (±0.051) |
| histogram | 0.706 (±0.025) | 0.709 (±0.022) | 0.673 (±0.033) | 0.737 (±0.032) | 0.720 (±0.035) | 0.676 (±0.061) |
| zero-shot VLM | 0.721 (±0.018) | 0.761 (±0.022) | 0.759 (±0.027) | 0.824 (±0.025) | 0.782 (±0.024) | 0.798 (±0.056) |
| MLP DINO | 0.751 (±0.020) | 0.752 (±0.025) | 0.729 (±0.027) | 0.796 (±0.029) | 0.766 (±0.037) | 0.751 (±0.052) |
| MLP CLIP | 0.699 (±0.024) | 0.701 (±0.023) | 0.673 (±0.027) | 0.769 (±0.036) | 0.744 (±0.036) | 0.717 (±0.044) |
| MLP DINO+CLIP | 0.751 (±0.022) | 0.768 (±0.022) | 0.738 (±0.028) | 0.805 (±0.026) | 0.768 (±0.033) | 0.761 (±0.047) |
| MLP Qwen emb. | 0.741 (±0.025) | 0.762 (±0.018) | 0.760 (±0.020) | 0.806 (±0.031) | 0.801 (±0.032) | 0.800 (±0.045) |
| MLP place (98 movies) | 0.710 (±0.033) | 0.739 (±0.037) | 0.736 (±0.057) | 0.709 (±0.095) | 0.723 (±0.118) | 0.766 (±0.077) |

The cells hold about 420 to 3,300 pairs, so most differences are noise and no model has a consistent trend with the number of people in view.
Pairs with two people each score highest for every model except the place MLP (MLP DINO 0.796, MLP Qwen 0.806, VLM 0.824).
The people count is not a strong lever, unlike the shot gap and color similarity.

## Paired differences

Difference in balanced accuracy and AUC on identical pairs, both models scored on the same resampled movies. Place is compared on its own 98-movie pairs.

| model minus reference | reference | all, bal | neighbor, bal | far, bal | all, AUC |
|---|---|---|---|---|---|
| DINO cosine | MLP DINO | -0.064 [-0.069, -0.058]* | -0.051 [-0.058, -0.044]* | -0.076 [-0.081, -0.071]* | -0.082 [-0.087, -0.076]* |
| histogram | MLP DINO | -0.057 [-0.065, -0.049]* | -0.053 [-0.063, -0.044]* | -0.060 [-0.068, -0.052]* | -0.072 [-0.081, -0.064]* |
| zero-shot VLM | MLP DINO | +0.002 [-0.005, +0.010] | -0.000 [-0.008, +0.008] | +0.005 [-0.003, +0.013] | +0.001 [-0.005, +0.007] |
| MLP CLIP | MLP DINO | -0.037 [-0.044, -0.031]* | -0.034 [-0.042, -0.026]* | -0.040 [-0.049, -0.032]* | -0.042 [-0.049, -0.035]* |
| MLP DINO+CLIP | MLP DINO | +0.010 [+0.006, +0.013]* | +0.007 [+0.002, +0.011]* | +0.013 [+0.009, +0.017]* | +0.011 [+0.009, +0.013]* |
| MLP Qwen emb. | MLP DINO | +0.015 [+0.007, +0.022]* | +0.013 [+0.005, +0.022]* | +0.016 [+0.008, +0.025]* | +0.013 [+0.006, +0.020]* |
| MLP place (98 movies) | MLP DINO | -0.022 [-0.035, -0.007]* | -0.025 [-0.043, -0.010]* | -0.018 [-0.033, -0.002]* | -0.020 [-0.030, -0.008]* |
| DINO cosine | zero-shot VLM | -0.066 [-0.074, -0.058]* | -0.050 [-0.059, -0.042]* | -0.081 [-0.089, -0.073]* | -0.083 [-0.091, -0.075]* |
| histogram | zero-shot VLM | -0.059 [-0.068, -0.051]* | -0.053 [-0.063, -0.043]* | -0.065 [-0.075, -0.056]* | -0.073 [-0.083, -0.064]* |
| MLP DINO | zero-shot VLM | -0.002 [-0.010, +0.005] | +0.000 [-0.008, +0.008] | -0.005 [-0.013, +0.003] | -0.001 [-0.007, +0.005] |
| MLP CLIP | zero-shot VLM | -0.039 [-0.046, -0.033]* | -0.034 [-0.040, -0.027]* | -0.045 [-0.053, -0.038]* | -0.043 [-0.048, -0.037]* |
| MLP DINO+CLIP | zero-shot VLM | +0.007 [+0.000, +0.015]* | +0.007 [-0.002, +0.016] | +0.008 [+0.000, +0.015]* | +0.010 [+0.004, +0.016]* |
| MLP Qwen emb. | zero-shot VLM | +0.013 [+0.007, +0.019]* | +0.014 [+0.007, +0.021]* | +0.011 [+0.005, +0.018]* | +0.012 [+0.008, +0.016]* |
| MLP place (98 movies) | zero-shot VLM | -0.022 [-0.037, -0.008]* | -0.022 [-0.043, -0.002]* | -0.022 [-0.037, -0.008]* | -0.025 [-0.035, -0.015]* |

After the fallbacks MLP DINO is level with the zero-shot VLM (-0.002, CI -0.010 to +0.005), DINO+CLIP is +0.007 above it (the CI starts at 0.000, borderline) and Qwen +0.013 (CI +0.007 to +0.019).
By AUC both beat the VLM with CIs clear of 0 (DINO+CLIP +0.010, Qwen +0.012), so the learned models now pass the zero-shot VLM, narrowly for DINO+CLIP.
Concat still adds +0.010 over DINO alone and Qwen +0.015, CLIP is 0.037 below DINO, and every MLP stays 0.057 to 0.064 above the plain histogram and cosine baselines.
The place rows compare against a DINO MLP trained on 3.4 times more pairs (190 movies against 60); trained on the same 60 movies, DINO minus place is +0.012 [-0.001, +0.027] (`_fb`) and -0.002 [-0.011, +0.010] (plain), inside the noise (`eval_place_data_*_test.csv`).
Disclosure: the fallbacks were started after a TEST comparison with the VLM (NOTES, task 6). On val no plain model clearly beat the VLM either (DINO+CLIP AUC +0.008 [-0.002, +0.018], Qwen -0.001 [-0.012, +0.011], `eval_before_val_vs_vlm.csv`), so a val-based trigger gives the same decision.
