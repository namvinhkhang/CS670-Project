# Evaluation report (test, 64 movies, 33,268 main pairs)

How to read: balanced accuracy and ROC-AUC, cutoffs fit on val only, CIs from resampling test movies 1000 times, `*` = CI excludes 0.
MLP rows are 5-seed ensembles. Place is on its own 98 movies. Nothing here was chosen on test.

Parts: (1) final models, i.e. the plain models plus the fallbacks `_fb` (fresh train pairs each epoch + feature noise 0.5), one table per slice;
(2) before/after: the same families with and without the fallbacks, paired on identical pairs; (3) centering ablation `_fbc` (per-movie centering, transductive, never the default).
The plain (before) tables are in `results/eval_before.md`.

Headline: with the fallbacks, MLP Qwen (+0.013 [+0.007, +0.019]) and MLP DINO+CLIP (+0.007 [+0.000, +0.015], borderline; AUC +0.010 clear) pass the zero-shot VLM; MLP DINO ties it (-0.002).
Centering (`_fbc`) puts Qwen and DINO+CLIP at +0.014 over the VLM and DINO at +0.004 (not clear of 0), but it costs 0.027 to 0.052 on other-movie pairs.
Weak spots that no fallback removes: neighbor-scene negatives, large shot gaps, color-dissimilar same-scene pairs.

# Part 1. Final models (with fallbacks)


Test movies (64), all pairs of the main set. Cutoffs are fit on val only. Cells: value (±half-width of the 95% CI from resampling test movies 1000 times). MLP rows are the mean logit of 5 seeds. `*` on a difference means the CI excludes 0.

## 1. Overall and negative tier, balanced accuracy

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

## 1. Overall and negative tier, ROC-AUC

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

## 1. Near-identical different-scene pairs removed, balanced accuracy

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

## 1. Same-scene pairs by shot gap inside the scene, recall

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

## 1. Same-scene pairs by scene length, recall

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

## 1. Same-scene pairs by color-histogram similarity, recall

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

## 1. Shot scale of the two shots, balanced accuracy

Largest person box share of the frame on img_1, cut at terciles of the train shots as they occur in train pairs (an anchor counts twice; unique-shot terciles differ by under 0.01). Only pairs with boxes on both shots (about 27%), `boxes_both` is the reference for that subset.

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

## 1. People in view (img_1 boxes), balanced accuracy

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

## 1. Paired differences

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

# Part 2. Before vs after the fallbacks


Test movies (64). Each cell: difference between the two versions of the same model family on identical pairs, 95% CI from resampling test movies 1000 times, `*` = CI excludes 0. MLP rows are 5-seed ensembles. Place is on its own 98 movies.

## 2. Overall and negative tier, balanced accuracy

| model | all | neighbor | far | other_movie |
|---|---|---|---|---|
| MLP DINO | +0.010 [+0.007, +0.013]* | +0.010 [+0.006, +0.013]* | +0.010 [+0.007, +0.014]* | +0.007 [+0.002, +0.011]* |
| MLP CLIP | +0.014 [+0.011, +0.018]* | +0.013 [+0.009, +0.018]* | +0.015 [+0.011, +0.020]* | +0.021 [+0.016, +0.025]* |
| MLP DINO+CLIP | +0.012 [+0.008, +0.015]* | +0.012 [+0.008, +0.016]* | +0.011 [+0.008, +0.014]* | +0.010 [+0.005, +0.014]* |
| MLP Qwen emb. | +0.017 [+0.014, +0.021]* | +0.018 [+0.014, +0.022]* | +0.017 [+0.013, +0.021]* | +0.002 [-0.002, +0.006] |
| MLP place (98 movies) | +0.001 [-0.007, +0.008] | -0.005 [-0.015, +0.005] | +0.006 [-0.003, +0.017] | +0.028 [+0.012, +0.047]* |

Fresh pairs plus noise raise balanced accuracy for four of the five families, by +0.010 (DINO), +0.012 (DINO+CLIP), +0.014 (CLIP) and +0.017 (Qwen), all with CIs clear of 0; place moves by +0.001 and cannot be told from 0.
The gain is the same on neighbor and far negatives (Qwen +0.018 and +0.017, DINO +0.010 and +0.010), so the fallbacks do not target the hard neighbor tier.
Qwen's other-movie accuracy does not move (+0.002, CI includes 0): its gain is on telling scenes apart inside one movie.

## 2. Near-identical different-scene pairs removed, balanced accuracy

| model | ni_0.60 | ni_0.65 | ni_0.70 | ni_0.75 | ni_0.80 | ni_0.85 | ni_0.90 | ni_0.95 |
|---|---|---|---|---|---|---|---|---|
| MLP DINO | +0.011 [+0.007, +0.014]* | +0.010 [+0.007, +0.013]* | +0.010 [+0.007, +0.013]* | +0.010 [+0.007, +0.013]* | +0.010 [+0.007, +0.013]* | +0.010 [+0.007, +0.013]* | +0.010 [+0.007, +0.013]* | +0.010 [+0.007, +0.013]* |
| MLP CLIP | +0.015 [+0.012, +0.018]* | +0.014 [+0.011, +0.018]* | +0.015 [+0.011, +0.018]* | +0.015 [+0.011, +0.018]* | +0.014 [+0.011, +0.018]* | +0.014 [+0.011, +0.018]* | +0.014 [+0.011, +0.018]* | +0.014 [+0.011, +0.018]* |
| MLP DINO+CLIP | +0.012 [+0.009, +0.015]* | +0.012 [+0.008, +0.015]* | +0.012 [+0.008, +0.014]* | +0.012 [+0.008, +0.015]* | +0.012 [+0.008, +0.015]* | +0.012 [+0.008, +0.015]* | +0.012 [+0.008, +0.015]* | +0.012 [+0.008, +0.015]* |
| MLP Qwen emb. | +0.018 [+0.015, +0.021]* | +0.018 [+0.015, +0.021]* | +0.017 [+0.014, +0.021]* | +0.017 [+0.014, +0.021]* | +0.017 [+0.014, +0.021]* | +0.017 [+0.014, +0.021]* | +0.017 [+0.014, +0.021]* | +0.017 [+0.014, +0.021]* |
| MLP place (98 movies) | +0.001 [-0.007, +0.009] | +0.001 [-0.007, +0.009] | +0.000 [-0.007, +0.008] | +0.001 [-0.007, +0.008] | +0.001 [-0.007, +0.008] | +0.001 [-0.007, +0.008] | +0.001 [-0.007, +0.008] | +0.001 [-0.007, +0.008] |

The gain is the same at every near-identical cutoff (MLP DINO +0.010 to +0.011, Qwen +0.017 to +0.018, CLIP +0.014 to +0.015, DINO+CLIP +0.012).
So it does not come from the few look-alike negatives, it is spread over ordinary different-scene pairs.
Place shows no change at any cutoff (+0.000 to +0.001).

## 2. Same-scene pairs by shot gap inside the scene, recall

| model | gap_1-2 | gap_3-7 | gap_8-20 | gap_21+ |
|---|---|---|---|---|
| MLP DINO | -0.007 [-0.016, +0.001] | -0.005 [-0.014, +0.004] | +0.006 [-0.004, +0.016] | -0.015 [-0.032, +0.002] |
| MLP CLIP | +0.044 [+0.034, +0.053]* | +0.041 [+0.030, +0.051]* | +0.044 [+0.033, +0.055]* | +0.038 [+0.013, +0.062]* |
| MLP DINO+CLIP | +0.008 [+0.002, +0.014]* | +0.007 [-0.002, +0.016] | +0.005 [-0.005, +0.015] | -0.016 [-0.037, +0.003] |
| MLP Qwen emb. | -0.012 [-0.018, -0.006]* | -0.023 [-0.034, -0.014]* | -0.021 [-0.033, -0.009]* | -0.015 [-0.035, +0.005] |
| MLP place (98 movies) | +0.099 [+0.078, +0.120]* | +0.115 [+0.091, +0.136]* | +0.127 [+0.098, +0.157]* | +0.114 [+0.070, +0.154]* |

Recall changes are mixed: CLIP (+0.038 to +0.044) and place (+0.099 to +0.127) rise at every gap, Qwen falls by 0.012 to 0.023 at 1 to 20 shots (CI below 0), DINO is within noise.
Each model's cutoff is refit on val, and place gains 0.10 recall while its balanced accuracy is unchanged and Qwen loses recall while its accuracy rises, which is consistent with the cutoff moving, so recall alone does not show which pairs became easier.
The 21 or more shots bin did not improve for DINO, DINO+CLIP or Qwen (CIs include 0), so the distance effect remains.

## 2. Same-scene pairs by scene length, recall

| model | len_2-3 | len_4-9 | len_10-29 | len_30+ |
|---|---|---|---|---|
| MLP DINO | -0.013 [-0.030, +0.003] | -0.006 [-0.015, +0.002] | +0.001 [-0.006, +0.008] | -0.007 [-0.018, +0.004] |
| MLP CLIP | +0.034 [+0.018, +0.051]* | +0.044 [+0.033, +0.055]* | +0.045 [+0.035, +0.055]* | +0.040 [+0.025, +0.056]* |
| MLP DINO+CLIP | -0.006 [-0.017, +0.004] | +0.011 [+0.003, +0.019]* | +0.005 [-0.002, +0.013] | +0.004 [-0.007, +0.016] |
| MLP Qwen emb. | -0.020 [-0.032, -0.008]* | -0.018 [-0.027, -0.008]* | -0.013 [-0.022, -0.004]* | -0.024 [-0.038, -0.011]* |
| MLP place (98 movies) | +0.071 [+0.046, +0.101]* | +0.104 [+0.087, +0.121]* | +0.121 [+0.105, +0.135]* | +0.123 [+0.092, +0.154]* |

Same pattern by scene length: CLIP (+0.034 to +0.045) and place (+0.071 to +0.123) rise at every length, Qwen falls by 0.013 to 0.024 at every length, DINO is within noise and DINO+CLIP only moves at 4 to 9 shots (+0.011).
These look like moves along each model's ROC curve more than evidence about long scenes.
Balanced accuracy, which does not depend on where the cutoff sits, improved for the same models in the overall table.

## 2. Same-scene pairs by color-histogram similarity, recall

| model | sim_lt0.3 | sim_0.3-0.5 | sim_0.5-0.7 | sim_ge0.7 |
|---|---|---|---|---|
| MLP DINO | -0.013 [-0.024, -0.001]* | -0.010 [-0.019, -0.000]* | +0.002 [-0.006, +0.010] | +0.000 [-0.006, +0.005] |
| MLP CLIP | +0.034 [+0.021, +0.047]* | +0.044 [+0.033, +0.056]* | +0.051 [+0.040, +0.061]* | +0.025 [+0.012, +0.037]* |
| MLP DINO+CLIP | +0.009 [-0.006, +0.023] | +0.002 [-0.007, +0.011] | +0.009 [+0.001, +0.017]* | +0.002 [-0.004, +0.008] |
| MLP Qwen emb. | -0.033 [-0.047, -0.017]* | -0.023 [-0.030, -0.017]* | -0.009 [-0.018, -0.001]* | -0.004 [-0.011, +0.002] |
| MLP place (98 movies) | +0.133 [+0.107, +0.158]* | +0.139 [+0.120, +0.159]* | +0.091 [+0.067, +0.110]* | +0.021 [+0.008, +0.036]* |

Recall on color-dissimilar pairs (histogram similarity below 0.3) moves with the cutoff as well: place +0.133 and CLIP +0.034 up, Qwen -0.033 and DINO -0.013 down.
Qwen and DINO lose recall there while gaining balanced accuracy overall, which is consistent with better rejection of different-scene pairs and not with finding the hard same-scene ones.
The color-similarity gap is not closed: recall below 0.3 is still 0.392 for MLP DINO and 0.538 for MLP Qwen (after-fallback table).

## 2. Shot scale of the two shots, balanced accuracy

| model | boxes_both | scale_wide+wide | scale_wide+medium | scale_wide+close | scale_medium+medium | scale_medium+close | scale_close+close | scale_same | scale_diff |
|---|---|---|---|---|---|---|---|---|---|
| MLP DINO | +0.014 [+0.008, +0.020]* | +0.009 [-0.012, +0.030] | +0.008 [-0.003, +0.020] | +0.013 [-0.002, +0.029] | +0.022 [+0.008, +0.041]* | +0.014 [-0.000, +0.029] | +0.025 [+0.010, +0.040]* | +0.019 [+0.008, +0.030]* | +0.011 [+0.004, +0.019]* |
| MLP CLIP | +0.018 [+0.011, +0.025]* | +0.007 [-0.008, +0.022] | +0.023 [+0.009, +0.036]* | +0.023 [+0.007, +0.039]* | +0.020 [+0.002, +0.036]* | +0.014 [-0.000, +0.028] | +0.018 [+0.004, +0.031]* | +0.016 [+0.005, +0.026]* | +0.020 [+0.010, +0.029]* |
| MLP DINO+CLIP | +0.011 [+0.003, +0.017]* | +0.000 [-0.013, +0.012] | +0.011 [-0.001, +0.023] | +0.016 [-0.003, +0.036] | +0.021 [+0.001, +0.042]* | +0.012 [+0.000, +0.025]* | +0.007 [-0.007, +0.020] | +0.010 [+0.000, +0.018] | +0.013 [+0.003, +0.021]* |
| MLP Qwen emb. | +0.023 [+0.019, +0.028]* | +0.026 [+0.010, +0.041]* | +0.018 [+0.006, +0.031]* | +0.019 [+0.007, +0.030]* | +0.029 [+0.011, +0.047]* | +0.026 [+0.013, +0.041]* | +0.028 [+0.013, +0.044]* | +0.028 [+0.019, +0.035]* | +0.021 [+0.014, +0.028]* |
| MLP place (98 movies) | -0.009 [-0.024, +0.005] | -0.042 [-0.072, -0.001]* | -0.017 [-0.053, +0.011] | +0.012 [-0.029, +0.040] | +0.047 [+0.021, +0.078]* | -0.004 [-0.040, +0.032] | -0.025 [-0.077, +0.045] | -0.013 [-0.034, +0.006] | -0.005 [-0.029, +0.014] |

Balanced accuracy rises in most cells: Qwen +0.018 to +0.029 in every cell (CIs clear of 0), CLIP +0.007 to +0.023, DINO +0.008 to +0.025, though many single cells of DINO and DINO+CLIP are inside the noise.
The weak wide+close cell did not gain more than the rest for DINO (+0.013, CI -0.002 to +0.029, against +0.019 for same-scale pairs), so the scale mismatch effect stays.
Place (98 movies, small cells) moves in both directions and is noise.

## 2. People in view (img_1 boxes), balanced accuracy

| model | people_1+1 | people_1+2 | people_1+3 | people_2+2 | people_2+3 | people_3+3 |
|---|---|---|---|---|---|---|
| MLP DINO | +0.015 [+0.005, +0.025]* | +0.017 [+0.004, +0.028]* | +0.011 [-0.004, +0.025] | +0.015 [-0.005, +0.035] | +0.008 [-0.015, +0.034] | -0.004 [-0.033, +0.029] |
| MLP CLIP | +0.018 [+0.006, +0.028]* | +0.021 [+0.009, +0.032]* | +0.014 [-0.000, +0.028] | +0.017 [-0.001, +0.035] | +0.028 [-0.002, +0.062] | +0.008 [-0.027, +0.042] |
| MLP DINO+CLIP | +0.006 [-0.004, +0.015] | +0.022 [+0.009, +0.035]* | -0.006 [-0.021, +0.009] | +0.017 [-0.000, +0.032] | +0.016 [-0.000, +0.032] | +0.019 [-0.000, +0.041] |
| MLP Qwen emb. | +0.035 [+0.026, +0.045]* | +0.023 [+0.013, +0.033]* | +0.004 [-0.011, +0.019] | +0.021 [-0.001, +0.041] | +0.013 [-0.003, +0.028] | +0.036 [+0.007, +0.070]* |
| MLP place (98 movies) | -0.030 [-0.052, +0.000] | +0.020 [-0.031, +0.065] | -0.012 [-0.050, +0.023] | +0.035 [+0.006, +0.077]* | +0.018 [-0.029, +0.064] | -0.037 [-0.068, +0.000] |

Gains are positive in most cells but only the larger ones are clear: pairs with one person in both shots gain +0.015 (DINO), +0.018 (CLIP) and +0.035 (Qwen), while the small cells with three or more people have CIs that include 0.
No pattern with the number of people appears, as before.
Place cells (a few hundred pairs) swing between -0.037 and +0.035.

# Part 3. Centering ablation


Test movies (64). Each cell: difference between the two versions of the same model family on identical pairs, 95% CI from resampling test movies 1000 times, `*` = CI excludes 0. MLP rows are 5-seed ensembles. Place is on its own 98 movies.

## 3. Overall and negative tier, balanced accuracy

| model | all | neighbor | far | other_movie |
|---|---|---|---|---|
| MLP DINO | +0.006 [+0.003, +0.009]* | +0.003 [-0.002, +0.007] | +0.009 [+0.005, +0.013]* | -0.027 [-0.033, -0.020]* |
| MLP CLIP | +0.007 [+0.002, +0.012]* | +0.001 [-0.004, +0.007] | +0.012 [+0.006, +0.019]* | -0.052 [-0.061, -0.042]* |
| MLP DINO+CLIP | +0.006 [+0.002, +0.010]* | +0.004 [-0.001, +0.008] | +0.009 [+0.005, +0.013]* | -0.041 [-0.048, -0.034]* |
| MLP Qwen emb. | +0.002 [-0.003, +0.006] | -0.002 [-0.006, +0.004] | +0.005 [-0.000, +0.010] | -0.045 [-0.053, -0.036]* |
| MLP place (98 movies) | +0.016 [+0.008, +0.025]* | +0.017 [+0.006, +0.029]* | +0.015 [+0.005, +0.025]* | -0.036 [-0.058, -0.013]* |

Per-movie centering adds +0.006 (DINO, DINO+CLIP), +0.007 (CLIP) and +0.016 (place, own pairs) balanced accuracy, all with CIs clear of 0; Qwen gains +0.002 and cannot be told from 0.
The gain sits on far negatives (+0.009 DINO, +0.012 CLIP) and not on neighbor negatives (+0.003 and +0.001, CIs include 0), so centering does not help the hard tier.
Other-movie accuracy drops by 0.027 to 0.052 for every family, consistent with centering removing a movie-wide style that made pairs from different movies easy to separate.

## 3. Near-identical different-scene pairs removed, balanced accuracy

| model | ni_0.60 | ni_0.65 | ni_0.70 | ni_0.75 | ni_0.80 | ni_0.85 | ni_0.90 | ni_0.95 |
|---|---|---|---|---|---|---|---|---|
| MLP DINO | +0.005 [+0.002, +0.009]* | +0.006 [+0.003, +0.009]* | +0.006 [+0.003, +0.009]* | +0.006 [+0.003, +0.009]* | +0.006 [+0.003, +0.009]* | +0.006 [+0.003, +0.009]* | +0.006 [+0.003, +0.009]* | +0.006 [+0.003, +0.009]* |
| MLP CLIP | +0.006 [+0.002, +0.011]* | +0.007 [+0.002, +0.012]* | +0.007 [+0.002, +0.012]* | +0.007 [+0.002, +0.012]* | +0.007 [+0.002, +0.012]* | +0.007 [+0.002, +0.012]* | +0.007 [+0.002, +0.012]* | +0.007 [+0.002, +0.012]* |
| MLP DINO+CLIP | +0.005 [+0.002, +0.009]* | +0.006 [+0.002, +0.010]* | +0.006 [+0.002, +0.010]* | +0.006 [+0.002, +0.010]* | +0.006 [+0.002, +0.010]* | +0.006 [+0.002, +0.010]* | +0.006 [+0.002, +0.010]* | +0.006 [+0.002, +0.010]* |
| MLP Qwen emb. | +0.001 [-0.003, +0.005] | +0.001 [-0.003, +0.005] | +0.001 [-0.003, +0.006] | +0.002 [-0.003, +0.006] | +0.002 [-0.003, +0.006] | +0.002 [-0.003, +0.006] | +0.002 [-0.003, +0.006] | +0.002 [-0.003, +0.006] |
| MLP place (98 movies) | +0.017 [+0.008, +0.026]* | +0.017 [+0.008, +0.026]* | +0.017 [+0.008, +0.026]* | +0.016 [+0.008, +0.025]* | +0.016 [+0.008, +0.025]* | +0.016 [+0.008, +0.025]* | +0.016 [+0.008, +0.025]* | +0.016 [+0.008, +0.025]* |

The centering gain is the same at every near-identical cutoff: +0.005 to +0.007 for DINO, CLIP and DINO+CLIP, +0.016 to +0.017 for place, +0.001 to +0.002 for Qwen (not clear of 0).
So centering does not work through the look-alike negatives either.
Qwen shows no effect at any cutoff.

## 3. Same-scene pairs by shot gap inside the scene, recall

| model | gap_1-2 | gap_3-7 | gap_8-20 | gap_21+ |
|---|---|---|---|---|
| MLP DINO | +0.020 [+0.007, +0.032]* | +0.019 [+0.004, +0.033]* | +0.010 [-0.007, +0.026] | -0.010 [-0.039, +0.020] |
| MLP CLIP | +0.012 [-0.003, +0.027] | +0.009 [-0.007, +0.025] | +0.003 [-0.020, +0.026] | -0.011 [-0.044, +0.024] |
| MLP DINO+CLIP | -0.004 [-0.016, +0.008] | -0.006 [-0.020, +0.008] | -0.013 [-0.033, +0.009] | -0.008 [-0.029, +0.013] |
| MLP Qwen emb. | -0.001 [-0.013, +0.011] | +0.004 [-0.009, +0.017] | -0.000 [-0.018, +0.017] | -0.011 [-0.036, +0.014] |
| MLP place (98 movies) | -0.078 [-0.103, -0.053]* | -0.105 [-0.131, -0.079]* | -0.119 [-0.146, -0.093]* | -0.090 [-0.148, -0.042]* |

Recall effects are small and mostly inside the noise for DINO, CLIP, DINO+CLIP and Qwen; only DINO at 1 to 2 shots (+0.020) and 3 to 7 shots (+0.019) is clear of 0.
The 21 or more shots bin is flat or lower for those four (-0.008 to -0.011, all inside the noise), so centering does not help the far-apart same-scene pairs.
Place recall falls by 0.078 to 0.119 at every gap while its balanced accuracy rises, which is consistent with a cutoff move.

## 3. Same-scene pairs by scene length, recall

| model | len_2-3 | len_4-9 | len_10-29 | len_30+ |
|---|---|---|---|---|
| MLP DINO | +0.034 [+0.013, +0.056]* | +0.022 [+0.010, +0.034]* | +0.011 [-0.004, +0.025] | +0.003 [-0.017, +0.022] |
| MLP CLIP | +0.031 [+0.007, +0.056]* | +0.004 [-0.015, +0.022] | +0.013 [-0.005, +0.031] | -0.009 [-0.032, +0.013] |
| MLP DINO+CLIP | +0.022 [+0.003, +0.042]* | -0.011 [-0.025, +0.003] | -0.009 [-0.023, +0.006] | -0.013 [-0.030, +0.004] |
| MLP Qwen emb. | +0.011 [-0.007, +0.029] | +0.004 [-0.010, +0.017] | -0.007 [-0.021, +0.007] | +0.000 [-0.016, +0.016] |
| MLP place (98 movies) | -0.062 [-0.094, -0.035]* | -0.087 [-0.121, -0.053]* | -0.114 [-0.150, -0.084]* | -0.096 [-0.118, -0.076]* |

Same picture by scene length: DINO +0.034 and +0.022 (2 to 3 and 4 to 9 shots), CLIP +0.031 and DINO+CLIP +0.022 at 2 to 3 shots, nothing clear at 30 or more shots.
So centering helps recall in short scenes a little and in long scenes not at all.
Place recall falls by 0.062 to 0.114 at every length, again consistent with its cutoff moving.

## 3. Same-scene pairs by color-histogram similarity, recall

| model | sim_lt0.3 | sim_0.3-0.5 | sim_0.5-0.7 | sim_ge0.7 |
|---|---|---|---|---|
| MLP DINO | +0.027 [+0.007, +0.047]* | +0.020 [+0.004, +0.037]* | +0.012 [-0.002, +0.027] | +0.000 [-0.011, +0.010] |
| MLP CLIP | +0.023 [-0.002, +0.049] | +0.011 [-0.006, +0.029] | -0.002 [-0.024, +0.018] | +0.006 [-0.010, +0.023] |
| MLP DINO+CLIP | -0.008 [-0.030, +0.015] | -0.003 [-0.020, +0.015] | -0.011 [-0.026, +0.004] | -0.004 [-0.016, +0.007] |
| MLP Qwen emb. | +0.002 [-0.021, +0.024] | +0.006 [-0.008, +0.021] | -0.005 [-0.017, +0.008] | -0.005 [-0.018, +0.007] |
| MLP place (98 movies) | -0.134 [-0.170, -0.094]* | -0.117 [-0.149, -0.088]* | -0.071 [-0.096, -0.049]* | -0.012 [-0.024, +0.000] |

DINO recall on color-dissimilar pairs rises by +0.027 (similarity below 0.3) and +0.020 (0.3 to 0.5), the only clear gains outside place; CLIP, DINO+CLIP and Qwen are inside the noise.
Even where centering could help most, same-scene pairs that differ in color, the gain is at most +0.027.
Place recall falls by 0.134, 0.117 and 0.071 in the first three bins, consistent with a cutoff move since its accuracy rose.

## 3. Shot scale of the two shots, balanced accuracy

| model | boxes_both | scale_wide+wide | scale_wide+medium | scale_wide+close | scale_medium+medium | scale_medium+close | scale_close+close | scale_same | scale_diff |
|---|---|---|---|---|---|---|---|---|---|
| MLP DINO | +0.002 [-0.004, +0.009] | +0.016 [-0.003, +0.038] | +0.011 [-0.003, +0.027] | +0.007 [-0.010, +0.027] | -0.014 [-0.032, +0.004] | +0.002 [-0.011, +0.015] | -0.016 [-0.031, -0.002]* | -0.006 [-0.014, +0.004] | +0.007 [-0.002, +0.015] |
| MLP CLIP | +0.006 [-0.004, +0.017] | +0.001 [-0.021, +0.021] | +0.005 [-0.018, +0.030] | +0.013 [-0.012, +0.032] | +0.015 [-0.010, +0.042] | -0.002 [-0.020, +0.016] | +0.008 [-0.015, +0.034] | +0.008 [-0.009, +0.024] | +0.005 [-0.004, +0.015] |
| MLP DINO+CLIP | +0.008 [+0.001, +0.018]* | +0.019 [+0.005, +0.034]* | +0.004 [-0.017, +0.026] | +0.005 [-0.018, +0.029] | +0.011 [-0.008, +0.031] | -0.000 [-0.015, +0.014] | +0.014 [-0.002, +0.030] | +0.014 [+0.005, +0.025]* | +0.004 [-0.006, +0.015] |
| MLP Qwen emb. | +0.000 [-0.009, +0.011] | -0.008 [-0.030, +0.012] | +0.009 [-0.007, +0.028] | +0.004 [-0.016, +0.025] | -0.010 [-0.032, +0.010] | -0.006 [-0.021, +0.005] | +0.004 [-0.014, +0.024] | -0.004 [-0.017, +0.009] | +0.002 [-0.007, +0.013] |
| MLP place (98 movies) | +0.010 [-0.006, +0.029] | +0.006 [-0.023, +0.041] | +0.037 [-0.004, +0.070] | -0.002 [-0.038, +0.040] | -0.005 [-0.061, +0.044] | -0.005 [-0.041, +0.034] | +0.016 [-0.050, +0.094] | +0.006 [-0.021, +0.034] | +0.013 [-0.009, +0.035] |

Almost all cells are inside the noise; the clear ones are DINO+CLIP on boxes_both (+0.008), wide+wide (+0.019) and same-scale pairs (+0.014), and DINO on close+close (-0.016).
Wide+close, the weak cell for the DINO features, does not change (DINO +0.007, DINO+CLIP +0.005, Qwen +0.004).
Place cells are small and noisy.

## 3. People in view (img_1 boxes), balanced accuracy

| model | people_1+1 | people_1+2 | people_1+3 | people_2+2 | people_2+3 | people_3+3 |
|---|---|---|---|---|---|---|
| MLP DINO | -0.007 [-0.019, +0.003] | -0.001 [-0.014, +0.013] | +0.019 [+0.001, +0.039]* | +0.008 [-0.011, +0.032] | +0.003 [-0.022, +0.030] | +0.032 [-0.001, +0.073] |
| MLP CLIP | +0.003 [-0.012, +0.020] | +0.012 [-0.002, +0.029] | +0.007 [-0.015, +0.029] | +0.015 [-0.011, +0.042] | +0.005 [-0.023, +0.038] | -0.037 [-0.080, +0.007] |
| MLP DINO+CLIP | +0.004 [-0.007, +0.016] | +0.003 [-0.009, +0.017] | +0.018 [-0.002, +0.039] | +0.009 [-0.011, +0.037] | +0.027 [+0.006, +0.053]* | +0.003 [-0.026, +0.031] |
| MLP Qwen emb. | -0.003 [-0.019, +0.014] | +0.002 [-0.014, +0.016] | +0.013 [-0.002, +0.028] | +0.001 [-0.023, +0.026] | +0.005 [-0.017, +0.028] | -0.057 [-0.100, -0.016]* |
| MLP place (98 movies) | +0.022 [-0.010, +0.051] | -0.006 [-0.058, +0.047] | +0.005 [-0.038, +0.057] | +0.036 [-0.013, +0.110] | -0.018 [-0.057, +0.016] | +0.018 [-0.046, +0.061] |

No consistent effect: the clear cells are DINO +0.019 (1 and 3 or more people), DINO+CLIP +0.027 (2 and 3 or more) and Qwen -0.057 (3 and 3 or more), all on cells of a few hundred pairs.
Three clear cells out of 30 is about what chance gives at 95% intervals.
Centering is not a lever for the people count.

## 3. Centering models against the zero-shot VLM

Paired balanced accuracy, `_fbc` minus VLM (all pairs): DINO +0.004 [-0.004, +0.011], CLIP -0.033 [-0.039, -0.026]*, DINO+CLIP +0.014 [+0.007, +0.020]*, Qwen +0.014 [+0.008, +0.020]*, place (own pairs) -0.006 [-0.019, +0.006].
Source: `results/eval_fbc_test_vs_vlm.csv`.

## 4. Update after task 8: shot scale and people count with detector boxes

The shot-scale and people-count tables above use MovieNet `img_1` boxes (27% of pairs). `results/eval_det_slices.md` repeats them with Faster R-CNN boxes (79% of test pairs,
26,280 with boxes on both shots) for the `_fb` models and the VLM. Two readings change: wide+close is the lowest shot-scale cell for every model including Qwen (0.736) and the
VLM (0.730), and pairs with many people on both shots are easiest for Qwen and the VLM (3+3 0.775 and 0.776 against 1+1 0.730 and 0.726). The person blackout ablation is in `results/blackout.md`.
