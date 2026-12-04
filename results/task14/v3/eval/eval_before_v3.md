# Task 14: evaluation before the fallbacks with DINOv3 (test)

Test movies (64), all pairs of the main set. Cutoffs are fit on val only. Cells: value (±half-width of the 95% CI from resampling test movies 1000 times). MLP rows are the mean logit of 5 seeds. `*` on a difference means the CI excludes 0.

## Overall and negative tier, balanced accuracy

Positives against all negatives, against neighbor-scene negatives, against far negatives, and the reference other-movie negatives (the VLM was not scored on those).

| model | all (n=33268) | neighbor (n=24942) | far (n=24960) | other_movie (n=19834) |
|---|---|---|---|---|
| DINOv3 cosine | 0.695 (±0.008) | 0.676 (±0.010) | 0.715 (±0.008) | 0.776 (±0.012) |
| histogram | 0.680 (±0.010) | 0.657 (±0.010) | 0.703 (±0.010) | 0.777 (±0.014) |
| zero-shot VLM | 0.739 (±0.009) | 0.710 (±0.011) | 0.768 (±0.009) |  |
| MLP DINOv3 | 0.750 (±0.010) | 0.720 (±0.012) | 0.779 (±0.009) | 0.847 (±0.010) |
| MLP CLIP | 0.685 (±0.008) | 0.663 (±0.010) | 0.707 (±0.009) | 0.793 (±0.010) |
| MLP DINOv3+CLIP | 0.752 (±0.009) | 0.723 (±0.012) | 0.781 (±0.009) | 0.836 (±0.010) |
| MLP Qwen emb. | 0.734 (±0.009) | 0.706 (±0.011) | 0.762 (±0.010) | 0.851 (±0.010) |
| MLP place (98 movies) | 0.703 (±0.015) | 0.679 (±0.019) | 0.729 (±0.014) | 0.781 (±0.021) |

Before the fallbacks, the plain DINOv3 MLPs already beat the zero-shot VLM: MLP DINOv3+CLIP 0.752 and MLP DINOv3 0.750 against 0.739; MLP Qwen is 0.734, the place MLP 0.703 (own 98 movies), MLP CLIP 0.685.
DINOv3 cosine (0.695) is above the histogram (0.680); with DINO v1 the cosine was below the histogram (0.673).
Neighbor-scene negatives are the hardest tier for every model (MLP DINOv3+CLIP 0.723 neighbor, 0.781 far, 0.836 other-movie).

## Overall and negative tier, ROC-AUC

Same pairs, threshold free.

| model | all (n=33268) | neighbor (n=24942) | far (n=24960) |
|---|---|---|---|
| DINOv3 cosine | 0.759 (±0.011) | 0.738 (±0.013) | 0.779 (±0.011) |
| histogram | 0.742 (±0.011) | 0.715 (±0.012) | 0.770 (±0.012) |
| zero-shot VLM | 0.816 (±0.010) | 0.780 (±0.012) | 0.851 (±0.009) |
| MLP DINOv3 | 0.828 (±0.010) | 0.795 (±0.014) | 0.861 (±0.009) |
| MLP CLIP | 0.757 (±0.010) | 0.727 (±0.012) | 0.788 (±0.010) |
| MLP DINOv3+CLIP | 0.833 (±0.010) | 0.798 (±0.014) | 0.866 (±0.009) |
| MLP Qwen emb. | 0.812 (±0.010) | 0.781 (±0.013) | 0.844 (±0.009) |
| MLP place (98 movies) | 0.775 (±0.017) | 0.740 (±0.024) | 0.812 (±0.014) |

By AUC MLP DINOv3+CLIP (0.833) and MLP DINOv3 (0.828) are above the VLM (0.816), MLP Qwen (0.812) is level with it.
The order is the same by AUC and by balanced accuracy for every model.
Neighbor AUC is 0.068 below far AUC for MLP DINOv3+CLIP (0.798 against 0.866).

## Near-identical different-scene pairs removed, balanced accuracy

Column = histogram-similarity cutoff above which a different-scene pair counts as near-identical and is dropped. The whole sweep is shown, no cutoff is chosen.

| model | ni_0.60 (n=32388) | ni_0.65 (n=32815) | ni_0.70 (n=33069) | ni_0.75 (n=33185) | ni_0.80 (n=33241) | ni_0.85 (n=33259) | ni_0.90 (n=33265) | ni_0.95 (n=33268) |
|---|---|---|---|---|---|---|---|---|
| DINOv3 cosine | 0.705 (±0.008) | 0.701 (±0.008) | 0.698 (±0.008) | 0.697 (±0.008) | 0.696 (±0.008) | 0.696 (±0.008) | 0.696 (±0.008) | 0.695 (±0.008) |
| histogram | 0.699 (±0.010) | 0.690 (±0.010) | 0.684 (±0.010) | 0.682 (±0.010) | 0.680 (±0.009) | 0.680 (±0.010) | 0.680 (±0.010) | 0.680 (±0.010) |
| zero-shot VLM | 0.748 (±0.009) | 0.744 (±0.009) | 0.741 (±0.009) | 0.740 (±0.009) | 0.739 (±0.009) | 0.739 (±0.009) | 0.739 (±0.009) | 0.739 (±0.009) |
| MLP DINOv3 | 0.758 (±0.009) | 0.755 (±0.010) | 0.752 (±0.009) | 0.751 (±0.009) | 0.750 (±0.010) | 0.750 (±0.010) | 0.750 (±0.010) | 0.750 (±0.010) |
| MLP CLIP | 0.692 (±0.008) | 0.689 (±0.008) | 0.687 (±0.008) | 0.686 (±0.008) | 0.685 (±0.008) | 0.685 (±0.008) | 0.685 (±0.008) | 0.685 (±0.008) |
| MLP DINOv3+CLIP | 0.761 (±0.009) | 0.758 (±0.009) | 0.755 (±0.009) | 0.753 (±0.009) | 0.753 (±0.009) | 0.752 (±0.009) | 0.752 (±0.009) | 0.752 (±0.009) |
| MLP Qwen emb. | 0.741 (±0.009) | 0.739 (±0.009) | 0.736 (±0.009) | 0.735 (±0.009) | 0.735 (±0.009) | 0.734 (±0.009) | 0.734 (±0.009) | 0.734 (±0.009) |
| MLP place (98 movies) | 0.713 (±0.016) | 0.709 (±0.016) | 0.706 (±0.015) | 0.705 (±0.015) | 0.704 (±0.015) | 0.703 (±0.015) | 0.703 (±0.015) | 0.703 (±0.015) |

Dropping the near-identical negatives at cutoff 0.60 (880 negatives removed) raises balanced accuracy by 0.007 to 0.010 for every scorer except the histogram itself (+0.019, it defines the flag).
From 0.80 upward 27 or fewer negatives are flagged and the numbers stop moving.
The order of the models is unchanged, except that the histogram passes MLP CLIP at cutoffs 0.60 and 0.65 (0.699 against 0.692, 0.690 against 0.689), which is circular.

## Same-scene pairs by shot gap inside the scene, recall

Share of same-scene pairs called same, by the number of shots between the two frames.

| model | gap_1-2 (n=7088) | gap_3-7 (n=5379) | gap_8-20 (n=3026) | gap_21+ (n=1141) |
|---|---|---|---|---|
| DINOv3 cosine | 0.634 (±0.025) | 0.603 (±0.028) | 0.591 (±0.034) | 0.509 (±0.049) |
| histogram | 0.686 (±0.030) | 0.663 (±0.032) | 0.643 (±0.034) | 0.550 (±0.050) |
| zero-shot VLM | 0.715 (±0.019) | 0.669 (±0.025) | 0.637 (±0.030) | 0.518 (±0.042) |
| MLP DINOv3 | 0.793 (±0.015) | 0.749 (±0.017) | 0.689 (±0.025) | 0.614 (±0.043) |
| MLP CLIP | 0.667 (±0.019) | 0.613 (±0.021) | 0.560 (±0.024) | 0.475 (±0.046) |
| MLP DINOv3+CLIP | 0.755 (±0.017) | 0.703 (±0.018) | 0.642 (±0.026) | 0.543 (±0.045) |
| MLP Qwen emb. | 0.814 (±0.014) | 0.760 (±0.017) | 0.704 (±0.026) | 0.621 (±0.043) |
| MLP place (98 movies) | 0.713 (±0.029) | 0.639 (±0.028) | 0.580 (±0.059) | 0.485 (±0.073) |

Recall falls with the shot gap: MLP DINOv3 0.793 at 1 to 2 shots and 0.614 at 21 or more, MLP Qwen 0.814 to 0.621, MLP DINOv3+CLIP 0.755 to 0.543, VLM 0.715 to 0.518.
The learned models lose 0.18 to 0.23 between the closest and the farthest bin, the VLM 0.197.
Recall moves with each model's cutoff (plain MLP DINOv3+CLIP has lower recall than MLP DINOv3 in every bin at higher balanced accuracy), so compare models on balanced accuracy.

## Same-scene pairs by scene length, recall

Share of same-scene pairs called same, by the number of shots in the scene.

| model | len_2-3 (n=1869) | len_4-9 (n=5437) | len_10-29 (n=6258) | len_30+ (n=3070) |
|---|---|---|---|---|
| DINOv3 cosine | 0.587 (±0.041) | 0.600 (±0.026) | 0.634 (±0.028) | 0.581 (±0.037) |
| histogram | 0.648 (±0.041) | 0.665 (±0.033) | 0.687 (±0.029) | 0.611 (±0.039) |
| zero-shot VLM | 0.706 (±0.027) | 0.690 (±0.025) | 0.681 (±0.023) | 0.605 (±0.035) |
| MLP DINOv3 | 0.798 (±0.028) | 0.763 (±0.018) | 0.754 (±0.019) | 0.677 (±0.029) |
| MLP CLIP | 0.687 (±0.036) | 0.645 (±0.022) | 0.603 (±0.020) | 0.553 (±0.033) |
| MLP DINOv3+CLIP | 0.751 (±0.031) | 0.726 (±0.018) | 0.709 (±0.019) | 0.621 (±0.030) |
| MLP Qwen emb. | 0.822 (±0.023) | 0.787 (±0.016) | 0.758 (±0.020) | 0.696 (±0.033) |
| MLP place (98 movies) | 0.739 (±0.042) | 0.687 (±0.030) | 0.627 (±0.038) | 0.567 (±0.047) |

Recall is lower in long scenes: MLP DINOv3 0.798 at 2 to 3 shots and 0.677 at 30 or more, MLP Qwen 0.822 to 0.696, MLP DINOv3+CLIP 0.751 to 0.621, VLM 0.706 to 0.605.
The drop is 0.10 to 0.17 (the place MLP drops most, 0.172, on its own pairs); DINOv3 cosine has no trend.

## Same-scene pairs by color-histogram similarity, recall

Share of same-scene pairs called same, by HSV similarity of the pair (the histogram row is circular).

| model | sim_lt0.3 (n=2871) | sim_0.3-0.5 (n=5544) | sim_0.5-0.7 (n=5978) | sim_ge0.7 (n=2241) |
|---|---|---|---|---|
| DINOv3 cosine | 0.282 (±0.029) | 0.492 (±0.031) | 0.746 (±0.016) | 0.942 (±0.014) |
| histogram | 0.000 (±0.000) | 0.502 (±0.016) | 1.000 (±0.000) | 1.000 (±0.000) |
| zero-shot VLM | 0.401 (±0.034) | 0.584 (±0.027) | 0.782 (±0.020) | 0.949 (±0.015) |
| MLP DINOv3 | 0.498 (±0.028) | 0.682 (±0.023) | 0.848 (±0.014) | 0.963 (±0.012) |
| MLP CLIP | 0.422 (±0.032) | 0.545 (±0.023) | 0.678 (±0.023) | 0.879 (±0.025) |
| MLP DINOv3+CLIP | 0.436 (±0.029) | 0.627 (±0.024) | 0.808 (±0.016) | 0.952 (±0.014) |
| MLP Qwen emb. | 0.571 (±0.036) | 0.716 (±0.023) | 0.830 (±0.020) | 0.950 (±0.015) |
| MLP place (98 movies) | 0.399 (±0.040) | 0.593 (±0.037) | 0.776 (±0.035) | 0.953 (±0.021) |

Recall depends strongly on color similarity: MLP DINOv3 0.498 below histogram similarity 0.3 and 0.963 above 0.7, VLM 0.401 and 0.949, DINOv3 cosine 0.282 and 0.942.
MLP Qwen holds up best below 0.3 (0.571); the histogram row is circular.

## Shot scale of the two shots, balanced accuracy

Largest person box share of the frame on img_1, cut at terciles of the train shots. Only pairs with boxes on both shots (about 27%), `boxes_both` is the reference for that subset.

| model | boxes_both (n=9151) | scale_wide+wide (n=1050) | scale_wide+medium (n=1844) | scale_wide+close (n=1685) | scale_medium+medium (n=1168) | scale_medium+close (n=1982) | scale_close+close (n=1422) | scale_same (n=3640) | scale_diff (n=5511) |
|---|---|---|---|---|---|---|---|---|---|
| DINOv3 cosine | 0.721 (±0.016) | 0.741 (±0.027) | 0.719 (±0.019) | 0.666 (±0.030) | 0.730 (±0.034) | 0.728 (±0.021) | 0.697 (±0.031) | 0.720 (±0.021) | 0.712 (±0.016) |
| histogram | 0.708 (±0.014) | 0.716 (±0.030) | 0.699 (±0.024) | 0.678 (±0.026) | 0.742 (±0.028) | 0.707 (±0.029) | 0.700 (±0.033) | 0.718 (±0.021) | 0.698 (±0.017) |
| zero-shot VLM | 0.758 (±0.013) | 0.773 (±0.022) | 0.778 (±0.024) | 0.741 (±0.027) | 0.769 (±0.020) | 0.748 (±0.024) | 0.726 (±0.025) | 0.754 (±0.018) | 0.757 (±0.017) |
| MLP DINOv3 | 0.771 (±0.015) | 0.772 (±0.025) | 0.765 (±0.019) | 0.723 (±0.032) | 0.790 (±0.025) | 0.777 (±0.021) | 0.777 (±0.026) | 0.780 (±0.018) | 0.759 (±0.015) |
| MLP CLIP | 0.694 (±0.014) | 0.734 (±0.028) | 0.685 (±0.026) | 0.655 (±0.023) | 0.696 (±0.023) | 0.688 (±0.027) | 0.689 (±0.031) | 0.705 (±0.018) | 0.681 (±0.017) |
| MLP DINOv3+CLIP | 0.777 (±0.013) | 0.792 (±0.025) | 0.765 (±0.021) | 0.723 (±0.027) | 0.809 (±0.027) | 0.781 (±0.017) | 0.776 (±0.026) | 0.792 (±0.021) | 0.761 (±0.013) |
| MLP Qwen emb. | 0.744 (±0.015) | 0.750 (±0.026) | 0.761 (±0.022) | 0.731 (±0.024) | 0.753 (±0.027) | 0.730 (±0.024) | 0.716 (±0.034) | 0.739 (±0.021) | 0.743 (±0.018) |
| MLP place (98 movies) | 0.741 (±0.022) | 0.759 (±0.062) | 0.720 (±0.060) | 0.718 (±0.037) | 0.765 (±0.061) | 0.728 (±0.036) | 0.722 (±0.069) | 0.749 (±0.038) | 0.726 (±0.024) |

Only 27% of pairs have MovieNet boxes on both shots (cells of about 1,000 to 2,000 pairs, CI half-width about 0.02 to 0.035).
Wide against close-up is the lowest of the six scale cells for MLP DINOv3 (0.723), MLP DINOv3+CLIP (0.723), MLP CLIP, the place MLP, DINOv3 cosine and the histogram; for the VLM and MLP Qwen close+close is lowest (0.726, 0.716).

## People in view (img_1 boxes), balanced accuracy

Number of person boxes per shot (3 means 3 or more), unordered pair of the two shots.

| model | people_1+1 (n=3306) | people_1+2 (n=2496) | people_1+3 (n=1383) | people_2+2 (n=764) | people_2+3 (n=785) | people_3+3 (n=417) |
|---|---|---|---|---|---|---|
| DINOv3 cosine | 0.710 (±0.020) | 0.716 (±0.024) | 0.685 (±0.027) | 0.775 (±0.025) | 0.735 (±0.038) | 0.712 (±0.040) |
| histogram | 0.706 (±0.025) | 0.709 (±0.022) | 0.673 (±0.033) | 0.737 (±0.032) | 0.720 (±0.035) | 0.676 (±0.061) |
| zero-shot VLM | 0.721 (±0.018) | 0.761 (±0.022) | 0.759 (±0.027) | 0.824 (±0.025) | 0.782 (±0.024) | 0.798 (±0.056) |
| MLP DINOv3 | 0.753 (±0.020) | 0.768 (±0.019) | 0.763 (±0.026) | 0.820 (±0.030) | 0.772 (±0.034) | 0.773 (±0.049) |
| MLP CLIP | 0.681 (±0.022) | 0.681 (±0.020) | 0.659 (±0.029) | 0.753 (±0.031) | 0.716 (±0.042) | 0.708 (±0.048) |
| MLP DINOv3+CLIP | 0.760 (±0.019) | 0.768 (±0.019) | 0.754 (±0.022) | 0.839 (±0.026) | 0.797 (±0.027) | 0.785 (±0.046) |
| MLP Qwen emb. | 0.706 (±0.021) | 0.740 (±0.018) | 0.756 (±0.022) | 0.785 (±0.036) | 0.788 (±0.032) | 0.765 (±0.051) |
| MLP place (98 movies) | 0.740 (±0.041) | 0.720 (±0.038) | 0.748 (±0.044) | 0.674 (±0.072) | 0.704 (±0.108) | 0.802 (±0.064) |

Cells hold 417 to 3,306 pairs, so most differences are inside the noise.
Two people on each shot is the highest cell for most models (MLP DINOv3+CLIP 0.839, VLM 0.824, MLP DINOv3 0.820); MLP Qwen peaks at 2+3 (0.788, against 0.785 at 2+2) and the place MLP at 3+3.

## Paired differences

Difference in balanced accuracy and AUC on identical pairs, both models scored on the same resampled movies. Place is compared on its own 98-movie pairs.

| model minus reference | reference | all, bal | neighbor, bal | far, bal | all, AUC |
|---|---|---|---|---|---|
| DINOv3 cosine | MLP DINOv3 | -0.054 [-0.060, -0.048]* | -0.044 [-0.051, -0.036]* | -0.064 [-0.071, -0.058]* | -0.069 [-0.075, -0.063]* |
| histogram | MLP DINOv3 | -0.070 [-0.078, -0.061]* | -0.063 [-0.072, -0.053]* | -0.076 [-0.085, -0.068]* | -0.086 [-0.094, -0.077]* |
| zero-shot VLM | MLP DINOv3 | -0.011 [-0.017, -0.004]* | -0.010 [-0.017, -0.003]* | -0.011 [-0.019, -0.004]* | -0.012 [-0.018, -0.007]* |
| MLP CLIP | MLP DINOv3 | -0.064 [-0.071, -0.058]* | -0.057 [-0.064, -0.050]* | -0.072 [-0.080, -0.064]* | -0.070 [-0.076, -0.064]* |
| MLP DINOv3+CLIP | MLP DINOv3 | +0.003 [-0.001, +0.006] | +0.003 [-0.000, +0.007] | +0.002 [-0.002, +0.006] | +0.004 [+0.003, +0.006]* |
| MLP Qwen emb. | MLP DINOv3 | -0.015 [-0.022, -0.009]* | -0.015 [-0.022, -0.007]* | -0.016 [-0.024, -0.009]* | -0.016 [-0.022, -0.010]* |
| MLP place (98 movies) | MLP DINOv3 | -0.028 [-0.039, -0.018]* | -0.019 [-0.031, -0.006]* | -0.038 [-0.051, -0.025]* | -0.035 [-0.044, -0.025]* |
| DINOv3 cosine | zero-shot VLM | -0.043 [-0.052, -0.035]* | -0.034 [-0.042, -0.026]* | -0.053 [-0.063, -0.043]* | -0.057 [-0.064, -0.051]* |
| histogram | zero-shot VLM | -0.059 [-0.068, -0.051]* | -0.053 [-0.063, -0.043]* | -0.065 [-0.075, -0.056]* | -0.073 [-0.083, -0.064]* |
| MLP DINOv3 | zero-shot VLM | +0.011 [+0.004, +0.017]* | +0.010 [+0.003, +0.017]* | +0.011 [+0.004, +0.019]* | +0.012 [+0.007, +0.018]* |
| MLP CLIP | zero-shot VLM | -0.054 [-0.060, -0.048]* | -0.047 [-0.054, -0.040]* | -0.061 [-0.068, -0.053]* | -0.058 [-0.064, -0.052]* |
| MLP DINOv3+CLIP | zero-shot VLM | +0.013 [+0.007, +0.020]* | +0.014 [+0.006, +0.021]* | +0.013 [+0.005, +0.021]* | +0.017 [+0.012, +0.022]* |
| MLP Qwen emb. | zero-shot VLM | -0.005 [-0.010, +0.001] | -0.004 [-0.012, +0.002] | -0.005 [-0.012, +0.001] | -0.003 [-0.007, +0.001] |
| MLP place (98 movies) | zero-shot VLM | -0.023 [-0.035, -0.011]* | -0.017 [-0.033, -0.002]* | -0.029 [-0.040, -0.016]* | -0.029 [-0.040, -0.019]* |

Plain MLP DINOv3 beats the zero-shot VLM by +0.011 [+0.004, +0.017] and MLP DINOv3+CLIP by +0.013 [+0.007, +0.020] (AUC +0.012 and +0.017); MLP Qwen is level with it (-0.005 [-0.010, +0.001]).
With DINO v1 no plain model clearly beat the VLM; with DINOv3 the fallbacks are no longer needed to pass it, they add to the margin (`eval_after_v3.md`).
Adding CLIP to DINOv3 is +0.003 [-0.001, +0.006] in balanced accuracy (AUC +0.004, CI clear of 0). Place against DINOv3 on the same 60 movies: +0.021 [+0.011, +0.032] for DINOv3 (`task14.md`).
