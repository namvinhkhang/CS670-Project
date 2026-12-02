# Evaluation before the fallbacks (test)

Test movies (64), all pairs of the main set. Cutoffs are fit on val only. Cells: value (±half-width of the 95% CI from resampling test movies 1000 times). MLP rows are the mean logit of 5 seeds. `*` on a difference means the CI excludes 0.

## Overall and negative tier, balanced accuracy

Positives against all negatives, against neighbor-scene negatives, against far negatives, and the reference other-movie negatives (the VLM was not scored on those).

| model | all (n=33268) | neighbor (n=24942) | far (n=24960) | other_movie (n=19834) |
|---|---|---|---|---|
| DINO cosine | 0.673 (±0.008) | 0.659 (±0.009) | 0.687 (±0.008) | 0.739 (±0.011) |
| histogram | 0.680 (±0.010) | 0.657 (±0.010) | 0.703 (±0.010) | 0.777 (±0.014) |
| zero-shot VLM | 0.739 (±0.009) | 0.710 (±0.011) | 0.768 (±0.009) |  |
| MLP DINO | 0.727 (±0.010) | 0.701 (±0.012) | 0.752 (±0.010) | 0.813 (±0.010) |
| MLP CLIP | 0.685 (±0.008) | 0.663 (±0.010) | 0.707 (±0.009) | 0.793 (±0.010) |
| MLP DINO+CLIP | 0.735 (±0.010) | 0.705 (±0.013) | 0.764 (±0.009) | 0.837 (±0.010) |
| MLP Qwen emb. | 0.734 (±0.009) | 0.706 (±0.011) | 0.762 (±0.010) | 0.851 (±0.010) |
| MLP place (98 movies) | 0.703 (±0.015) | 0.679 (±0.019) | 0.729 (±0.014) | 0.781 (±0.021) |

The best trained models are MLPs on DINO+CLIP (0.735) and Qwen (0.734), DINO alone reaches 0.727, against 0.673 for DINO cosine, 0.680 for the histogram and 0.739 for the zero-shot VLM.
Neighbor-scene negatives are the hardest tier for every model (MLP DINO 0.701 neighbor, 0.752 far, 0.813 other-movie), likely because neighbor scenes often share place, cast and lighting.
The CLIP MLP (0.685) is no better than the plain histogram (0.680). The place MLP (0.703, on its own 98 movies) is below DINO, but it trained on 3.4 times fewer pairs: a DINO MLP trained on the same 60 movies ties it (DINO minus place -0.002 [-0.011, +0.010], `eval_place_data_plain_test.csv`).

## Overall and negative tier, ROC-AUC

Same pairs, threshold free.

| model | all (n=33268) | neighbor (n=24942) | far (n=24960) |
|---|---|---|---|
| DINO cosine | 0.733 (±0.010) | 0.716 (±0.012) | 0.750 (±0.011) |
| histogram | 0.742 (±0.011) | 0.715 (±0.012) | 0.770 (±0.012) |
| zero-shot VLM | 0.816 (±0.010) | 0.780 (±0.012) | 0.851 (±0.009) |
| MLP DINO | 0.803 (±0.011) | 0.772 (±0.015) | 0.833 (±0.010) |
| MLP CLIP | 0.757 (±0.010) | 0.727 (±0.012) | 0.788 (±0.010) |
| MLP DINO+CLIP | 0.813 (±0.011) | 0.780 (±0.015) | 0.846 (±0.010) |
| MLP Qwen emb. | 0.812 (±0.010) | 0.781 (±0.013) | 0.844 (±0.009) |
| MLP place (98 movies) | 0.775 (±0.017) | 0.740 (±0.024) | 0.812 (±0.014) |

By AUC the best learned models (DINO+CLIP 0.813, Qwen 0.812) sit next to the VLM (0.816), and DINO alone is lower (0.803).
The order of models by AUC matches balanced accuracy except among the top three (VLM, DINO+CLIP, Qwen), which are within 0.005, so the cutoff is not what separates them.
Neighbor AUC (0.77 to 0.78 for the best models) is about 0.07 below far AUC, the same gap as in accuracy.

## Near-identical different-scene pairs removed, balanced accuracy

Column = histogram-similarity cutoff above which a different-scene pair counts as near-identical and is dropped. The whole sweep is shown, no cutoff is chosen.

| model | ni_0.60 (n=32388) | ni_0.65 (n=32815) | ni_0.70 (n=33069) | ni_0.75 (n=33185) | ni_0.80 (n=33241) | ni_0.85 (n=33259) | ni_0.90 (n=33265) | ni_0.95 (n=33268) |
|---|---|---|---|---|---|---|---|---|
| DINO cosine | 0.682 (±0.008) | 0.678 (±0.008) | 0.675 (±0.008) | 0.674 (±0.008) | 0.674 (±0.008) | 0.673 (±0.008) | 0.673 (±0.008) | 0.673 (±0.008) |
| histogram | 0.699 (±0.010) | 0.690 (±0.010) | 0.684 (±0.010) | 0.682 (±0.010) | 0.680 (±0.009) | 0.680 (±0.010) | 0.680 (±0.010) | 0.680 (±0.010) |
| zero-shot VLM | 0.748 (±0.009) | 0.744 (±0.009) | 0.741 (±0.009) | 0.740 (±0.009) | 0.739 (±0.009) | 0.739 (±0.009) | 0.739 (±0.009) | 0.739 (±0.009) |
| MLP DINO | 0.736 (±0.010) | 0.732 (±0.010) | 0.729 (±0.010) | 0.728 (±0.010) | 0.727 (±0.010) | 0.727 (±0.010) | 0.727 (±0.010) | 0.727 (±0.010) |
| MLP CLIP | 0.692 (±0.008) | 0.689 (±0.008) | 0.687 (±0.008) | 0.686 (±0.008) | 0.685 (±0.008) | 0.685 (±0.008) | 0.685 (±0.008) | 0.685 (±0.008) |
| MLP DINO+CLIP | 0.744 (±0.010) | 0.740 (±0.010) | 0.737 (±0.010) | 0.736 (±0.010) | 0.735 (±0.010) | 0.735 (±0.010) | 0.735 (±0.010) | 0.735 (±0.010) |
| MLP Qwen emb. | 0.741 (±0.009) | 0.739 (±0.009) | 0.736 (±0.009) | 0.735 (±0.009) | 0.735 (±0.009) | 0.734 (±0.009) | 0.734 (±0.009) | 0.734 (±0.009) |
| MLP place (98 movies) | 0.713 (±0.016) | 0.709 (±0.016) | 0.706 (±0.015) | 0.705 (±0.015) | 0.704 (±0.015) | 0.703 (±0.015) | 0.703 (±0.015) | 0.703 (±0.015) |

Dropping the near-identical negatives raises accuracy by at most about 0.01 (MLP DINO 0.727 to 0.736 at cutoff 0.60, which removes 880 negatives).
From 0.80 upward only 27 or fewer negatives are flagged and nothing changes; the order of models is essentially the same at every cutoff.
So look-alike negatives chosen by color are a small part of the errors, the rest is spread over ordinary different-scene pairs.

## Same-scene pairs by shot gap inside the scene, recall

Share of same-scene pairs called same, by the number of shots between the two frames.

| model | gap_1-2 (n=7088) | gap_3-7 (n=5379) | gap_8-20 (n=3026) | gap_21+ (n=1141) |
|---|---|---|---|---|
| DINO cosine | 0.570 (±0.023) | 0.542 (±0.028) | 0.512 (±0.031) | 0.407 (±0.037) |
| histogram | 0.686 (±0.030) | 0.663 (±0.032) | 0.643 (±0.034) | 0.550 (±0.050) |
| zero-shot VLM | 0.715 (±0.019) | 0.669 (±0.025) | 0.637 (±0.030) | 0.518 (±0.042) |
| MLP DINO | 0.742 (±0.016) | 0.698 (±0.019) | 0.642 (±0.027) | 0.571 (±0.039) |
| MLP CLIP | 0.667 (±0.019) | 0.613 (±0.021) | 0.560 (±0.024) | 0.475 (±0.046) |
| MLP DINO+CLIP | 0.767 (±0.014) | 0.723 (±0.018) | 0.671 (±0.028) | 0.587 (±0.044) |
| MLP Qwen emb. | 0.814 (±0.014) | 0.760 (±0.017) | 0.704 (±0.026) | 0.621 (±0.043) |
| MLP place (98 movies) | 0.713 (±0.029) | 0.639 (±0.028) | 0.580 (±0.059) | 0.485 (±0.073) |

Recall drops as the two frames get further apart inside the scene: MLP DINO 0.742 at 1 to 2 shots, 0.571 at 21 or more; Qwen 0.814 to 0.621; VLM 0.715 to 0.518.
The drop is similar for every model, so distant shots of one scene are the hard positives for frozen image features and for the VLM alike.
Gap and scene length are correlated, so the two tables below are not independent evidence.

## Same-scene pairs by scene length, recall

Share of same-scene pairs called same, by the number of shots in the scene.

| model | len_2-3 (n=1869) | len_4-9 (n=5437) | len_10-29 (n=6258) | len_30+ (n=3070) |
|---|---|---|---|---|
| DINO cosine | 0.529 (±0.035) | 0.533 (±0.027) | 0.575 (±0.028) | 0.485 (±0.033) |
| histogram | 0.648 (±0.041) | 0.665 (±0.033) | 0.687 (±0.029) | 0.611 (±0.039) |
| zero-shot VLM | 0.706 (±0.027) | 0.690 (±0.025) | 0.681 (±0.023) | 0.605 (±0.035) |
| MLP DINO | 0.732 (±0.028) | 0.716 (±0.019) | 0.702 (±0.019) | 0.636 (±0.027) |
| MLP CLIP | 0.687 (±0.036) | 0.645 (±0.022) | 0.603 (±0.020) | 0.553 (±0.033) |
| MLP DINO+CLIP | 0.770 (±0.028) | 0.744 (±0.017) | 0.724 (±0.019) | 0.655 (±0.030) |
| MLP Qwen emb. | 0.822 (±0.023) | 0.787 (±0.016) | 0.758 (±0.020) | 0.696 (±0.033) |
| MLP place (98 movies) | 0.739 (±0.042) | 0.687 (±0.030) | 0.627 (±0.038) | 0.567 (±0.047) |

Recall is lower in long scenes: MLP DINO 0.732 at 2 to 3 shots and 0.636 at 30 or more; Qwen 0.822 to 0.696; VLM 0.706 to 0.605.
Long scenes cover several camera setups and sometimes several locations, so a single scene label is a looser notion of "same setting" there.
DINO cosine does not follow the trend (0.529, 0.533, 0.575, 0.485), so this is partly a property of the trained models.

## Same-scene pairs by color-histogram similarity, recall

Share of same-scene pairs called same, by HSV similarity of the pair (the histogram row is circular).

| model | sim_lt0.3 (n=2871) | sim_0.3-0.5 (n=5544) | sim_0.5-0.7 (n=5978) | sim_ge0.7 (n=2241) |
|---|---|---|---|---|
| DINO cosine | 0.195 (±0.022) | 0.411 (±0.022) | 0.680 (±0.018) | 0.923 (±0.017) |
| histogram | 0.000 (±0.000) | 0.502 (±0.016) | 1.000 (±0.000) | 1.000 (±0.000) |
| zero-shot VLM | 0.401 (±0.034) | 0.584 (±0.027) | 0.782 (±0.020) | 0.949 (±0.015) |
| MLP DINO | 0.405 (±0.030) | 0.623 (±0.020) | 0.808 (±0.012) | 0.964 (±0.010) |
| MLP CLIP | 0.422 (±0.032) | 0.545 (±0.023) | 0.678 (±0.023) | 0.879 (±0.025) |
| MLP DINO+CLIP | 0.445 (±0.032) | 0.656 (±0.021) | 0.828 (±0.014) | 0.963 (±0.010) |
| MLP Qwen emb. | 0.571 (±0.036) | 0.716 (±0.023) | 0.830 (±0.020) | 0.950 (±0.015) |
| MLP place (98 movies) | 0.399 (±0.040) | 0.593 (±0.037) | 0.776 (±0.035) | 0.953 (±0.021) |

Recall depends strongly on how similar the two frames look in color: MLP DINO 0.405 below histogram similarity 0.3 and 0.964 above 0.7; VLM 0.401 and 0.949.
Qwen embeddings are best on the dissimilar pairs (0.571), so they carry more than appearance, yet 4 in 10 such pairs are still missed.
The histogram row is circular (0 and 1 by construction around its own cutoff) and should be ignored.

## Shot scale of the two shots, balanced accuracy

Largest person box share of the frame on img_1, cut at terciles of the train shots. Only pairs with boxes on both shots (about 27%), `boxes_both` is the reference for that subset.

| model | boxes_both (n=9151) | scale_wide+wide (n=1050) | scale_wide+medium (n=1844) | scale_wide+close (n=1685) | scale_medium+medium (n=1168) | scale_medium+close (n=1982) | scale_close+close (n=1422) | scale_same (n=3640) | scale_diff (n=5511) |
|---|---|---|---|---|---|---|---|---|---|
| DINO cosine | 0.701 (±0.014) | 0.695 (±0.029) | 0.684 (±0.024) | 0.623 (±0.021) | 0.722 (±0.026) | 0.715 (±0.019) | 0.702 (±0.028) | 0.706 (±0.019) | 0.684 (±0.016) |
| histogram | 0.708 (±0.014) | 0.716 (±0.030) | 0.699 (±0.024) | 0.678 (±0.026) | 0.742 (±0.028) | 0.707 (±0.029) | 0.700 (±0.033) | 0.718 (±0.021) | 0.698 (±0.017) |
| zero-shot VLM | 0.758 (±0.013) | 0.773 (±0.022) | 0.778 (±0.024) | 0.741 (±0.027) | 0.769 (±0.020) | 0.748 (±0.024) | 0.726 (±0.025) | 0.754 (±0.018) | 0.757 (±0.017) |
| MLP DINO | 0.745 (±0.017) | 0.741 (±0.032) | 0.739 (±0.025) | 0.700 (±0.026) | 0.764 (±0.021) | 0.748 (±0.025) | 0.746 (±0.027) | 0.751 (±0.020) | 0.733 (±0.018) |
| MLP CLIP | 0.694 (±0.014) | 0.734 (±0.028) | 0.685 (±0.026) | 0.655 (±0.023) | 0.696 (±0.023) | 0.688 (±0.027) | 0.689 (±0.031) | 0.705 (±0.018) | 0.681 (±0.017) |
| MLP DINO+CLIP | 0.754 (±0.016) | 0.766 (±0.031) | 0.745 (±0.025) | 0.718 (±0.024) | 0.757 (±0.022) | 0.758 (±0.023) | 0.753 (±0.031) | 0.759 (±0.021) | 0.745 (±0.016) |
| MLP Qwen emb. | 0.744 (±0.015) | 0.750 (±0.026) | 0.761 (±0.022) | 0.731 (±0.024) | 0.753 (±0.027) | 0.730 (±0.024) | 0.716 (±0.034) | 0.739 (±0.021) | 0.743 (±0.018) |
| MLP place (98 movies) | 0.741 (±0.022) | 0.759 (±0.062) | 0.720 (±0.060) | 0.718 (±0.037) | 0.765 (±0.061) | 0.728 (±0.036) | 0.722 (±0.069) | 0.749 (±0.038) | 0.726 (±0.024) |

Only about 27% of pairs have boxes on both shots, so cells hold about 1,000 to 2,000 pairs and the CI half-width is about 0.025: most differences between cells are inside the noise.
The clearest effect is wide shot against close-up for DINO features: MLP DINO 0.700 against 0.751 for same-scale pairs, and DINO cosine 0.623 against 0.702 for close+close.
Qwen and the VLM show no such drop (Qwen 0.731 wide+close, VLM 0.741), and the boxes subset is easier than all pairs (DINO 0.745 against 0.727).

## People in view (img_1 boxes), balanced accuracy

Number of person boxes per shot (3 means 3 or more), unordered pair of the two shots.

| model | people_1+1 (n=3306) | people_1+2 (n=2496) | people_1+3 (n=1383) | people_2+2 (n=764) | people_2+3 (n=785) | people_3+3 (n=417) |
|---|---|---|---|---|---|---|
| DINO cosine | 0.700 (±0.021) | 0.690 (±0.022) | 0.643 (±0.029) | 0.760 (±0.033) | 0.709 (±0.034) | 0.683 (±0.051) |
| histogram | 0.706 (±0.025) | 0.709 (±0.022) | 0.673 (±0.033) | 0.737 (±0.032) | 0.720 (±0.035) | 0.676 (±0.061) |
| zero-shot VLM | 0.721 (±0.018) | 0.761 (±0.022) | 0.759 (±0.027) | 0.824 (±0.025) | 0.782 (±0.024) | 0.798 (±0.056) |
| MLP DINO | 0.736 (±0.019) | 0.736 (±0.022) | 0.718 (±0.026) | 0.781 (±0.030) | 0.758 (±0.032) | 0.755 (±0.040) |
| MLP CLIP | 0.681 (±0.022) | 0.681 (±0.020) | 0.659 (±0.029) | 0.753 (±0.031) | 0.716 (±0.042) | 0.708 (±0.048) |
| MLP DINO+CLIP | 0.745 (±0.020) | 0.746 (±0.023) | 0.744 (±0.025) | 0.788 (±0.027) | 0.752 (±0.032) | 0.742 (±0.047) |
| MLP Qwen emb. | 0.706 (±0.021) | 0.740 (±0.018) | 0.756 (±0.022) | 0.785 (±0.036) | 0.788 (±0.032) | 0.765 (±0.051) |
| MLP place (98 movies) | 0.740 (±0.041) | 0.720 (±0.038) | 0.748 (±0.044) | 0.674 (±0.072) | 0.704 (±0.108) | 0.802 (±0.064) |

The cells hold about 420 to 3,300 pairs, so most differences are noise and no model has a consistent trend with the number of people in view.
Pairs with two people each score highest for most models (MLP DINO 0.781), but the place model swings from 0.674 to 0.802 on small cells.
The people count is not a strong lever on its own, unlike gap and color similarity.

## Paired differences

Difference in balanced accuracy and AUC on identical pairs, both models scored on the same resampled movies. Place is compared on its own 98-movie pairs.

| model minus reference | reference | all, bal | neighbor, bal | far, bal | all, AUC |
|---|---|---|---|---|---|
| DINO cosine | MLP DINO | -0.053 [-0.059, -0.048]* | -0.041 [-0.048, -0.034]* | -0.066 [-0.071, -0.060]* | -0.070 [-0.075, -0.064]* |
| histogram | MLP DINO | -0.047 [-0.055, -0.039]* | -0.043 [-0.053, -0.034]* | -0.050 [-0.058, -0.042]* | -0.060 [-0.069, -0.052]* |
| zero-shot VLM | MLP DINO | +0.012 [+0.005, +0.019]* | +0.009 [+0.002, +0.018]* | +0.015 [+0.008, +0.023]* | +0.013 [+0.007, +0.019]* |
| MLP CLIP | MLP DINO | -0.041 [-0.048, -0.034]* | -0.037 [-0.046, -0.029]* | -0.045 [-0.054, -0.036]* | -0.045 [-0.053, -0.038]* |
| MLP DINO+CLIP | MLP DINO | +0.008 [+0.005, +0.011]* | +0.004 [-0.001, +0.008] | +0.012 [+0.008, +0.016]* | +0.010 [+0.008, +0.013]* |
| MLP Qwen emb. | MLP DINO | +0.008 [-0.000, +0.015] | +0.005 [-0.003, +0.014] | +0.010 [+0.001, +0.019]* | +0.010 [+0.002, +0.017]* |
| MLP place (98 movies) | MLP DINO | -0.010 [-0.022, +0.001] | -0.006 [-0.022, +0.008] | -0.014 [-0.026, -0.003]* | -0.011 [-0.020, -0.001]* |
| DINO cosine | zero-shot VLM | -0.066 [-0.074, -0.058]* | -0.050 [-0.059, -0.042]* | -0.081 [-0.089, -0.073]* | -0.083 [-0.091, -0.075]* |
| histogram | zero-shot VLM | -0.059 [-0.068, -0.051]* | -0.053 [-0.063, -0.043]* | -0.065 [-0.075, -0.056]* | -0.073 [-0.083, -0.064]* |
| MLP DINO | zero-shot VLM | -0.012 [-0.019, -0.005]* | -0.009 [-0.018, -0.002]* | -0.015 [-0.023, -0.008]* | -0.013 [-0.019, -0.007]* |
| MLP CLIP | zero-shot VLM | -0.054 [-0.060, -0.048]* | -0.047 [-0.054, -0.040]* | -0.061 [-0.068, -0.053]* | -0.058 [-0.064, -0.052]* |
| MLP DINO+CLIP | zero-shot VLM | -0.004 [-0.011, +0.003] | -0.005 [-0.015, +0.003] | -0.003 [-0.011, +0.004] | -0.002 [-0.009, +0.003] |
| MLP Qwen emb. | zero-shot VLM | -0.005 [-0.010, +0.001] | -0.004 [-0.012, +0.002] | -0.005 [-0.012, +0.001] | -0.003 [-0.007, +0.001] |
| MLP place (98 movies) | zero-shot VLM | -0.023 [-0.035, -0.011]* | -0.017 [-0.033, -0.002]* | -0.029 [-0.040, -0.016]* | -0.029 [-0.040, -0.019]* |

The MLP on DINO beats DINO cosine by +0.053 and the histogram by +0.047 balanced accuracy, both CIs far from 0; concat adds +0.008 over DINO alone, CLIP is 0.041 worse.
The zero-shot VLM beats MLP DINO by 0.012, but DINO+CLIP (-0.004) and Qwen (-0.005) are statistically tied with it, their CIs include 0 in all four columns of the table.
No learned model beats the VLM, so the fallbacks have to close a gap that is already close to zero, or the finding is that frozen single-frame features plateau near 0.73 to 0.74.
