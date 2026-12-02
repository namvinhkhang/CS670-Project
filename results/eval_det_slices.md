# Shot scale and people count with detector boxes (test, `_fb` models)

Balanced accuracy, `_fb` fallback models (5-seed ensembles) and the zero-shot VLM, test pairs, cutoff from val. Shot scale = largest person box share of the frame cut at terciles of the train shots as they occur in train pairs. The detector rows use Faster R-CNN boxes (score >= 0.5) and cover every pair whose two shots both have a detected person (79% of test pairs); the MovieNet rows use the annotated `img_1` boxes (27%). Detector boxes include background people, so a shot's scale and people count are not the same quantities as in the MovieNet rows. Terciles are recomputed for each box source from its own train shots.

## Shot scale of the two shots, detector boxes

| slice | n pairs | MLP DINO | MLP CLIP | MLP DINO+CLIP | MLP Qwen emb. | zero-shot VLM |
|---|---|---|---|---|---|---|
| boxes_both | 26,280 | 0.745 (±0.011) | 0.702 (±0.011) | 0.755 (±0.011) | 0.757 (±0.011) | 0.751 (±0.009) |
| same | 10,479 | 0.759 (±0.012) | 0.713 (±0.012) | 0.766 (±0.013) | 0.760 (±0.013) | 0.756 (±0.010) |
| diff | 15,801 | 0.731 (±0.012) | 0.690 (±0.012) | 0.742 (±0.013) | 0.751 (±0.012) | 0.744 (±0.012) |
| wide+wide | 3,390 | 0.742 (±0.017) | 0.738 (±0.021) | 0.765 (±0.019) | 0.774 (±0.018) | 0.772 (±0.015) |
| wide+medium | 5,639 | 0.743 (±0.014) | 0.702 (±0.015) | 0.752 (±0.013) | 0.763 (±0.015) | 0.765 (±0.015) |
| wide+close | 4,818 | 0.702 (±0.017) | 0.671 (±0.019) | 0.722 (±0.019) | 0.736 (±0.016) | 0.730 (±0.015) |
| medium+medium | 3,246 | 0.783 (±0.016) | 0.715 (±0.017) | 0.781 (±0.015) | 0.772 (±0.016) | 0.768 (±0.015) |
| medium+close | 5,344 | 0.737 (±0.018) | 0.685 (±0.015) | 0.743 (±0.017) | 0.746 (±0.017) | 0.731 (±0.017) |
| close+close | 3,843 | 0.754 (±0.019) | 0.690 (±0.017) | 0.755 (±0.020) | 0.737 (±0.020) | 0.733 (±0.015) |

With detector boxes the shot-scale subset is 26,280 pairs (MovieNet boxes: 9,151) and the half-widths drop from about ±0.017 to ±0.011. Wide+close is now the lowest cell for every model: DINO 0.702 (same-scale `same` 0.759), CLIP 0.671 (0.713), DINO+CLIP 0.722 (0.766), Qwen 0.736 (0.760), VLM 0.730 (0.756).
This corrects the earlier reading that wide against close-up hurts only DINO-style features: Qwen and the VLM also fall about 0.04 below their wide+wide cells (0.774, 0.772), the MovieNet cells (1,685 pairs, ±0.023 to ±0.028) were too noisy to show it. The `same` against `diff` gap is still larger for DINO (0.759 to 0.731) than for Qwen (0.760 to 0.751) and the VLM (0.756 to 0.744, inside the noise).
Detector boxes include background people, so "close" here means a large person box among possibly several, not a MovieNet cast member only.

### Same slices, MovieNet boxes (previous result)

| slice | n pairs | MLP DINO | MLP CLIP | MLP DINO+CLIP | MLP Qwen emb. | zero-shot VLM |
|---|---|---|---|---|---|---|
| boxes_both | 9,151 | 0.758 (±0.017) | 0.712 (±0.017) | 0.765 (±0.018) | 0.767 (±0.017) | 0.758 (±0.013) |
| same | 3,640 | 0.770 (±0.021) | 0.721 (±0.022) | 0.768 (±0.022) | 0.766 (±0.023) | 0.754 (±0.018) |
| diff | 5,511 | 0.745 (±0.018) | 0.700 (±0.018) | 0.757 (±0.019) | 0.764 (±0.018) | 0.757 (±0.017) |
| wide+wide | 1,050 | 0.750 (±0.035) | 0.741 (±0.027) | 0.766 (±0.028) | 0.776 (±0.028) | 0.773 (±0.022) |
| wide+medium | 1,844 | 0.747 (±0.024) | 0.708 (±0.023) | 0.756 (±0.023) | 0.779 (±0.027) | 0.778 (±0.024) |
| wide+close | 1,685 | 0.713 (±0.028) | 0.679 (±0.025) | 0.734 (±0.031) | 0.750 (±0.023) | 0.741 (±0.027) |
| medium+medium | 1,168 | 0.786 (±0.023) | 0.716 (±0.028) | 0.779 (±0.026) | 0.782 (±0.027) | 0.769 (±0.020) |
| medium+close | 1,982 | 0.761 (±0.023) | 0.702 (±0.028) | 0.771 (±0.023) | 0.756 (±0.020) | 0.748 (±0.024) |
| close+close | 1,422 | 0.770 (±0.027) | 0.706 (±0.034) | 0.760 (±0.030) | 0.744 (±0.034) | 0.726 (±0.025) |

## People in view (1, 2, 3 or more), detector boxes

| slice | n pairs | MLP DINO | MLP CLIP | MLP DINO+CLIP | MLP Qwen emb. | zero-shot VLM |
|---|---|---|---|---|---|---|
| 1+1 | 4,858 | 0.738 (±0.018) | 0.681 (±0.018) | 0.735 (±0.019) | 0.730 (±0.018) | 0.726 (±0.015) |
| 1+2 | 5,215 | 0.736 (±0.015) | 0.678 (±0.014) | 0.744 (±0.016) | 0.739 (±0.015) | 0.731 (±0.012) |
| 1+3 | 5,462 | 0.710 (±0.015) | 0.678 (±0.018) | 0.733 (±0.015) | 0.740 (±0.016) | 0.733 (±0.015) |
| 2+2 | 2,110 | 0.773 (±0.020) | 0.726 (±0.021) | 0.781 (±0.023) | 0.776 (±0.018) | 0.780 (±0.018) |
| 2+3 | 4,327 | 0.745 (±0.015) | 0.714 (±0.015) | 0.754 (±0.015) | 0.757 (±0.014) | 0.758 (±0.013) |
| 3+3 | 4,308 | 0.757 (±0.015) | 0.719 (±0.018) | 0.767 (±0.015) | 0.775 (±0.020) | 0.776 (±0.013) |

Pairs with many people in both shots are easiest for Qwen and the VLM: 3+3 0.775 and 0.776 against 1+1 0.730 and 0.726 (cells of 4,308 and 4,858 pairs, half-widths about ±0.02), which the MovieNet cells (417 pairs for 3+3) could not show. This replaces the earlier "no consistent trend".
One person against a crowd is the weak cell: 1+3 is 0.710 for DINO against 1+1 0.738 and 3+3 0.757. The paired contrasts below show 1+3 is below 3+3 for every model, but below 1+1 only for DINO (CLIP is flat between 1+1, 1+2 and 1+3 at 0.678 to 0.681, DINO+CLIP is 0.733 at 1+3 against 0.735 at 1+1).
The counts include background people, so this partly measures crowd scenes against empty ones, not only who is in front.

### Same slices, MovieNet boxes (previous result)

| slice | n pairs | MLP DINO | MLP CLIP | MLP DINO+CLIP | MLP Qwen emb. | zero-shot VLM |
|---|---|---|---|---|---|---|
| 1+1 | 3,306 | 0.751 (±0.020) | 0.699 (±0.024) | 0.751 (±0.022) | 0.741 (±0.025) | 0.721 (±0.018) |
| 1+2 | 2,496 | 0.752 (±0.025) | 0.701 (±0.023) | 0.768 (±0.022) | 0.762 (±0.018) | 0.761 (±0.022) |
| 1+3 | 1,383 | 0.729 (±0.027) | 0.673 (±0.027) | 0.738 (±0.028) | 0.760 (±0.020) | 0.759 (±0.027) |
| 2+2 | 764 | 0.796 (±0.029) | 0.769 (±0.036) | 0.805 (±0.026) | 0.806 (±0.031) | 0.824 (±0.025) |
| 2+3 | 785 | 0.766 (±0.037) | 0.744 (±0.036) | 0.768 (±0.033) | 0.801 (±0.032) | 0.782 (±0.024) |
| 3+3 | 417 | 0.751 (±0.052) | 0.717 (±0.044) | 0.761 (±0.047) | 0.800 (±0.045) | 0.798 (±0.056) |

## Paired contrasts between cells (balanced accuracy, cell A minus cell B)

| A minus B | n A | n B | MLP DINO | MLP CLIP | MLP DINO+CLIP | MLP Qwen emb. | zero-shot VLM |
|---|---|---|---|---|---|---|---|
| wide+close minus wide+wide | 4,818 | 3,390 | -0.040 [-0.061, -0.019]* | -0.066 [-0.089, -0.046]* | -0.043 [-0.065, -0.021]* | -0.039 [-0.060, -0.018]* | -0.042 [-0.064, -0.022]* |
| wide+close minus wide+medium | 4,818 | 5,639 | -0.041 [-0.057, -0.023]* | -0.031 [-0.049, -0.013]* | -0.029 [-0.046, -0.013]* | -0.027 [-0.045, -0.012]* | -0.035 [-0.050, -0.020]* |
| wide+close minus medium+medium | 4,818 | 3,246 | -0.081 [-0.103, -0.057]* | -0.044 [-0.070, -0.020]* | -0.059 [-0.081, -0.036]* | -0.037 [-0.061, -0.015]* | -0.038 [-0.062, -0.016]* |
| wide+close minus medium+close | 4,818 | 5,344 | -0.035 [-0.056, -0.014]* | -0.014 [-0.034, +0.005] | -0.021 [-0.042, -0.001]* | -0.011 [-0.030, +0.008] | -0.002 [-0.024, +0.020] |
| wide+close minus close+close | 4,818 | 3,843 | -0.052 [-0.072, -0.034]* | -0.018 [-0.039, +0.001] | -0.032 [-0.052, -0.013]* | -0.001 [-0.021, +0.017] | -0.004 [-0.024, +0.015] |
| diff minus same | 15,801 | 10,479 | -0.028 [-0.040, -0.017]* | -0.024 [-0.036, -0.013]* | -0.024 [-0.035, -0.013]* | -0.009 [-0.023, +0.004] | -0.012 [-0.025, +0.000] |
| 3+3 minus 1+1 | 4,308 | 4,858 | +0.019 [-0.002, +0.042] | +0.038 [+0.013, +0.063]* | +0.032 [+0.007, +0.054]* | +0.044 [+0.023, +0.068]* | +0.050 [+0.031, +0.071]* |
| 1+3 minus 1+1 | 5,462 | 4,858 | -0.028 [-0.043, -0.012]* | -0.003 [-0.025, +0.019] | -0.002 [-0.020, +0.016] | +0.010 [-0.007, +0.027] | +0.007 [-0.009, +0.022] |
| 1+3 minus 3+3 | 5,462 | 4,308 | -0.047 [-0.066, -0.028]* | -0.042 [-0.064, -0.018]* | -0.034 [-0.052, -0.013]* | -0.034 [-0.059, -0.014]* | -0.043 [-0.062, -0.025]* |

Paired by movie, wide+close is clearly below wide+wide (-0.040 DINO, -0.066 CLIP, -0.043 DINO+CLIP, -0.039 Qwen, -0.042 VLM), wide+medium and medium+medium for all five models (every CI excludes 0). Against medium+close and close+close only the DINO-based models are clearly lower (DINO -0.035 and -0.052, DINO+CLIP -0.021 and -0.032); CLIP, Qwen and the VLM are inside the noise there.
So "wide+close is the lowest cell" holds as a point estimate for every model, but it is established against every other cell only for DINO and DINO+CLIP. Different against same scale is clear for DINO, CLIP and DINO+CLIP (-0.024 to -0.028) and not for Qwen (-0.009 [-0.023, +0.004]) or the VLM (-0.012 [-0.025, +0.000]).
People: 3+3 is clearly easier than 1+1 for CLIP, DINO+CLIP, Qwen and the VLM (+0.032 to +0.050), not for DINO (+0.019 [-0.002, +0.042]); 1+3 is below 3+3 for all five models (-0.034 to -0.047), but below 1+1 only for DINO (-0.028 [-0.043, -0.012]). 45 contrasts are screened without correction, so one or two stray exclusions of 0 are expected by chance.
