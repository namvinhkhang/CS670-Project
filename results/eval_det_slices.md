# Shot scale and people count with detector boxes (test, `_fb` models)

Balanced accuracy, `_fb` fallback models (5-seed ensembles) and the zero-shot VLM, test pairs, cutoff from val. Shot scale = largest person box share of the frame cut at terciles of the train shots. The detector rows use Faster R-CNN boxes (score >= 0.5) and cover every pair whose two shots both have a detected person (79% of test pairs); the MovieNet rows use the annotated `img_1` boxes (27%). Detector boxes include background people, so a shot's scale and people count are not the same quantities as in the MovieNet rows. Terciles are recomputed for each box source from its own train shots.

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
DINO has a different weak spot, one person against a crowd: 1+3 0.710 against 1+1 0.738 and 3+3 0.757 (CLIP is flat between 1+1, 1+2 and 1+3 at 0.678 to 0.681, DINO+CLIP is 0.733 at 1+3 against 0.735 at 1+1).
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
