# Shot scale and people count with detector boxes (test, `_fb` models)

Balanced accuracy, `_fb` fallback models (5-seed ensembles) and the zero-shot VLM, test pairs, cutoff from val. Shot scale = largest person box share of the frame cut at terciles of the train shots as they occur in train pairs. The detector rows use Faster R-CNN boxes (score >= 0.5) and cover every pair whose two shots both have a detected person (79% of test pairs); the MovieNet rows use the annotated `img_1` boxes (27%). Detector boxes include background people, so a shot's scale and people count are not the same quantities as in the MovieNet rows. Terciles are recomputed for each box source from its own train shots.

## Shot scale of the two shots, detector boxes

| slice | n pairs | MLP Qwen 8B | MLP DINOv3+CLIP | zero-shot VLM 4B |
|---|---|---|---|---|
| boxes_both | 26,280 | 0.769 (±0.011) | 0.776 (±0.011) | 0.760 (±0.010) |
| same | 10,479 | 0.771 (±0.011) | 0.785 (±0.012) | 0.763 (±0.012) |
| diff | 15,801 | 0.764 (±0.013) | 0.766 (±0.012) | 0.756 (±0.012) |
| wide+wide | 3,390 | 0.775 (±0.016) | 0.781 (±0.018) | 0.761 (±0.015) |
| wide+medium | 5,639 | 0.775 (±0.014) | 0.776 (±0.013) | 0.764 (±0.014) |
| wide+close | 4,818 | 0.750 (±0.018) | 0.739 (±0.020) | 0.743 (±0.017) |
| medium+medium | 3,246 | 0.784 (±0.015) | 0.797 (±0.013) | 0.777 (±0.016) |
| medium+close | 5,344 | 0.762 (±0.018) | 0.773 (±0.015) | 0.753 (±0.015) |
| close+close | 3,843 | 0.755 (±0.018) | 0.780 (±0.018) | 0.753 (±0.019) |

Compared models: the Qwen3-VL-Embedding-8B `_fb`, DINOv3+CLIP `_fb` and the zero-shot VLM 4B (the reference of the 8B tables; the 2B tables are in `results/eval_det_slices.md`). With detector boxes (26,280 test pairs with a person on both shots) wide against close-up is the lowest shot-scale cell for all three as a point estimate: MLP Qwen 8B 0.750, MLP DINOv3+CLIP 0.739, VLM 4B 0.743, against 0.771, 0.785 and 0.763 for same-scale pairs.
For the 8B it is only 0.005 below close+close (0.755) and for the VLM 4B 0.010 below medium+close and close+close (0.753), so their difficulty is close-ups in general; the contrasts below test this. MovieNet-box rows (9,151 pairs) agree within their CIs: wide+close 0.771 (8B), 0.741 (DINOv3+CLIP), 0.754 (VLM 4B).

### Same slices, MovieNet boxes (previous result)

| slice | n pairs | MLP Qwen 8B | MLP DINOv3+CLIP | zero-shot VLM 4B |
|---|---|---|---|---|
| boxes_both | 9,151 | 0.781 (±0.017) | 0.783 (±0.015) | 0.767 (±0.013) |
| same | 3,640 | 0.779 (±0.020) | 0.792 (±0.021) | 0.766 (±0.020) |
| diff | 5,511 | 0.779 (±0.018) | 0.772 (±0.016) | 0.765 (±0.016) |
| wide+wide | 1,050 | 0.788 (±0.024) | 0.776 (±0.027) | 0.756 (±0.028) |
| wide+medium | 1,844 | 0.785 (±0.024) | 0.781 (±0.020) | 0.764 (±0.020) |
| wide+close | 1,685 | 0.771 (±0.025) | 0.741 (±0.029) | 0.754 (±0.026) |
| medium+medium | 1,168 | 0.800 (±0.027) | 0.803 (±0.025) | 0.787 (±0.031) |
| medium+close | 1,982 | 0.776 (±0.022) | 0.784 (±0.022) | 0.772 (±0.022) |
| close+close | 1,422 | 0.752 (±0.033) | 0.792 (±0.029) | 0.752 (±0.028) |

## People in view (1, 2, 3 or more), detector boxes

| slice | n pairs | MLP Qwen 8B | MLP DINOv3+CLIP | zero-shot VLM 4B |
|---|---|---|---|---|
| 1+1 | 4,858 | 0.743 (±0.018) | 0.759 (±0.016) | 0.737 (±0.015) |
| 1+2 | 5,215 | 0.755 (±0.016) | 0.759 (±0.014) | 0.747 (±0.013) |
| 1+3 | 5,462 | 0.757 (±0.016) | 0.758 (±0.018) | 0.737 (±0.016) |
| 2+2 | 2,110 | 0.780 (±0.015) | 0.796 (±0.019) | 0.801 (±0.016) |
| 2+3 | 4,327 | 0.772 (±0.014) | 0.778 (±0.015) | 0.763 (±0.016) |
| 3+3 | 4,308 | 0.777 (±0.019) | 0.787 (±0.018) | 0.779 (±0.014) |

Many people on both shots is easier than one person each for all three (3+3 against 1+1: MLP Qwen 8B 0.777 against 0.743, DINOv3+CLIP 0.787 against 0.759, VLM 4B 0.779 against 0.737). For the 8B, 1+1 is the lowest people cell and 2+2 (0.780) and 3+3 (0.777) the highest; for DINOv3+CLIP 2+2 (0.796) is highest, for the VLM 4B 2+2 (0.801).
The MovieNet-box cells are small (417 to 3,306 pairs) and agree within their CIs (8B: 1+1 0.755, 2+2 0.821).

### Same slices, MovieNet boxes (previous result)

| slice | n pairs | MLP Qwen 8B | MLP DINOv3+CLIP | zero-shot VLM 4B |
|---|---|---|---|---|
| 1+1 | 3,306 | 0.755 (±0.024) | 0.768 (±0.023) | 0.740 (±0.015) |
| 1+2 | 2,496 | 0.780 (±0.020) | 0.775 (±0.021) | 0.776 (±0.019) |
| 1+3 | 1,383 | 0.768 (±0.019) | 0.771 (±0.027) | 0.741 (±0.028) |
| 2+2 | 764 | 0.821 (±0.026) | 0.834 (±0.024) | 0.831 (±0.027) |
| 2+3 | 785 | 0.817 (±0.030) | 0.807 (±0.028) | 0.780 (±0.029) |
| 3+3 | 417 | 0.785 (±0.052) | 0.771 (±0.047) | 0.801 (±0.048) |

## Paired contrasts between cells (balanced accuracy, cell A minus cell B)

| A minus B | n A | n B | MLP Qwen 8B | MLP DINOv3+CLIP | zero-shot VLM 4B |
|---|---|---|---|---|---|
| wide+close minus wide+wide | 4,818 | 3,390 | -0.025 [-0.047, -0.003]* | -0.042 [-0.066, -0.018]* | -0.019 [-0.039, +0.001] |
| wide+close minus wide+medium | 4,818 | 5,639 | -0.025 [-0.043, -0.008]* | -0.037 [-0.055, -0.020]* | -0.021 [-0.037, -0.007]* |
| wide+close minus medium+medium | 4,818 | 3,246 | -0.034 [-0.057, -0.012]* | -0.058 [-0.081, -0.036]* | -0.035 [-0.058, -0.012]* |
| wide+close minus medium+close | 4,818 | 5,344 | -0.012 [-0.033, +0.008] | -0.034 [-0.055, -0.015]* | -0.010 [-0.032, +0.009] |
| wide+close minus close+close | 4,818 | 3,843 | -0.005 [-0.026, +0.016] | -0.041 [-0.061, -0.021]* | -0.010 [-0.035, +0.013] |
| diff minus same | 15,801 | 10,479 | -0.006 [-0.018, +0.006] | -0.020 [-0.032, -0.008]* | -0.007 [-0.020, +0.005] |
| 3+3 minus 1+1 | 4,308 | 4,858 | +0.034 [+0.011, +0.058]* | +0.028 [+0.006, +0.050]* | +0.042 [+0.021, +0.062]* |
| 1+3 minus 1+1 | 5,462 | 4,858 | +0.014 [-0.003, +0.031] | -0.002 [-0.019, +0.015] | -0.000 [-0.017, +0.017] |
| 1+3 minus 3+3 | 5,462 | 4,308 | -0.020 [-0.044, -0.000]* | -0.029 [-0.051, -0.008]* | -0.042 [-0.062, -0.024]* |

Paired by movie, wide+close is clearly below wide+wide, wide+medium and medium+medium for the 8B (-0.025 [-0.047, -0.003], -0.025 [-0.043, -0.008], -0.034 [-0.057, -0.012]), but not below medium+close (-0.012 [-0.033, +0.008]) or close+close (-0.005 [-0.026, +0.016]): close to the 2B and the VLM 4B, whose CIs include 0 against medium+close and close+close (the VLM 4B is also not clearly below wide+wide, -0.019 [-0.039, +0.001]). DINOv3+CLIP is clearly below all five other cells (-0.034 to -0.058, every CI below 0), the largest scale dependence of the three.
Different against same scale is clear only for DINOv3+CLIP (-0.020 [-0.032, -0.008]), not for the 8B (-0.006 [-0.018, +0.006]) or the VLM 4B (-0.007 [-0.020, +0.005]). 3+3 against 1+1 is clearly positive for all three (+0.034, +0.028, +0.042). 1+3 against 1+1 is not clear for any model (8B +0.014 [-0.003, +0.031]); 1+3 against 3+3 is clearly negative for all three, for the 8B only just (-0.020 [-0.044, -0.000]).
