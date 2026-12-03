# A1: does the MLP add anything beyond cosine and color? (test, main pairs)

Planned in advance (tasks.md 13 A1). LR = logistic regression on standardized pair inputs (cosine of frozen features, HSV histogram similarity), fitted on train main pairs, C by val AUC. Every model: cutoff = max balanced accuracy on val main pairs. Differences are `model minus against` on identical test pairs (64 movies), 95% CI from 1,000 movie resamples. Slices: all, neighbor (positives against neighbor negatives), far. Twelve comparisons on three slices are read without multiple-comparison correction.

## Readings

- The learned gain is not a reweighting of cosine and color. On all test pairs, DINO `_fb` minus LR (DINO cosine + histogram) is +0.035 [+0.028, +0.042] balanced accuracy (AUC +0.048 [+0.042, +0.054]), Qwen `_fb` minus LR (Qwen cosine + histogram) +0.046 [+0.038, +0.055], DINO+CLIP `_fb` minus LR (DINO and CLIP cosine + histogram) +0.041 [+0.034, +0.049]. Against the LR on all four similarities (val AUC 0.7790) the gap stays: Qwen `_fb` +0.044 [+0.036, +0.052], DINO+CLIP `_fb` +0.039 [+0.031, +0.047]. The plain MLPs clear it too (DINO +0.025, Qwen +0.029, DINO+CLIP +0.029, all CIs above 0).
- The gap is smaller on neighbor negatives than on far ones (DINO `_fb` +0.029 against +0.042, Qwen `_fb` +0.041 against +0.051, DINO+CLIP `_fb` +0.034 against +0.048), so what the MLP adds helps most where the two shots are many scenes apart.
- CLIP is the exception: CLIP `_fb` ties its LR (+0.002 [-0.006, +0.011], AUC +0.010 [+0.001, +0.019]) and plain CLIP is below it (-0.012 [-0.020, -0.003]). With the center-cropped CLIP features (the crop drops about 40% of a wide frame, task 11) the MLP finds little beyond cosine and color.
- Color adds to cosine: LR (DINO cosine + histogram) minus DINO cosine alone +0.028 [+0.023, +0.034] balanced accuracy. The standardized histogram weight is as large as the cosine weight for DINO (+0.62 against +0.65) and larger for CLIP (+0.77 against +0.47) and Qwen (+0.72 against +0.63). Adding CLIP and Qwen cosine to DINO cosine + histogram adds only +0.006 [+0.002, +0.010]. Cosine of a generic feature under-uses the color that a 128-bin histogram carries.
- C barely matters (the widest val AUC range over the grid is 0.7788 to 0.7790), so the LR is not under-fitted by the choice of C.

## LR fits

| LR | inputs | C | val AUC | val AUC range over C | standardized coef |
|---|---|---|---|---|---|
| lr_dino | dino_cos + hist | 0.001 | 0.7714 | 0.7714 to 0.7714 | dino_cos +0.65, hist +0.62 |
| lr_clip | clip_cos + hist | 0.001 | 0.7665 | 0.7665 to 0.7665 | clip_cos +0.47, hist +0.77 |
| lr_qwen | qwen_cos + hist | 1 | 0.7756 | 0.7755 to 0.7756 | qwen_cos +0.63, hist +0.72 |
| lr_dino_clip | dino_cos + clip_cos + hist | 0.01 | 0.7754 | 0.7754 to 0.7754 | dino_cos +0.53, clip_cos +0.25, hist +0.63 |
| lr_all | dino_cos + clip_cos + qwen_cos + hist | 1 | 0.7790 | 0.7788 to 0.7790 | dino_cos +0.38, clip_cos +0.07, qwen_cos +0.36, hist +0.62 |

## Slice all

| model vs against | pairs | model bal | against bal | diff bal | model AUC | against AUC | diff AUC |
|---|---|---|---|---|---|---|---|
| dino_fb vs lr_dino | 33268 | 0.737 | 0.701 | +0.035 [+0.028, +0.042] | 0.815 | 0.767 | +0.048 [+0.042, +0.054] |
| dino vs lr_dino | 33268 | 0.727 | 0.701 | +0.025 [+0.018, +0.032] | 0.803 | 0.767 | +0.036 [+0.030, +0.042] |
| clip_fb vs lr_clip | 33268 | 0.700 | 0.697 | +0.002 [-0.006, +0.011] | 0.773 | 0.763 | +0.010 [+0.001, +0.019] |
| clip vs lr_clip | 33268 | 0.685 | 0.697 | -0.012 [-0.020, -0.003] | 0.757 | 0.763 | -0.005 [-0.014, +0.003] |
| qwen_fb vs lr_qwen | 33268 | 0.751 | 0.705 | +0.046 [+0.038, +0.055] | 0.828 | 0.772 | +0.056 [+0.048, +0.064] |
| qwen vs lr_qwen | 33268 | 0.734 | 0.705 | +0.029 [+0.021, +0.037] | 0.812 | 0.772 | +0.040 [+0.033, +0.049] |
| dino_clip_fb vs lr_dino_clip | 33268 | 0.746 | 0.705 | +0.041 [+0.034, +0.049] | 0.826 | 0.771 | +0.054 [+0.048, +0.061] |
| dino_clip vs lr_dino_clip | 33268 | 0.735 | 0.705 | +0.029 [+0.023, +0.037] | 0.813 | 0.771 | +0.042 [+0.036, +0.048] |
| qwen_fb vs lr_all | 33268 | 0.751 | 0.708 | +0.044 [+0.036, +0.052] | 0.828 | 0.775 | +0.053 [+0.044, +0.061] |
| dino_clip_fb vs lr_all | 33268 | 0.746 | 0.708 | +0.039 [+0.031, +0.047] | 0.826 | 0.775 | +0.051 [+0.044, +0.057] |
| lr_dino vs dino_cos | 33268 | 0.701 | 0.673 | +0.028 [+0.023, +0.034] | 0.767 | 0.733 | +0.034 [+0.029, +0.039] |
| lr_all vs lr_dino | 33268 | 0.708 | 0.701 | +0.006 [+0.002, +0.010] | 0.775 | 0.767 | +0.008 [+0.005, +0.011] |

## Slice neighbor

| model vs against | pairs | model bal | against bal | diff bal | model AUC | against AUC | diff AUC |
|---|---|---|---|---|---|---|---|
| dino_fb vs lr_dino | 24942 | 0.710 | 0.681 | +0.029 [+0.021, +0.037] | 0.784 | 0.743 | +0.041 [+0.035, +0.048] |
| dino vs lr_dino | 24942 | 0.701 | 0.681 | +0.019 [+0.011, +0.027] | 0.772 | 0.743 | +0.029 [+0.022, +0.036] |
| clip_fb vs lr_clip | 24942 | 0.676 | 0.673 | +0.004 [-0.006, +0.013] | 0.743 | 0.735 | +0.008 [-0.001, +0.017] |
| clip vs lr_clip | 24942 | 0.663 | 0.673 | -0.010 [-0.019, -0.001] | 0.727 | 0.735 | -0.008 [-0.017, +0.000] |
| qwen_fb vs lr_qwen | 24942 | 0.724 | 0.683 | +0.041 [+0.032, +0.051] | 0.796 | 0.746 | +0.050 [+0.041, +0.058] |
| qwen vs lr_qwen | 24942 | 0.706 | 0.683 | +0.023 [+0.015, +0.032] | 0.781 | 0.746 | +0.035 [+0.026, +0.043] |
| dino_clip_fb vs lr_dino_clip | 24942 | 0.717 | 0.683 | +0.034 [+0.024, +0.043] | 0.792 | 0.746 | +0.046 [+0.038, +0.054] |
| dino_clip vs lr_dino_clip | 24942 | 0.705 | 0.683 | +0.021 [+0.012, +0.031] | 0.780 | 0.746 | +0.034 [+0.026, +0.041] |
| qwen_fb vs lr_all | 24942 | 0.724 | 0.685 | +0.039 [+0.030, +0.049] | 0.796 | 0.750 | +0.046 [+0.037, +0.054] |
| dino_clip_fb vs lr_all | 24942 | 0.717 | 0.685 | +0.032 [+0.023, +0.042] | 0.792 | 0.750 | +0.042 [+0.034, +0.050] |
| lr_dino vs dino_cos | 24942 | 0.681 | 0.659 | +0.022 [+0.016, +0.028] | 0.743 | 0.716 | +0.026 [+0.021, +0.032] |
| lr_all vs lr_dino | 24942 | 0.685 | 0.681 | +0.003 [-0.001, +0.008] | 0.750 | 0.743 | +0.007 [+0.005, +0.010] |

## Slice far

| model vs against | pairs | model bal | against bal | diff bal | model AUC | against AUC | diff AUC |
|---|---|---|---|---|---|---|---|
| dino_fb vs lr_dino | 24960 | 0.763 | 0.721 | +0.042 [+0.035, +0.049] | 0.846 | 0.792 | +0.054 [+0.048, +0.061] |
| dino vs lr_dino | 24960 | 0.752 | 0.721 | +0.031 [+0.024, +0.038] | 0.833 | 0.792 | +0.042 [+0.035, +0.048] |
| clip_fb vs lr_clip | 24960 | 0.723 | 0.721 | +0.001 [-0.008, +0.011] | 0.802 | 0.790 | +0.012 [+0.002, +0.022] |
| clip vs lr_clip | 24960 | 0.707 | 0.721 | -0.014 [-0.023, -0.004] | 0.788 | 0.790 | -0.003 [-0.012, +0.008] |
| qwen_fb vs lr_qwen | 24960 | 0.779 | 0.728 | +0.051 [+0.042, +0.061] | 0.860 | 0.798 | +0.062 [+0.053, +0.071] |
| qwen vs lr_qwen | 24960 | 0.762 | 0.728 | +0.035 [+0.025, +0.044] | 0.844 | 0.798 | +0.046 [+0.037, +0.055] |
| dino_clip_fb vs lr_dino_clip | 24960 | 0.776 | 0.727 | +0.048 [+0.042, +0.056] | 0.859 | 0.797 | +0.063 [+0.056, +0.070] |
| dino_clip vs lr_dino_clip | 24960 | 0.764 | 0.727 | +0.037 [+0.031, +0.045] | 0.846 | 0.797 | +0.049 [+0.043, +0.056] |
| qwen_fb vs lr_all | 24960 | 0.779 | 0.730 | +0.049 [+0.040, +0.058] | 0.860 | 0.800 | +0.059 [+0.050, +0.069] |
| dino_clip_fb vs lr_all | 24960 | 0.776 | 0.730 | +0.045 [+0.038, +0.053] | 0.859 | 0.800 | +0.059 [+0.052, +0.066] |
| lr_dino vs dino_cos | 24960 | 0.721 | 0.687 | +0.035 [+0.029, +0.041] | 0.792 | 0.750 | +0.042 [+0.036, +0.048] |
| lr_all vs lr_dino | 24960 | 0.730 | 0.721 | +0.009 [+0.004, +0.014] | 0.800 | 0.792 | +0.009 [+0.006, +0.012] |
