# A1: does the MLP add anything beyond cosine and color? (test, main pairs)

Planned in advance (tasks.md 13 A1). LR = logistic regression on standardized pair inputs (cosine of frozen features, HSV histogram similarity), fitted on train main pairs, C by val AUC. Every model: cutoff = max balanced accuracy on val main pairs. Differences are `model minus against` on identical test pairs (64 movies), 95% CI from 1,000 movie resamples. Slices: all, neighbor (positives against neighbor negatives), far. Twelve comparisons on three slices are read without multiple-comparison correction.

## LR fits

| LR | inputs | C | val AUC | val AUC range over C | standardized coef |
|---|---|---|---|---|---|
| lr_dino | dino_cos + hist | 0.001 | 0.7883 | 0.7882 to 0.7883 | dino_cos +0.82, hist +0.57 |
| lr_clip | clip_cos + hist | 0.001 | 0.7665 | 0.7665 to 0.7665 | clip_cos +0.47, hist +0.77 |
| lr_qwen | qwen_cos + hist | 1 | 0.7756 | 0.7755 to 0.7756 | qwen_cos +0.63, hist +0.72 |
| lr_dino_clip | dino_cos + clip_cos + hist | 0.001 | 0.7886 | 0.7885 to 0.7886 | dino_cos +0.75, clip_cos +0.11, hist +0.57 |
| lr_all | dino_cos + clip_cos + qwen_cos + hist | 0.01 | 0.7889 | 0.7888 to 0.7889 | dino_cos +0.76, clip_cos +0.02, qwen_cos +0.13, hist +0.58 |

## Slice all

| model vs against | pairs | model bal | against bal | diff bal | model AUC | against AUC | diff AUC |
|---|---|---|---|---|---|---|---|
| dino_fb vs lr_dino | 33268 | 0.763 | 0.715 | +0.047 [+0.040, +0.055] | 0.840 | 0.784 | +0.056 [+0.050, +0.061] |
| dino vs lr_dino | 33268 | 0.750 | 0.715 | +0.034 [+0.028, +0.041] | 0.828 | 0.784 | +0.044 [+0.039, +0.049] |
| clip_fb vs lr_clip | 33268 | 0.700 | 0.697 | +0.002 [-0.006, +0.011] | 0.773 | 0.763 | +0.010 [+0.001, +0.019] |
| clip vs lr_clip | 33268 | 0.685 | 0.697 | -0.012 [-0.020, -0.003] | 0.757 | 0.763 | -0.005 [-0.014, +0.003] |
| qwen_fb vs lr_qwen | 33268 | 0.751 | 0.705 | +0.046 [+0.038, +0.055] | 0.828 | 0.772 | +0.056 [+0.048, +0.064] |
| qwen vs lr_qwen | 33268 | 0.734 | 0.705 | +0.029 [+0.021, +0.037] | 0.812 | 0.772 | +0.040 [+0.033, +0.049] |
| dino_clip_fb vs lr_dino_clip | 33268 | 0.767 | 0.716 | +0.051 [+0.044, +0.058] | 0.845 | 0.785 | +0.060 [+0.054, +0.066] |
| dino_clip vs lr_dino_clip | 33268 | 0.752 | 0.716 | +0.036 [+0.030, +0.042] | 0.832 | 0.785 | +0.048 [+0.042, +0.053] |
| qwen_fb vs lr_all | 33268 | 0.751 | 0.717 | +0.035 [+0.026, +0.043] | 0.828 | 0.785 | +0.043 [+0.035, +0.050] |
| dino_clip_fb vs lr_all | 33268 | 0.767 | 0.717 | +0.050 [+0.043, +0.058] | 0.845 | 0.785 | +0.060 [+0.054, +0.066] |
| lr_dino vs dino_cos | 33268 | 0.715 | 0.695 | +0.020 [+0.015, +0.024] | 0.784 | 0.759 | +0.025 [+0.020, +0.030] |
| lr_all vs lr_dino | 33268 | 0.717 | 0.715 | +0.002 [-0.000, +0.003] | 0.785 | 0.784 | +0.001 [+0.000, +0.002] |

## Slice neighbor

| model vs against | pairs | model bal | against bal | diff bal | model AUC | against AUC | diff AUC |
|---|---|---|---|---|---|---|---|
| dino_fb vs lr_dino | 24942 | 0.734 | 0.692 | +0.041 [+0.034, +0.049] | 0.807 | 0.757 | +0.050 [+0.043, +0.056] |
| dino vs lr_dino | 24942 | 0.720 | 0.692 | +0.028 [+0.020, +0.035] | 0.795 | 0.757 | +0.037 [+0.031, +0.044] |
| clip_fb vs lr_clip | 24942 | 0.676 | 0.673 | +0.004 [-0.006, +0.013] | 0.743 | 0.735 | +0.008 [-0.001, +0.017] |
| clip vs lr_clip | 24942 | 0.663 | 0.673 | -0.010 [-0.019, -0.001] | 0.727 | 0.735 | -0.008 [-0.017, +0.000] |
| qwen_fb vs lr_qwen | 24942 | 0.724 | 0.683 | +0.041 [+0.032, +0.051] | 0.796 | 0.746 | +0.050 [+0.041, +0.058] |
| qwen vs lr_qwen | 24942 | 0.706 | 0.683 | +0.023 [+0.015, +0.032] | 0.781 | 0.746 | +0.035 [+0.026, +0.043] |
| dino_clip_fb vs lr_dino_clip | 24942 | 0.736 | 0.693 | +0.043 [+0.035, +0.051] | 0.811 | 0.758 | +0.053 [+0.046, +0.060] |
| dino_clip vs lr_dino_clip | 24942 | 0.723 | 0.693 | +0.031 [+0.023, +0.038] | 0.798 | 0.758 | +0.041 [+0.034, +0.047] |
| qwen_fb vs lr_all | 24942 | 0.724 | 0.693 | +0.030 [+0.021, +0.040] | 0.796 | 0.759 | +0.037 [+0.028, +0.045] |
| dino_clip_fb vs lr_all | 24942 | 0.736 | 0.693 | +0.042 [+0.034, +0.051] | 0.811 | 0.759 | +0.052 [+0.046, +0.059] |
| lr_dino vs dino_cos | 24942 | 0.692 | 0.676 | +0.016 [+0.011, +0.021] | 0.757 | 0.738 | +0.019 [+0.015, +0.024] |
| lr_all vs lr_dino | 24942 | 0.693 | 0.692 | +0.001 [-0.001, +0.003] | 0.759 | 0.757 | +0.001 [+0.000, +0.002] |

## Slice far

| model vs against | pairs | model bal | against bal | diff bal | model AUC | against AUC | diff AUC |
|---|---|---|---|---|---|---|---|
| dino_fb vs lr_dino | 24960 | 0.791 | 0.738 | +0.054 [+0.046, +0.062] | 0.873 | 0.811 | +0.062 [+0.056, +0.068] |
| dino vs lr_dino | 24960 | 0.779 | 0.738 | +0.041 [+0.034, +0.049] | 0.861 | 0.811 | +0.050 [+0.045, +0.056] |
| clip_fb vs lr_clip | 24960 | 0.723 | 0.721 | +0.001 [-0.008, +0.011] | 0.802 | 0.790 | +0.012 [+0.002, +0.022] |
| clip vs lr_clip | 24960 | 0.707 | 0.721 | -0.014 [-0.023, -0.004] | 0.788 | 0.790 | -0.003 [-0.012, +0.008] |
| qwen_fb vs lr_qwen | 24960 | 0.779 | 0.728 | +0.051 [+0.042, +0.061] | 0.860 | 0.798 | +0.062 [+0.053, +0.071] |
| qwen vs lr_qwen | 24960 | 0.762 | 0.728 | +0.035 [+0.025, +0.044] | 0.844 | 0.798 | +0.046 [+0.037, +0.055] |
| dino_clip_fb vs lr_dino_clip | 24960 | 0.798 | 0.740 | +0.058 [+0.051, +0.066] | 0.879 | 0.811 | +0.068 [+0.061, +0.074] |
| dino_clip vs lr_dino_clip | 24960 | 0.781 | 0.740 | +0.041 [+0.035, +0.048] | 0.866 | 0.811 | +0.055 [+0.049, +0.061] |
| qwen_fb vs lr_all | 24960 | 0.779 | 0.740 | +0.039 [+0.030, +0.048] | 0.860 | 0.811 | +0.049 [+0.040, +0.057] |
| dino_clip_fb vs lr_all | 24960 | 0.798 | 0.740 | +0.058 [+0.051, +0.066] | 0.879 | 0.811 | +0.068 [+0.062, +0.074] |
| lr_dino vs dino_cos | 24960 | 0.738 | 0.715 | +0.023 [+0.018, +0.028] | 0.811 | 0.779 | +0.031 [+0.026, +0.036] |
| lr_all vs lr_dino | 24960 | 0.740 | 0.738 | +0.002 [+0.000, +0.004] | 0.811 | 0.811 | +0.001 [-0.000, +0.002] |
