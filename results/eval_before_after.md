# After minus before the fallbacks (test)

Test movies (64). Each cell: difference between the two versions of the same model family on identical pairs, 95% CI from resampling test movies 1000 times, `*` = CI excludes 0. MLP rows are 5-seed ensembles. Place is on its own 98 movies.

## Overall and negative tier, balanced accuracy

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

## Near-identical different-scene pairs removed, balanced accuracy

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

## Same-scene pairs by shot gap inside the scene, recall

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

## Same-scene pairs by scene length, recall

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

## Same-scene pairs by color-histogram similarity, recall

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

## Shot scale of the two shots, balanced accuracy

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

## People in view (img_1 boxes), balanced accuracy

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
