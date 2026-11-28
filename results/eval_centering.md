# Centering ablation: with minus without per-movie centering (test)

Test movies (64). Each cell: difference between the two versions of the same model family on identical pairs, 95% CI from resampling test movies 1000 times, `*` = CI excludes 0. MLP rows are 5-seed ensembles. Place is on its own 98 movies.

## Overall and negative tier, balanced accuracy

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

## Near-identical different-scene pairs removed, balanced accuracy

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

## Same-scene pairs by shot gap inside the scene, recall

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

## Same-scene pairs by scene length, recall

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

## Same-scene pairs by color-histogram similarity, recall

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

## Shot scale of the two shots, balanced accuracy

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

## People in view (img_1 boxes), balanced accuracy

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
