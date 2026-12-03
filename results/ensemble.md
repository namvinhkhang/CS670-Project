# Val-fitted ensembles (test, task 13 C1)

Test movies (64), all pairs of the main set. Cutoffs are fit on val only. Cells: value (±half-width of the 95% CI from resampling test movies 1000 times). MLP rows are the mean logit of 5 seeds. `*` on a difference means the CI excludes 0.

Ensembles from task 13 C1 (`further_c1.py --preds-dir results`): logistic regression on the standardized scores, fitted on the 4,443 val pairs the VLM scored, cutoff = max balanced accuracy on those same pairs (evaluate.py refits it there and gets the same value). `ens2` = Qwen `_fb` + DINO+CLIP `_fb`, `ens3` = VLM + both MLPs; both are scored only where the VLM scored (every test main pair, no other-movie pairs). Planned in tasks.md 13 C1 as a combiner; reported here with the full breakdown at the user's request (2026-12-03). Slices use MovieNet img_1 boxes, as in `eval.md`.

## Overall and negative tier, balanced accuracy

Positives against all negatives, against neighbor-scene negatives, against far negatives, and the reference other-movie negatives (the VLM was not scored on those).

| model | all (n=33268) | neighbor (n=24942) | far (n=24960) | other_movie (n=19834) |
|---|---|---|---|---|
| zero-shot VLM | 0.739 (±0.009) | 0.710 (±0.011) | 0.768 (±0.009) |  |
| MLP DINO+CLIP _fb | 0.746 (±0.010) | 0.717 (±0.014) | 0.775 (±0.010) | 0.847 (±0.009) |
| MLP Qwen emb. _fb | 0.751 (±0.010) | 0.724 (±0.012) | 0.779 (±0.009) | 0.853 (±0.009) |
| ensemble Qwen _fb + DINO+CLIP _fb | 0.763 (±0.010) | 0.734 (±0.013) | 0.793 (±0.009) |  |
| ensemble VLM + Qwen _fb + DINO+CLIP _fb | 0.767 (±0.010) | 0.737 (±0.013) | 0.796 (±0.009) |  |

The val-fitted ensemble of the VLM and the two `_fb` MLPs is the best scorer on test: 0.767 balanced accuracy on all pairs, 0.737 on neighbor and 0.796 on far negatives, against 0.751, 0.724 and 0.779 for the best single model (Qwen `_fb`). The two MLPs without the VLM reach 0.763, so most of the gain needs no VLM. Neighbor negatives stay the hardest tier for every row.

## Overall and negative tier, ROC-AUC

Same pairs, threshold free.

| model | all (n=33268) | neighbor (n=24942) | far (n=24960) |
|---|---|---|---|
| zero-shot VLM | 0.816 (±0.010) | 0.780 (±0.012) | 0.851 (±0.009) |
| MLP DINO+CLIP _fb | 0.826 (±0.011) | 0.792 (±0.015) | 0.859 (±0.010) |
| MLP Qwen emb. _fb | 0.828 (±0.010) | 0.795 (±0.013) | 0.860 (±0.009) |
| ensemble Qwen _fb + DINO+CLIP _fb | 0.845 (±0.011) | 0.811 (±0.015) | 0.879 (±0.009) |
| ensemble VLM + Qwen _fb + DINO+CLIP _fb | 0.849 (±0.010) | 0.814 (±0.014) | 0.884 (±0.008) |

Same order without a threshold: ensemble 0.849, two-MLP ensemble 0.845, Qwen `_fb` 0.828, DINO+CLIP `_fb` 0.826, VLM 0.816 on all pairs.

## Near-identical different-scene pairs removed, balanced accuracy

Column = histogram-similarity cutoff above which a different-scene pair counts as near-identical and is dropped. The whole sweep is shown, no cutoff is chosen.

| model | ni_0.60 (n=32388) | ni_0.65 (n=32815) | ni_0.70 (n=33069) | ni_0.75 (n=33185) | ni_0.80 (n=33241) | ni_0.85 (n=33259) | ni_0.90 (n=33265) | ni_0.95 (n=33268) |
|---|---|---|---|---|---|---|---|---|
| zero-shot VLM | 0.748 (±0.009) | 0.744 (±0.009) | 0.741 (±0.009) | 0.740 (±0.009) | 0.739 (±0.009) | 0.739 (±0.009) | 0.739 (±0.009) | 0.739 (±0.009) |
| MLP DINO+CLIP _fb | 0.756 (±0.011) | 0.752 (±0.010) | 0.749 (±0.010) | 0.748 (±0.010) | 0.747 (±0.010) | 0.746 (±0.010) | 0.746 (±0.010) | 0.746 (±0.010) |
| MLP Qwen emb. _fb | 0.759 (±0.009) | 0.756 (±0.010) | 0.754 (±0.010) | 0.753 (±0.010) | 0.752 (±0.010) | 0.752 (±0.010) | 0.751 (±0.010) | 0.751 (±0.010) |
| ensemble Qwen _fb + DINO+CLIP _fb | 0.773 (±0.010) | 0.769 (±0.010) | 0.766 (±0.010) | 0.765 (±0.010) | 0.764 (±0.010) | 0.763 (±0.010) | 0.763 (±0.010) | 0.763 (±0.010) |
| ensemble VLM + Qwen _fb + DINO+CLIP _fb | 0.776 (±0.010) | 0.772 (±0.010) | 0.769 (±0.010) | 0.768 (±0.010) | 0.767 (±0.010) | 0.767 (±0.010) | 0.767 (±0.010) | 0.767 (±0.010) |

Dropping near-identical different-scene pairs raises every row by about the same small amount (ensemble 0.767 to 0.776, VLM 0.739 to 0.748 at cutoff 0.60), so the ensemble gain does not come from near-duplicates.

## Same-scene pairs by shot gap inside the scene, recall

Share of same-scene pairs called same, by the number of shots between the two frames.

| model | gap_1-2 (n=7088) | gap_3-7 (n=5379) | gap_8-20 (n=3026) | gap_21+ (n=1141) |
|---|---|---|---|---|
| zero-shot VLM | 0.715 (±0.019) | 0.669 (±0.025) | 0.637 (±0.030) | 0.518 (±0.042) |
| MLP DINO+CLIP _fb | 0.775 (±0.016) | 0.730 (±0.019) | 0.676 (±0.026) | 0.571 (±0.045) |
| MLP Qwen emb. _fb | 0.802 (±0.014) | 0.737 (±0.018) | 0.683 (±0.025) | 0.607 (±0.041) |
| ensemble Qwen _fb + DINO+CLIP _fb | 0.799 (±0.015) | 0.743 (±0.018) | 0.685 (±0.027) | 0.584 (±0.046) |
| ensemble VLM + Qwen _fb + DINO+CLIP _fb | 0.770 (±0.016) | 0.713 (±0.021) | 0.665 (±0.026) | 0.556 (±0.048) |

The ensemble gains on negatives, not on hard positives: its recall is below Qwen `_fb` in every gap bin (gap 1-2 0.770 against 0.802, gap 21+ 0.556 against 0.607), because its val cutoff calls "different" more often, as the VLM does (C1). Recall still falls with the gap for every row (ensemble 0.770 to 0.556).

## Same-scene pairs by scene length, recall

Share of same-scene pairs called same, by the number of shots in the scene.

| model | len_2-3 (n=1869) | len_4-9 (n=5437) | len_10-29 (n=6258) | len_30+ (n=3070) |
|---|---|---|---|---|
| zero-shot VLM | 0.706 (±0.027) | 0.690 (±0.025) | 0.681 (±0.023) | 0.605 (±0.035) |
| MLP DINO+CLIP _fb | 0.764 (±0.030) | 0.754 (±0.018) | 0.729 (±0.019) | 0.659 (±0.030) |
| MLP Qwen emb. _fb | 0.803 (±0.024) | 0.769 (±0.017) | 0.746 (±0.019) | 0.671 (±0.030) |
| ensemble Qwen _fb + DINO+CLIP _fb | 0.793 (±0.027) | 0.771 (±0.016) | 0.745 (±0.018) | 0.670 (±0.033) |
| ensemble VLM + Qwen _fb + DINO+CLIP _fb | 0.767 (±0.029) | 0.741 (±0.019) | 0.718 (±0.020) | 0.647 (±0.033) |

Same by scene length: ensemble recall 0.767 for 2 to 3 shots down to 0.647 for 30+ shots, below Qwen `_fb` in every bin.

## Same-scene pairs by color-histogram similarity, recall

Share of same-scene pairs called same, by HSV similarity of the pair (the histogram row is circular).

| model | sim_lt0.3 (n=2871) | sim_0.3-0.5 (n=5544) | sim_0.5-0.7 (n=5978) | sim_ge0.7 (n=2241) |
|---|---|---|---|---|
| zero-shot VLM | 0.401 (±0.034) | 0.584 (±0.027) | 0.782 (±0.020) | 0.949 (±0.015) |
| MLP DINO+CLIP _fb | 0.454 (±0.028) | 0.657 (±0.021) | 0.837 (±0.014) | 0.965 (±0.010) |
| MLP Qwen emb. _fb | 0.538 (±0.036) | 0.693 (±0.022) | 0.820 (±0.017) | 0.946 (±0.017) |
| ensemble Qwen _fb + DINO+CLIP _fb | 0.484 (±0.033) | 0.679 (±0.024) | 0.850 (±0.013) | 0.964 (±0.010) |
| ensemble VLM + Qwen _fb + DINO+CLIP _fb | 0.436 (±0.035) | 0.642 (±0.022) | 0.831 (±0.015) | 0.963 (±0.011) |

Color-different positives stay the weakest point: below similarity 0.3 the ensemble finds 0.436 of them, fewer than Qwen `_fb` (0.538) and the two-MLP ensemble (0.484). Combining does not fix the color failure.

## Shot scale of the two shots, balanced accuracy

Largest person box share of the frame on img_1, cut at terciles of the train shots. Only pairs with boxes on both shots (about 27%), `boxes_both` is the reference for that subset.

| model | boxes_both (n=9151) | scale_wide+wide (n=1050) | scale_wide+medium (n=1844) | scale_wide+close (n=1685) | scale_medium+medium (n=1168) | scale_medium+close (n=1982) | scale_close+close (n=1422) | scale_same (n=3640) | scale_diff (n=5511) |
|---|---|---|---|---|---|---|---|---|---|
| zero-shot VLM | 0.758 (±0.013) | 0.773 (±0.022) | 0.778 (±0.024) | 0.741 (±0.027) | 0.769 (±0.020) | 0.748 (±0.024) | 0.726 (±0.025) | 0.754 (±0.018) | 0.757 (±0.017) |
| MLP DINO+CLIP _fb | 0.765 (±0.018) | 0.766 (±0.028) | 0.756 (±0.023) | 0.734 (±0.031) | 0.779 (±0.026) | 0.771 (±0.023) | 0.760 (±0.030) | 0.768 (±0.022) | 0.757 (±0.019) |
| MLP Qwen emb. _fb | 0.767 (±0.017) | 0.776 (±0.028) | 0.779 (±0.027) | 0.750 (±0.023) | 0.782 (±0.027) | 0.756 (±0.020) | 0.744 (±0.034) | 0.766 (±0.023) | 0.764 (±0.018) |
| ensemble Qwen _fb + DINO+CLIP _fb | 0.780 (±0.017) | 0.785 (±0.031) | 0.776 (±0.021) | 0.752 (±0.026) | 0.801 (±0.024) | 0.782 (±0.024) | 0.764 (±0.034) | 0.783 (±0.021) | 0.773 (±0.018) |
| ensemble VLM + Qwen _fb + DINO+CLIP _fb | 0.784 (±0.015) | 0.788 (±0.025) | 0.782 (±0.023) | 0.763 (±0.026) | 0.805 (±0.020) | 0.783 (±0.021) | 0.764 (±0.031) | 0.785 (±0.019) | 0.779 (±0.018) |

With MovieNet boxes (27% of pairs) the ensemble is highest or tied highest in every cell (boxes_both 0.784). Each row's lowest cell is wide+close or close+close (ensemble 0.763 and 0.764, inside the noise of each other).

## People in view (img_1 boxes), balanced accuracy

Number of person boxes per shot (3 means 3 or more), unordered pair of the two shots.

| model | people_1+1 (n=3306) | people_1+2 (n=2496) | people_1+3 (n=1383) | people_2+2 (n=764) | people_2+3 (n=785) | people_3+3 (n=417) |
|---|---|---|---|---|---|---|
| zero-shot VLM | 0.721 (±0.018) | 0.761 (±0.022) | 0.759 (±0.027) | 0.824 (±0.025) | 0.782 (±0.024) | 0.798 (±0.056) |
| MLP DINO+CLIP _fb | 0.751 (±0.022) | 0.768 (±0.022) | 0.738 (±0.028) | 0.805 (±0.026) | 0.768 (±0.033) | 0.761 (±0.047) |
| MLP Qwen emb. _fb | 0.741 (±0.025) | 0.762 (±0.018) | 0.760 (±0.020) | 0.806 (±0.031) | 0.801 (±0.032) | 0.800 (±0.045) |
| ensemble Qwen _fb + DINO+CLIP _fb | 0.762 (±0.023) | 0.778 (±0.019) | 0.769 (±0.024) | 0.804 (±0.028) | 0.806 (±0.031) | 0.784 (±0.044) |
| ensemble VLM + Qwen _fb + DINO+CLIP _fb | 0.763 (±0.022) | 0.783 (±0.020) | 0.771 (±0.021) | 0.828 (±0.024) | 0.802 (±0.032) | 0.796 (±0.043) |

Single-person pairs (1+1) are the lowest cell of every row except DINO+CLIP `_fb` (lowest 1+3, 0.738): ensemble 0.763, VLM 0.721. The VLM's best cell, two people on both shots (0.824), carries into the ensemble (0.828).

## Paired differences

Difference in balanced accuracy and AUC on identical pairs, both models scored on the same resampled movies. Place is compared on its own 98-movie pairs.

| model minus reference | reference | all, bal | neighbor, bal | far, bal | all, AUC |
|---|---|---|---|---|---|
| zero-shot VLM | MLP DINO+CLIP _fb | -0.007 [-0.015, -0.000]* | -0.007 [-0.016, +0.002] | -0.008 [-0.015, -0.000]* | -0.010 [-0.016, -0.004]* |
| MLP Qwen emb. _fb | MLP DINO+CLIP _fb | +0.005 [-0.002, +0.012] | +0.007 [-0.001, +0.015] | +0.004 [-0.004, +0.011] | +0.002 [-0.004, +0.008] |
| ensemble Qwen _fb + DINO+CLIP _fb | MLP DINO+CLIP _fb | +0.017 [+0.013, +0.021]* | +0.017 [+0.012, +0.022]* | +0.017 [+0.013, +0.022]* | +0.019 [+0.017, +0.022]* |
| ensemble VLM + Qwen _fb + DINO+CLIP _fb | MLP DINO+CLIP _fb | +0.020 [+0.016, +0.025]* | +0.021 [+0.015, +0.025]* | +0.020 [+0.015, +0.025]* | +0.023 [+0.020, +0.027]* |
| MLP DINO+CLIP _fb | zero-shot VLM | +0.007 [+0.000, +0.015]* | +0.007 [-0.002, +0.016] | +0.008 [+0.000, +0.015]* | +0.010 [+0.004, +0.016]* |
| MLP Qwen emb. _fb | zero-shot VLM | +0.013 [+0.007, +0.019]* | +0.014 [+0.007, +0.021]* | +0.011 [+0.005, +0.018]* | +0.012 [+0.008, +0.016]* |
| ensemble Qwen _fb + DINO+CLIP _fb | zero-shot VLM | +0.025 [+0.019, +0.030]* | +0.024 [+0.016, +0.031]* | +0.025 [+0.019, +0.031]* | +0.030 [+0.025, +0.034]* |
| ensemble VLM + Qwen _fb + DINO+CLIP _fb | zero-shot VLM | +0.028 [+0.023, +0.033]* | +0.028 [+0.021, +0.034]* | +0.028 [+0.023, +0.033]* | +0.034 [+0.030, +0.037]* |

On identical pairs the ensemble beats DINO+CLIP `_fb` (the input with the higher val AUC on the fitting pairs) by +0.020 [+0.016, +0.025] balanced accuracy and +0.023 [+0.020, +0.027] AUC, and the VLM by +0.028 [+0.023, +0.033], with CIs above 0 on both negative tiers. The two MLPs alone give +0.017 [+0.013, +0.021] over DINO+CLIP `_fb`. It is a separate reported row, not the headline model: its val AUC (0.8460 in `further_c1.md`) is in-sample, so the headline rule cannot be applied to it. Caveats: the MLP val scores are slightly optimistic (epoch chosen on val), and the full ensemble needs a VLM pass over every pair on top of the MLPs; the two-MLP ensemble does not.
