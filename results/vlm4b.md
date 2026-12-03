# Qwen3-VL-4B zero-shot (test)

Test movies (64), all pairs of the main set. Cutoffs are fit on val only. Cells: value (±half-width of the 95% CI from resampling test movies 1000 times). MLP rows are the mean logit of 5 seeds. `*` on a difference means the CI excludes 0.

Qwen3-VL-4B-Instruct (rev ebb281ec, bf16), same prompt, score (logit Yes minus No, both frame orders) and pairs as the 2B VLM; cutoff from its 4,000 val pairs. Run at the user's request (2026-12-03). Ensembles: logistic regression on VLM + Qwen `_fb` + DINO+CLIP `_fb`, fitted and cut on the val pairs that VLM scored. VLM rows have no other-movie pairs. Slices use MovieNet img_1 boxes, as in `eval.md`. In the second difference table "zero-shot VLM" is the 2B.

## Overall and negative tier, balanced accuracy

Positives against all negatives, against neighbor-scene negatives, against far negatives, and the reference other-movie negatives (the VLM was not scored on those).

| model | all (n=33268) | neighbor (n=24942) | far (n=24960) | other_movie (n=19834) |
|---|---|---|---|---|
| zero-shot VLM 2B | 0.739 (±0.009) | 0.710 (±0.011) | 0.768 (±0.009) |  |
| zero-shot VLM 4B | 0.747 (±0.010) | 0.719 (±0.011) | 0.774 (±0.010) |  |
| MLP DINO+CLIP _fb | 0.746 (±0.010) | 0.717 (±0.014) | 0.775 (±0.010) | 0.847 (±0.009) |
| MLP Qwen emb. _fb | 0.751 (±0.010) | 0.724 (±0.012) | 0.779 (±0.009) | 0.853 (±0.009) |
| ensemble VLM 2B + both MLPs | 0.767 (±0.010) | 0.737 (±0.013) | 0.796 (±0.009) |  |
| ensemble VLM 4B + both MLPs | 0.771 (±0.010) | 0.742 (±0.012) | 0.801 (±0.009) |  |

Qwen3-VL-4B zero-shot reaches 0.747 balanced accuracy on all test pairs (2B 0.739), 0.719 on neighbor and 0.774 on far negatives, level with the `_fb` MLPs (DINO+CLIP 0.746, Qwen 0.751). With the 4B in place of the 2B the val-fitted ensemble reaches 0.771 (2B ensemble 0.767), the best row so far. Neighbor negatives stay the hardest tier for every row.

## Overall and negative tier, ROC-AUC

Same pairs, threshold free.

| model | all (n=33268) | neighbor (n=24942) | far (n=24960) |
|---|---|---|---|
| zero-shot VLM 2B | 0.816 (±0.010) | 0.780 (±0.012) | 0.851 (±0.009) |
| zero-shot VLM 4B | 0.832 (±0.011) | 0.796 (±0.013) | 0.867 (±0.010) |
| MLP DINO+CLIP _fb | 0.826 (±0.011) | 0.792 (±0.015) | 0.859 (±0.010) |
| MLP Qwen emb. _fb | 0.828 (±0.010) | 0.795 (±0.013) | 0.860 (±0.009) |
| ensemble VLM 2B + both MLPs | 0.849 (±0.010) | 0.814 (±0.014) | 0.884 (±0.008) |
| ensemble VLM 4B + both MLPs | 0.855 (±0.010) | 0.820 (±0.014) | 0.890 (±0.009) |

Without a threshold the 4B is the best single scorer: 0.832 against 0.828 for Qwen `_fb`, 0.826 for DINO+CLIP `_fb` and 0.816 for the 2B; the 4B ensemble reaches 0.855.

## Near-identical different-scene pairs removed, balanced accuracy

Column = histogram-similarity cutoff above which a different-scene pair counts as near-identical and is dropped. The whole sweep is shown, no cutoff is chosen.

| model | ni_0.60 (n=32388) | ni_0.65 (n=32815) | ni_0.70 (n=33069) | ni_0.75 (n=33185) | ni_0.80 (n=33241) | ni_0.85 (n=33259) | ni_0.90 (n=33265) | ni_0.95 (n=33268) |
|---|---|---|---|---|---|---|---|---|
| zero-shot VLM 2B | 0.748 (±0.009) | 0.744 (±0.009) | 0.741 (±0.009) | 0.740 (±0.009) | 0.739 (±0.009) | 0.739 (±0.009) | 0.739 (±0.009) | 0.739 (±0.009) |
| zero-shot VLM 4B | 0.755 (±0.009) | 0.752 (±0.009) | 0.749 (±0.010) | 0.748 (±0.010) | 0.747 (±0.010) | 0.747 (±0.010) | 0.747 (±0.010) | 0.747 (±0.010) |
| MLP DINO+CLIP _fb | 0.756 (±0.011) | 0.752 (±0.010) | 0.749 (±0.010) | 0.748 (±0.010) | 0.747 (±0.010) | 0.746 (±0.010) | 0.746 (±0.010) | 0.746 (±0.010) |
| MLP Qwen emb. _fb | 0.759 (±0.009) | 0.756 (±0.010) | 0.754 (±0.010) | 0.753 (±0.010) | 0.752 (±0.010) | 0.752 (±0.010) | 0.751 (±0.010) | 0.751 (±0.010) |
| ensemble VLM 2B + both MLPs | 0.776 (±0.010) | 0.772 (±0.010) | 0.769 (±0.010) | 0.768 (±0.010) | 0.767 (±0.010) | 0.767 (±0.010) | 0.767 (±0.010) | 0.767 (±0.010) |
| ensemble VLM 4B + both MLPs | 0.781 (±0.010) | 0.777 (±0.010) | 0.774 (±0.010) | 0.773 (±0.010) | 0.772 (±0.010) | 0.772 (±0.010) | 0.772 (±0.010) | 0.771 (±0.010) |

Dropping near-identical different-scene pairs moves the 4B like every other row (0.747 to 0.755 at cutoff 0.60).

## Same-scene pairs by shot gap inside the scene, recall

Share of same-scene pairs called same, by the number of shots between the two frames.

| model | gap_1-2 (n=7088) | gap_3-7 (n=5379) | gap_8-20 (n=3026) | gap_21+ (n=1141) |
|---|---|---|---|---|
| zero-shot VLM 2B | 0.715 (±0.019) | 0.669 (±0.025) | 0.637 (±0.030) | 0.518 (±0.042) |
| zero-shot VLM 4B | 0.695 (±0.020) | 0.658 (±0.023) | 0.642 (±0.027) | 0.543 (±0.047) |
| MLP DINO+CLIP _fb | 0.775 (±0.016) | 0.730 (±0.019) | 0.676 (±0.026) | 0.571 (±0.045) |
| MLP Qwen emb. _fb | 0.802 (±0.014) | 0.737 (±0.018) | 0.683 (±0.025) | 0.607 (±0.041) |
| ensemble VLM 2B + both MLPs | 0.770 (±0.016) | 0.713 (±0.021) | 0.665 (±0.026) | 0.556 (±0.048) |
| ensemble VLM 4B + both MLPs | 0.762 (±0.016) | 0.707 (±0.022) | 0.659 (±0.026) | 0.562 (±0.044) |

The 4B gains on negatives, not on positives: at its val cutoff it finds fewer short-gap same-scene pairs than the 2B (gap 1-2 0.695 against 0.715) and more long-gap ones (gap 21+ 0.543 against 0.518). Both stay well below Qwen `_fb` (0.802 and 0.607).

## Same-scene pairs by scene length, recall

Share of same-scene pairs called same, by the number of shots in the scene.

| model | len_2-3 (n=1869) | len_4-9 (n=5437) | len_10-29 (n=6258) | len_30+ (n=3070) |
|---|---|---|---|---|
| zero-shot VLM 2B | 0.706 (±0.027) | 0.690 (±0.025) | 0.681 (±0.023) | 0.605 (±0.035) |
| zero-shot VLM 4B | 0.676 (±0.031) | 0.666 (±0.025) | 0.676 (±0.021) | 0.624 (±0.035) |
| MLP DINO+CLIP _fb | 0.764 (±0.030) | 0.754 (±0.018) | 0.729 (±0.019) | 0.659 (±0.030) |
| MLP Qwen emb. _fb | 0.803 (±0.024) | 0.769 (±0.017) | 0.746 (±0.019) | 0.671 (±0.030) |
| ensemble VLM 2B + both MLPs | 0.767 (±0.029) | 0.741 (±0.019) | 0.718 (±0.020) | 0.647 (±0.033) |
| ensemble VLM 4B + both MLPs | 0.758 (±0.028) | 0.731 (±0.021) | 0.713 (±0.021) | 0.647 (±0.032) |

By scene length the 4B is flatter than the 2B (0.676 for 2 to 3 shots, 0.624 for 30+, against 0.706 and 0.605) and below both MLPs in every bin.

## Same-scene pairs by color-histogram similarity, recall

Share of same-scene pairs called same, by HSV similarity of the pair (the histogram row is circular).

| model | sim_lt0.3 (n=2871) | sim_0.3-0.5 (n=5544) | sim_0.5-0.7 (n=5978) | sim_ge0.7 (n=2241) |
|---|---|---|---|---|
| zero-shot VLM 2B | 0.401 (±0.034) | 0.584 (±0.027) | 0.782 (±0.020) | 0.949 (±0.015) |
| zero-shot VLM 4B | 0.412 (±0.036) | 0.573 (±0.026) | 0.764 (±0.020) | 0.939 (±0.015) |
| MLP DINO+CLIP _fb | 0.454 (±0.028) | 0.657 (±0.021) | 0.837 (±0.014) | 0.965 (±0.010) |
| MLP Qwen emb. _fb | 0.538 (±0.036) | 0.693 (±0.022) | 0.820 (±0.017) | 0.946 (±0.017) |
| ensemble VLM 2B + both MLPs | 0.436 (±0.035) | 0.642 (±0.022) | 0.831 (±0.015) | 0.963 (±0.011) |
| ensemble VLM 4B + both MLPs | 0.432 (±0.034) | 0.634 (±0.025) | 0.824 (±0.017) | 0.961 (±0.012) |

Color-different positives remain the weak point: below similarity 0.3 the 4B finds 0.412 of them (2B 0.401, Qwen `_fb` 0.538). The larger VLM does not fix the color failure.

## Shot scale of the two shots, balanced accuracy

Largest person box share of the frame on img_1, cut at terciles of the train shots. Only pairs with boxes on both shots (about 27%), `boxes_both` is the reference for that subset.

| model | boxes_both (n=9151) | scale_wide+wide (n=1050) | scale_wide+medium (n=1844) | scale_wide+close (n=1685) | scale_medium+medium (n=1168) | scale_medium+close (n=1982) | scale_close+close (n=1422) | scale_same (n=3640) | scale_diff (n=5511) |
|---|---|---|---|---|---|---|---|---|---|
| zero-shot VLM 2B | 0.758 (±0.013) | 0.773 (±0.022) | 0.778 (±0.024) | 0.741 (±0.027) | 0.769 (±0.020) | 0.748 (±0.024) | 0.726 (±0.025) | 0.754 (±0.018) | 0.757 (±0.017) |
| zero-shot VLM 4B | 0.767 (±0.013) | 0.756 (±0.028) | 0.764 (±0.020) | 0.754 (±0.026) | 0.787 (±0.031) | 0.772 (±0.022) | 0.752 (±0.028) | 0.766 (±0.020) | 0.765 (±0.016) |
| MLP DINO+CLIP _fb | 0.765 (±0.018) | 0.766 (±0.028) | 0.756 (±0.023) | 0.734 (±0.031) | 0.779 (±0.026) | 0.771 (±0.023) | 0.760 (±0.030) | 0.768 (±0.022) | 0.757 (±0.019) |
| MLP Qwen emb. _fb | 0.767 (±0.017) | 0.776 (±0.028) | 0.779 (±0.027) | 0.750 (±0.023) | 0.782 (±0.027) | 0.756 (±0.020) | 0.744 (±0.034) | 0.766 (±0.023) | 0.764 (±0.018) |
| ensemble VLM 2B + both MLPs | 0.784 (±0.015) | 0.788 (±0.025) | 0.782 (±0.023) | 0.763 (±0.026) | 0.805 (±0.020) | 0.783 (±0.021) | 0.764 (±0.031) | 0.785 (±0.019) | 0.779 (±0.018) |
| ensemble VLM 4B + both MLPs | 0.789 (±0.016) | 0.785 (±0.025) | 0.792 (±0.022) | 0.764 (±0.031) | 0.810 (±0.022) | 0.793 (±0.023) | 0.765 (±0.031) | 0.786 (±0.019) | 0.786 (±0.019) |

With MovieNet boxes (27% of pairs) the 4B's lowest cells are close+close (0.752) and wide+close (0.754). Against the 2B it gains on close-up pairs (close+close 0.752 against 0.726) and loses on wide ones (wide+wide 0.756 against 0.773); cell CIs are about ±0.02 to ±0.03, so this is a tendency.

## People in view (img_1 boxes), balanced accuracy

Number of person boxes per shot (3 means 3 or more), unordered pair of the two shots.

| model | people_1+1 (n=3306) | people_1+2 (n=2496) | people_1+3 (n=1383) | people_2+2 (n=764) | people_2+3 (n=785) | people_3+3 (n=417) |
|---|---|---|---|---|---|---|
| zero-shot VLM 2B | 0.721 (±0.018) | 0.761 (±0.022) | 0.759 (±0.027) | 0.824 (±0.025) | 0.782 (±0.024) | 0.798 (±0.056) |
| zero-shot VLM 4B | 0.740 (±0.015) | 0.776 (±0.019) | 0.741 (±0.028) | 0.831 (±0.027) | 0.780 (±0.029) | 0.801 (±0.048) |
| MLP DINO+CLIP _fb | 0.751 (±0.022) | 0.768 (±0.022) | 0.738 (±0.028) | 0.805 (±0.026) | 0.768 (±0.033) | 0.761 (±0.047) |
| MLP Qwen emb. _fb | 0.741 (±0.025) | 0.762 (±0.018) | 0.760 (±0.020) | 0.806 (±0.031) | 0.801 (±0.032) | 0.800 (±0.045) |
| ensemble VLM 2B + both MLPs | 0.763 (±0.022) | 0.783 (±0.020) | 0.771 (±0.021) | 0.828 (±0.024) | 0.802 (±0.032) | 0.796 (±0.043) |
| ensemble VLM 4B + both MLPs | 0.762 (±0.022) | 0.795 (±0.021) | 0.774 (±0.023) | 0.834 (±0.026) | 0.807 (±0.030) | 0.804 (±0.042) |

The 4B's lowest cells are single-person pairs, 1+1 (0.740) and 1+3 (0.741); its highest is two people on both shots (0.831), as for the 2B (0.824).

## Paired differences

Difference in balanced accuracy and AUC on identical pairs, both models scored on the same resampled movies. Place is compared on its own 98-movie pairs.

| model minus reference | reference | all, bal | neighbor, bal | far, bal | all, AUC |
|---|---|---|---|---|---|
| zero-shot VLM 2B | zero-shot VLM 4B | -0.008 [-0.012, -0.004]* | -0.009 [-0.014, -0.004]* | -0.006 [-0.012, -0.001]* | -0.016 [-0.019, -0.013]* |
| MLP DINO+CLIP _fb | zero-shot VLM 4B | -0.001 [-0.007, +0.006] | -0.002 [-0.010, +0.006] | +0.001 [-0.006, +0.009] | -0.006 [-0.011, -0.000]* |
| MLP Qwen emb. _fb | zero-shot VLM 4B | +0.005 [-0.002, +0.011] | +0.005 [-0.003, +0.012] | +0.005 [-0.003, +0.013] | -0.004 [-0.008, +0.001] |
| ensemble VLM 2B + both MLPs | zero-shot VLM 4B | +0.020 [+0.014, +0.025]* | +0.018 [+0.012, +0.025]* | +0.022 [+0.015, +0.028]* | +0.017 [+0.013, +0.021]* |
| ensemble VLM 4B + both MLPs | zero-shot VLM 4B | +0.025 [+0.020, +0.029]* | +0.023 [+0.017, +0.028]* | +0.027 [+0.021, +0.031]* | +0.024 [+0.020, +0.026]* |
| zero-shot VLM 4B | zero-shot VLM | +0.008 [+0.004, +0.012]* | +0.009 [+0.004, +0.014]* | +0.006 [+0.001, +0.012]* | +0.016 [+0.013, +0.019]* |
| MLP DINO+CLIP _fb | zero-shot VLM | +0.007 [+0.000, +0.015]* | +0.007 [-0.002, +0.016] | +0.008 [+0.000, +0.015]* | +0.010 [+0.004, +0.016]* |
| MLP Qwen emb. _fb | zero-shot VLM | +0.013 [+0.007, +0.019]* | +0.014 [+0.007, +0.021]* | +0.011 [+0.005, +0.018]* | +0.012 [+0.008, +0.016]* |
| ensemble VLM 2B + both MLPs | zero-shot VLM | +0.028 [+0.023, +0.033]* | +0.028 [+0.021, +0.034]* | +0.028 [+0.023, +0.033]* | +0.034 [+0.030, +0.037]* |
| ensemble VLM 4B + both MLPs | zero-shot VLM | +0.033 [+0.028, +0.037]* | +0.032 [+0.026, +0.038]* | +0.033 [+0.028, +0.038]* | +0.040 [+0.036, +0.042]* |

On identical test pairs the 4B beats the 2B by +0.008 [+0.004, +0.012] balanced accuracy and +0.016 [+0.013, +0.019] AUC, in line with val (AUC +0.020 [+0.013, +0.026] in `vlm4b_val.md`, which met the rule fixed beforehand). Against the 4B the `_fb` MLPs tie in balanced accuracy (DINO+CLIP -0.001 [-0.007, +0.006], Qwen +0.005 [-0.002, +0.011]), and DINO+CLIP `_fb` is slightly below it in AUC (-0.006 [-0.011, -0.000]). So verdict (d), the learned models pass the VLM, holds against the 2B only; against the 4B they tie. The 4B ensemble beats the 2B ensemble by +0.005 [+0.002, +0.008] (`vlm4b_ensembles.md`) and the 4B alone by +0.025 [+0.020, +0.029]. Cost: 8.66 pairs/s against 14.27 for the 2B, 9.8 GiB peak (timing files next to the score files).

Follow-ups with the 4B (separate files, 2B outputs unchanged): its errors overlap the MLPs' a little less than the 2B's did (Qwen `_fb` 0.439 against 0.468, `further_c1_vlm4b.md`) and overlap the 2B's heavily (0.624), so the two VLMs mostly fail on the same pairs. Shared characters lure the 4B less (neighbor false-same, shared minus different cast +0.217 [+0.179, +0.264] against +0.303 [+0.264, +0.346] for the 2B, `further_b3_vlm4b.md`); the place-tag lure is unchanged (+0.189 against +0.191). The color lure of its errors (neighbor AUC 0.675 against 0.693, `false_same_color_vlm4b.md`) and the costume and lighting cues (`further_d1_vlm4b.md`) look like the 2B's. On the 75 human-check items both annotators answered: 4B 0.733, 2B 0.707, annotators 0.747 and 0.813 (`human_check/scores_vlm4b.md`), a tie at that size; on the 12 items where both annotators contradict the label the 4B is right on 3 (`further_c2_vlm4b.md`).
