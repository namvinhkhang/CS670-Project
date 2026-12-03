## overall
Qwen3-VL-4B zero-shot reaches 0.747 balanced accuracy on all test pairs (2B 0.739), 0.719 on neighbor and 0.774 on far negatives, level with the `_fb` MLPs (DINO+CLIP 0.746, Qwen 0.751). With the 4B in place of the 2B the val-fitted ensemble reaches 0.771 (2B ensemble 0.767), the best row so far. Neighbor negatives stay the hardest tier for every row.

## auc
Without a threshold the 4B is the best single scorer: 0.832 against 0.828 for Qwen `_fb`, 0.826 for DINO+CLIP `_fb` and 0.816 for the 2B; the 4B ensemble reaches 0.855.

## ni
Dropping near-identical different-scene pairs moves the 4B like every other row (0.747 to 0.755 at cutoff 0.60).

## gap
The 4B gains on negatives, not on positives: at its val cutoff it finds fewer short-gap same-scene pairs than the 2B (gap 1-2 0.695 against 0.715) and more long-gap ones (gap 21+ 0.543 against 0.518). Both stay well below Qwen `_fb` (0.802 and 0.607).

## len
By scene length the 4B is flatter than the 2B (0.676 for 2 to 3 shots, 0.624 for 30+, against 0.706 and 0.605) and below both MLPs in every bin.

## sim
Color-different positives remain the weak point: below similarity 0.3 the 4B finds 0.412 of them (2B 0.401, Qwen `_fb` 0.538). The larger VLM does not fix the color failure.

## scale
With MovieNet boxes (27% of pairs) the 4B's lowest cells are close+close (0.752) and wide+close (0.754). Against the 2B it gains on close-up pairs (close+close 0.752 against 0.726) and loses on wide ones (wide+wide 0.756 against 0.773); cell CIs are about ±0.02 to ±0.03, so this is a tendency.

## people
The 4B's lowest cells are single-person pairs, 1+1 (0.740) and 1+3 (0.741); its highest is two people on both shots (0.831), as for the 2B (0.824).

## diff
On identical test pairs the 4B beats the 2B by +0.008 [+0.004, +0.012] balanced accuracy and +0.016 [+0.013, +0.019] AUC, in line with val (AUC +0.020 [+0.013, +0.026] in `vlm4b_val.md`, which met the rule fixed beforehand). Against the 4B the `_fb` MLPs tie in balanced accuracy (DINO+CLIP -0.001 [-0.007, +0.006], Qwen +0.005 [-0.002, +0.011]), and DINO+CLIP `_fb` is slightly below it in AUC (-0.006 [-0.011, -0.000]). So verdict (d), the learned models pass the VLM, holds against the 2B only; against the 4B they tie. The 4B ensemble beats the 2B ensemble by +0.005 [+0.002, +0.008] (`vlm4b_ensembles.md`) and the 4B alone by +0.025 [+0.020, +0.029]. Cost: 8.66 pairs/s against 14.27 for the 2B, 9.8 GiB peak (timing files next to the score files).

Follow-ups with the 4B (separate files, 2B outputs unchanged): its errors overlap the MLPs' a little less than the 2B's did (Qwen `_fb` 0.439 against 0.468, `further_c1_vlm4b.md`) and overlap the 2B's heavily (0.624), so the two VLMs mostly fail on the same pairs. Shared characters lure the 4B less (neighbor false-same, shared minus different cast +0.217 [+0.179, +0.264] against +0.303 [+0.264, +0.346] for the 2B, `further_b3_vlm4b.md`); the place-tag lure is unchanged (+0.189 against +0.191). The color lure of its errors (neighbor AUC 0.675 against 0.693, `false_same_color_vlm4b.md`) and the costume and lighting cues (`further_d1_vlm4b.md`) look like the 2B's. On the 75 human-check items both annotators answered: 4B 0.733, 2B 0.707, annotators 0.747 and 0.813 (`human_check/scores_vlm4b.md`), a tie at that size; on the 12 items where both annotators contradict the label the 4B is right on 3 (`further_c2_vlm4b.md`).
