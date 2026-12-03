## overall
The val-fitted ensemble of the VLM and the two `_fb` MLPs is the best scorer on test: 0.767 balanced accuracy on all pairs, 0.737 on neighbor and 0.796 on far negatives, against 0.751, 0.724 and 0.779 for the best single model (Qwen `_fb`). The two MLPs without the VLM reach 0.763, so most of the gain needs no VLM. Neighbor negatives stay the hardest tier for every row.

## auc
Same order without a threshold: ensemble 0.849, two-MLP ensemble 0.845, Qwen `_fb` 0.828, DINO+CLIP `_fb` 0.826, VLM 0.816 on all pairs.

## ni
Dropping near-identical different-scene pairs raises every row by about the same small amount (ensemble 0.767 to 0.776, VLM 0.739 to 0.748 at cutoff 0.60), so the ensemble gain does not come from near-duplicates.

## gap
The ensemble gains on negatives, not on hard positives: its recall is below Qwen `_fb` in every gap bin (gap 1-2 0.770 against 0.802, gap 21+ 0.556 against 0.607), because its val cutoff calls "different" more often, as the VLM does (C1). Recall still falls with the gap for every row (ensemble 0.770 to 0.556).

## len
Same by scene length: ensemble recall 0.767 for 2 to 3 shots down to 0.647 for 30+ shots, below Qwen `_fb` in every bin.

## sim
Color-different positives stay the weakest point: below similarity 0.3 the ensemble finds 0.436 of them, fewer than Qwen `_fb` (0.538) and the two-MLP ensemble (0.484). Combining does not fix the color failure.

## scale
With MovieNet boxes (27% of pairs) the ensemble is highest or tied highest in every cell (boxes_both 0.784). Each row's lowest cell is wide+close or close+close (ensemble 0.763 and 0.764, inside the noise of each other).

## people
Single-person pairs (1+1) are the lowest cell of every row except DINO+CLIP `_fb` (lowest 1+3, 0.738): ensemble 0.763, VLM 0.721. The VLM's best cell, two people on both shots (0.824), carries into the ensemble (0.828).

## diff
On identical pairs the ensemble beats DINO+CLIP `_fb` (the input with the higher val AUC on the fitting pairs) by +0.020 [+0.016, +0.025] balanced accuracy and +0.023 [+0.020, +0.027] AUC, and the VLM by +0.028 [+0.023, +0.033], with CIs above 0 on both negative tiers. The two MLPs alone give +0.017 [+0.013, +0.021] over DINO+CLIP `_fb`. It is a separate reported row, not the headline model: its val AUC (0.8460 in `further_c1.md`) is in-sample, so the headline rule cannot be applied to it. Caveats: the MLP val scores are slightly optimistic (epoch chosen on val), and the full ensemble needs a VLM pass over every pair on top of the MLPs; the two-MLP ensemble does not.
