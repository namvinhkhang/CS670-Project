## overall
With fresh training pairs and feature noise the trained models improve: MLP Qwen 0.751, DINO+CLIP 0.746, DINO 0.737, against 0.739 for the zero-shot VLM; DINO cosine and the histogram stay at 0.673 and 0.680.
Neighbor-scene negatives are still the hardest tier for every model (MLP Qwen 0.724 neighbor, 0.779 far, 0.853 other-movie), and the neighbor to far gap is about the same as before.
The CLIP MLP (0.700) is now above the histogram (0.680) but still about 0.04 below MLP DINO. The place MLP (0.704, on its own 98 movies) is below DINO, but a DINO `_fb` trained on the same 60 movies leads it by only +0.012 [-0.001, +0.027] (`eval_place_data_fb_test.csv`), so the gap is partly training data, not a clear feature difference.

## auc
By AUC MLP Qwen (0.828) and DINO+CLIP (0.826) are above the VLM (0.816), and MLP DINO (0.815) is level with it.
The order of models is the same by AUC and by balanced accuracy, except the VLM and MLP DINO, which are within 0.005 of each other on every tier.
Neighbor AUC is about 0.065 below far AUC for the best models (Qwen 0.795 against 0.860).

## ni
Dropping the near-identical negatives raises accuracy by at most about 0.01 for every model (cutoff 0.60, which removes 880 negatives), and by less at higher cutoffs.
From 0.80 upward 27 or fewer negatives are flagged and the numbers stop moving; the order of the four models shown in the table is unchanged at every cutoff.
So look-alike negatives chosen by color remain a small part of the errors.

## gap
Recall still falls as the two frames get further apart: MLP DINO 0.735 at 1 to 2 shots and 0.556 at 21 or more; MLP Qwen 0.802 to about 0.61; VLM 0.715 to 0.518.
Every model loses about 0.2 from the closest to the farthest bin, so the fallbacks did not remove the effect of the shot gap.
Recall also moves with each model's cutoff, so before and after changes in recall are read together with balanced accuracy in the comparison file.

## len
Recall is lower in long scenes: MLP DINO 0.719 at 2 to 3 shots and 0.630 at 30 or more; Qwen 0.803 to 0.671; VLM 0.706 to 0.605.
The drop from short to long scenes is 0.09 to 0.13 for the trained models and 0.10 for the VLM.
Long scenes cover several camera setups, so one scene label is a looser notion of "same setting" there; DINO cosine does not follow the trend.

## sim
Recall still depends strongly on color similarity: MLP DINO 0.392 below histogram similarity 0.3 and 0.964 above 0.7; VLM 0.401 and 0.949.
Qwen embeddings (0.538) and the place MLP (0.531, own pairs) hold up best on color-dissimilar pairs, about 0.15 above MLP DINO.
Even Qwen still misses 46% of same-scene pairs below 0.3; the histogram row is circular and should be ignored.

## scale
Only about 27% of pairs have boxes on both shots, so cells hold about 1,000 to 2,000 pairs and the CI half-width is about 0.025: most differences between cells are inside the noise.
Wide shot against close-up is still the weakest cell for the DINO features (MLP DINO 0.713 against 0.770 for same-scale pairs, DINO cosine 0.623 against 0.706); Qwen (0.750 against 0.766) and the VLM (0.741 against 0.754) lose much less.
The boxes subset is easier than all pairs (MLP DINO about 0.76 against 0.737).

## people
The cells hold about 420 to 3,300 pairs, so most differences are noise and no model has a consistent trend with the number of people in view.
Pairs with two people each score highest for every model except the place MLP (MLP DINO 0.796, MLP Qwen 0.806, VLM 0.824).
The people count is not a strong lever, unlike the shot gap and color similarity.

## diff
After the fallbacks MLP DINO is level with the zero-shot VLM (-0.002, CI -0.010 to +0.005), DINO+CLIP is +0.007 above it (the CI starts at 0.000, borderline) and Qwen +0.013 (CI +0.007 to +0.019).
By AUC both beat the VLM with CIs clear of 0 (DINO+CLIP +0.010, Qwen +0.012), so the learned models now pass the zero-shot VLM, narrowly for DINO+CLIP.
Concat still adds +0.010 over DINO alone and Qwen +0.015, CLIP is 0.037 below DINO, and every MLP stays 0.057 to 0.064 above the plain histogram and cosine baselines.
The place rows compare against a DINO MLP trained on 3.4 times more pairs (190 movies against 60); trained on the same 60 movies, DINO minus place is +0.012 [-0.001, +0.027] (`_fb`) and -0.002 [-0.011, +0.010] (plain), inside the noise (`eval_place_data_*_test.csv`).
Disclosure: the fallbacks were started after a TEST comparison with the VLM (NOTES, task 6). On val no plain model clearly beat the VLM either (DINO+CLIP AUC +0.008 [-0.002, +0.018], Qwen -0.001 [-0.012, +0.011], `eval_before_val_vs_vlm.csv`), so a val-based trigger gives the same decision.
