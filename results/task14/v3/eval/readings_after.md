## overall
With DINOv3 and the fallbacks the two DINOv3 MLPs lead: MLP DINOv3+CLIP 0.767, MLP DINOv3 0.763, then MLP Qwen 0.751 and the zero-shot VLM 0.739; DINOv3 cosine and the histogram stay at 0.695 and 0.680.
Neighbor-scene negatives are the hardest tier for every model (MLP DINOv3+CLIP 0.736 neighbor, 0.798 far, 0.867 other-movie).
MLP CLIP (0.700) is 0.063 below MLP DINOv3. The place MLP (0.704, own 98 movies) is below DINOv3, and a DINOv3 `_fb` trained on the same 60 movies still leads it by +0.032 [+0.020, +0.043] (`task14.md`, place table), so with DINOv3 the place gap is not only training data.

## auc
By AUC the order is the same as by balanced accuracy: MLP DINOv3+CLIP 0.845, MLP DINOv3 0.840, MLP Qwen 0.828, VLM 0.816, place 0.779, CLIP 0.773, DINOv3 cosine 0.759, histogram 0.742.
Neighbor AUC is 0.068 below far AUC for MLP DINOv3+CLIP (0.811 against 0.879).

## ni
Dropping the near-identical negatives at cutoff 0.60 (880 negatives removed) raises balanced accuracy by 0.007 to 0.010 for every scorer except the histogram itself (+0.019, it defines the flag), and by less at higher cutoffs.
From 0.80 upward 27 or fewer negatives are flagged and the numbers stop moving; the order of the models is the same at every cutoff.
So color look-alike negatives remain a small part of the errors, as with DINO v1.

## gap
Recall falls as the two frames get further apart: MLP DINOv3+CLIP 0.814 at 1 to 2 shots and 0.600 at 21 or more, MLP DINOv3 0.787 to 0.585, MLP Qwen 0.802 to 0.607, VLM 0.715 to 0.518.
Every learned model and the VLM lose about 0.2 between the closest and the farthest bin (0.195 to 0.214); DINOv3 cosine and the histogram lose less (0.125 and 0.136) from a lower start.
The stronger encoder did not remove the effect of the shot gap.

## len
Recall is lower in long scenes: MLP DINOv3+CLIP 0.813 at 2 to 3 shots and 0.685 at 30 or more, MLP DINOv3 0.779 to 0.670, MLP Qwen 0.803 to 0.671, VLM 0.706 to 0.605.
The drop from the shortest to the longest scenes is 0.10 to 0.13 for the learned models and the VLM; DINOv3 cosine does not follow the trend (0.587, 0.600, 0.634, 0.581).
Long scenes span several camera setups, so one scene label is a looser notion of "same setting" there.

## sim
Recall still depends strongly on color similarity: MLP DINOv3+CLIP 0.516 below histogram similarity 0.3 and 0.965 above 0.7, MLP DINOv3 0.478 and 0.964, VLM 0.401 and 0.949.
MLP Qwen (0.538) and the place MLP (0.531, own pairs) hold up best below 0.3, but the gap to MLP DINOv3 is now 0.060 (with DINO v1 it was about 0.15).
Even the best model misses 46% of the same-scene pairs below 0.3; the histogram row is circular and should be ignored.

## scale
Only 27% of pairs have MovieNet boxes on both shots, so cells hold about 1,000 to 2,000 pairs (CI half-width about 0.02 to 0.035); `eval_det_slices_v3.md` repeats this with detector boxes (79%).
Wide shot against close-up is the lowest of the six scale cells for MLP DINOv3 (0.729 against 0.786 for same-scale pairs), MLP DINOv3+CLIP (0.741 against 0.792), MLP CLIP, DINOv3 cosine and the histogram; for the VLM and MLP Qwen close+close is lower (0.726, 0.744).
The boxes subset is easier than all pairs (MLP DINOv3 0.778 against 0.763).

## people
Cells hold 417 to 3,306 pairs, so most differences are inside the noise.
Pairs with two people on each shot score highest for every model except the place MLP (MLP DINOv3 0.836, MLP DINOv3+CLIP 0.834, MLP Qwen 0.806, VLM 0.824).
The people count is not a strong lever, unlike the shot gap and color similarity.

## diff
After the fallbacks every DINOv3 MLP beats the zero-shot VLM 2B with a CI clear of 0: MLP DINOv3 +0.024 [+0.017, +0.030], MLP DINOv3+CLIP +0.028 [+0.021, +0.034], and MLP Qwen +0.013 [+0.007, +0.019]; by AUC +0.024, +0.029 and +0.012.
Adding CLIP to DINOv3 gives +0.004 [+0.001, +0.007] (AUC +0.005), MLP Qwen is 0.011 below MLP DINOv3 and MLP CLIP 0.063 below; every DINOv3 MLP is 0.067 or more above DINOv3 cosine and 0.083 or more above the histogram.
The place rows compare against a DINOv3 MLP trained on 190 movies (-0.045); on the same 60 movies DINOv3 minus place is +0.032 [+0.020, +0.043] (`_fb`) and +0.021 [+0.011, +0.032] (plain), so place features lose to DINOv3 at equal data (`task14.md`).
The DINOv3 runs reuse the frozen task 6 settings; the encoder was chosen by the pre-registered val rule, and nothing here was chosen on test.
