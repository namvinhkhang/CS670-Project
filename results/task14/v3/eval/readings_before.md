## overall
Before the fallbacks, the plain DINOv3 MLPs already beat the zero-shot VLM: MLP DINOv3+CLIP 0.752 and MLP DINOv3 0.750 against 0.739; MLP Qwen is 0.734, the place MLP 0.703 (own 98 movies), MLP CLIP 0.685.
DINOv3 cosine (0.695) is above the histogram (0.680); with DINO v1 the cosine was below the histogram (0.673).
Neighbor-scene negatives are the hardest tier for every model (MLP DINOv3+CLIP 0.723 neighbor, 0.781 far, 0.836 other-movie).

## auc
By AUC MLP DINOv3+CLIP (0.833) and MLP DINOv3 (0.828) are above the VLM (0.816), MLP Qwen (0.812) is level with it.
The order is the same by AUC and by balanced accuracy for every model.
Neighbor AUC is 0.068 below far AUC for MLP DINOv3+CLIP (0.798 against 0.866).

## ni
Dropping the near-identical negatives at cutoff 0.60 (880 negatives removed) raises balanced accuracy by 0.007 to 0.010 for every scorer except the histogram itself (+0.019, it defines the flag).
From 0.80 upward 27 or fewer negatives are flagged and the numbers stop moving.
The order of the models is unchanged, except that the histogram passes MLP CLIP at cutoffs 0.60 and 0.65 (0.699 against 0.692, 0.690 against 0.689), which is circular.

## gap
Recall falls with the shot gap: MLP DINOv3 0.793 at 1 to 2 shots and 0.614 at 21 or more, MLP Qwen 0.814 to 0.621, MLP DINOv3+CLIP 0.755 to 0.543, VLM 0.715 to 0.518.
The learned models lose 0.18 to 0.23 between the closest and the farthest bin, the VLM 0.197.
Recall moves with each model's cutoff (plain MLP DINOv3+CLIP has lower recall than MLP DINOv3 in every bin at higher balanced accuracy), so compare models on balanced accuracy.

## len
Recall is lower in long scenes: MLP DINOv3 0.798 at 2 to 3 shots and 0.677 at 30 or more, MLP Qwen 0.822 to 0.696, MLP DINOv3+CLIP 0.751 to 0.621, VLM 0.706 to 0.605.
The drop is 0.10 to 0.17 (the place MLP drops most, 0.172, on its own pairs); DINOv3 cosine has no trend.

## sim
Recall depends strongly on color similarity: MLP DINOv3 0.498 below histogram similarity 0.3 and 0.963 above 0.7, VLM 0.401 and 0.949, DINOv3 cosine 0.282 and 0.942.
MLP Qwen holds up best below 0.3 (0.571); the histogram row is circular.

## scale
Only 27% of pairs have MovieNet boxes on both shots (cells of about 1,000 to 2,000 pairs, CI half-width about 0.02 to 0.035).
Wide against close-up is the lowest of the six scale cells for MLP DINOv3 (0.723), MLP DINOv3+CLIP (0.723), MLP CLIP, the place MLP, DINOv3 cosine and the histogram; for the VLM and MLP Qwen close+close is lowest (0.726, 0.716).

## people
Cells hold 417 to 3,306 pairs, so most differences are inside the noise.
Two people on each shot is the highest cell for most models (MLP DINOv3+CLIP 0.839, VLM 0.824, MLP DINOv3 0.820); MLP Qwen peaks at 2+3 (0.788, against 0.785 at 2+2) and the place MLP at 3+3.

## diff
Plain MLP DINOv3 beats the zero-shot VLM by +0.011 [+0.004, +0.017] and MLP DINOv3+CLIP by +0.013 [+0.007, +0.020] (AUC +0.012 and +0.017); MLP Qwen is level with it (-0.005 [-0.010, +0.001]).
With DINO v1 no plain model clearly beat the VLM; with DINOv3 the fallbacks are no longer needed to pass it, they add to the margin (`eval_after_v3.md`).
Adding CLIP to DINOv3 is +0.003 [-0.001, +0.006] in balanced accuracy (AUC +0.004, CI clear of 0). Place against DINOv3 on the same 60 movies: +0.021 [+0.011, +0.032] for DINOv3 (`task14.md`).
