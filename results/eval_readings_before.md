## overall
The best trained models are MLPs on DINO+CLIP (0.735) and Qwen (0.734), DINO alone reaches 0.727, against 0.673 for DINO cosine, 0.680 for the histogram and 0.739 for the zero-shot VLM.
Neighbor-scene negatives are the hardest tier for every model (MLP DINO 0.701 neighbor, 0.752 far, 0.813 other-movie), likely because neighbor scenes often share place, cast and lighting.
The CLIP MLP (0.685) is no better than the plain histogram (0.680). The place MLP (0.703, on its own 98 movies) is below DINO, but it trained on 3.4 times fewer pairs: a DINO MLP trained on the same 60 movies ties it (DINO minus place -0.002 [-0.011, +0.010], `eval_place_data_plain_test.csv`).

## auc
By AUC the best learned models (DINO+CLIP 0.813, Qwen 0.812) sit next to the VLM (0.816), and DINO alone is lower (0.803).
The order of models by AUC matches balanced accuracy except among the top three (VLM, DINO+CLIP, Qwen), which are within 0.005, so the cutoff is not what separates them.
Neighbor AUC (0.77 to 0.78 for the best models) is about 0.07 below far AUC, the same gap as in accuracy.

## ni
Dropping the near-identical negatives raises accuracy by at most about 0.01 (MLP DINO 0.727 to 0.736 at cutoff 0.60, which removes 880 negatives).
From 0.80 upward only 27 or fewer negatives are flagged and nothing changes; the order of models is essentially the same at every cutoff.
So look-alike negatives chosen by color are a small part of the errors, the rest is spread over ordinary different-scene pairs.

## gap
Recall drops as the two frames get further apart inside the scene: MLP DINO 0.742 at 1 to 2 shots, 0.571 at 21 or more; Qwen 0.814 to 0.621; VLM 0.715 to 0.518.
The drop is similar for every model, so distant shots of one scene are the hard positives for frozen image features and for the VLM alike.
Gap and scene length are correlated, so the two tables below are not independent evidence.

## len
Recall is lower in long scenes: MLP DINO 0.732 at 2 to 3 shots and 0.636 at 30 or more; Qwen 0.822 to 0.696; VLM 0.706 to 0.605.
Long scenes cover several camera setups and sometimes several locations, so a single scene label is a looser notion of "same setting" there.
DINO cosine does not follow the trend (0.529, 0.533, 0.575, 0.485), so this is partly a property of the trained models.

## sim
Recall depends strongly on how similar the two frames look in color: MLP DINO 0.405 below histogram similarity 0.3 and 0.964 above 0.7; VLM 0.401 and 0.949.
Qwen embeddings are best on the dissimilar pairs (0.571), so they carry more than appearance, yet 4 in 10 such pairs are still missed.
The histogram row is circular (0 and 1 by construction around its own cutoff) and should be ignored.

## scale
Only about 27% of pairs have boxes on both shots, so cells hold about 1,000 to 2,000 pairs and the CI half-width is about 0.025: most differences between cells are inside the noise.
The clearest effect is wide shot against close-up for DINO features: MLP DINO 0.700 against 0.751 for same-scale pairs, and DINO cosine 0.623 against 0.702 for close+close.
Qwen and the VLM show no such drop (Qwen 0.731 wide+close, VLM 0.741), and the boxes subset is easier than all pairs (DINO 0.745 against 0.727).

## people
The cells hold about 420 to 3,300 pairs, so most differences are noise and no model has a consistent trend with the number of people in view.
Pairs with two people each score highest for most models (MLP DINO 0.781), but the place model swings from 0.674 to 0.802 on small cells.
The people count is not a strong lever on its own, unlike gap and color similarity.

## diff
The MLP on DINO beats DINO cosine by +0.053 and the histogram by +0.047 balanced accuracy, both CIs far from 0; concat adds +0.008 over DINO alone, CLIP is 0.041 worse.
The zero-shot VLM beats MLP DINO by 0.012, but DINO+CLIP (-0.004) and Qwen (-0.005) are statistically tied with it, their CIs include 0 in all four columns of the table.
No learned model beats the VLM, so the fallbacks have to close a gap that is already close to zero, or the finding is that frozen single-frame features plateau near 0.73 to 0.74.
