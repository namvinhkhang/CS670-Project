## overall
Fresh pairs plus noise raise balanced accuracy for four of the five families, by +0.010 (DINO), +0.012 (DINO+CLIP), +0.014 (CLIP) and +0.017 (Qwen), all with CIs clear of 0; place moves by +0.001 and cannot be told from 0.
The gain is the same on neighbor and far negatives (Qwen +0.018 and +0.017, DINO +0.010 and +0.010), so the fallbacks do not target the hard neighbor tier.
Qwen's other-movie accuracy does not move (+0.002, CI includes 0): its gain is on telling scenes apart inside one movie.

## ni
The gain is the same at every near-identical cutoff (MLP DINO +0.010 to +0.011, Qwen +0.017 to +0.018, CLIP +0.014 to +0.015, DINO+CLIP +0.012).
So it does not come from the few look-alike negatives, it is spread over ordinary different-scene pairs.
Place shows no change at any cutoff (+0.000 to +0.001).

## gap
Recall changes are mixed: CLIP (+0.038 to +0.044) and place (+0.099 to +0.127) rise at every gap, Qwen falls by 0.012 to 0.023 at 1 to 20 shots (CI below 0), DINO is within noise.
Each model's cutoff is refit on val, and place gains 0.10 recall while its balanced accuracy is unchanged and Qwen loses recall while its accuracy rises, which is consistent with the cutoff moving, so recall alone does not show which pairs became easier.
The 21 or more shots bin did not improve for DINO, DINO+CLIP or Qwen (CIs include 0), so the distance effect remains.

## len
Same pattern by scene length: CLIP (+0.034 to +0.045) and place (+0.071 to +0.123) rise at every length, Qwen falls by 0.013 to 0.024 at every length, DINO is within noise and DINO+CLIP only moves at 4 to 9 shots (+0.011).
These look like moves along each model's ROC curve more than evidence about long scenes.
Balanced accuracy, which does not depend on where the cutoff sits, improved for the same models in the overall table.

## sim
Recall on color-dissimilar pairs (histogram similarity below 0.3) moves with the cutoff as well: place +0.133 and CLIP +0.034 up, Qwen -0.033 and DINO -0.013 down.
Qwen and DINO lose recall there while gaining balanced accuracy overall, which is consistent with better rejection of different-scene pairs and not with finding the hard same-scene ones.
The color-similarity gap is not closed: recall below 0.3 is still 0.392 for MLP DINO and 0.538 for MLP Qwen (after-fallback table).

## scale
Balanced accuracy rises in most cells: Qwen +0.018 to +0.029 in every cell (CIs clear of 0), CLIP +0.007 to +0.023, DINO +0.008 to +0.025, though many single cells of DINO and DINO+CLIP are inside the noise.
The weak wide+close cell did not gain more than the rest for DINO (+0.013, CI -0.002 to +0.029, against +0.019 for same-scale pairs), so the scale mismatch effect stays.
Place (98 movies, small cells) moves in both directions and is noise.

## people
Gains are positive in most cells but only the larger ones are clear: pairs with one person in both shots gain +0.015 (DINO), +0.018 (CLIP) and +0.035 (Qwen), while the small cells with three or more people have CIs that include 0.
No pattern with the number of people appears, as before.
Place cells (a few hundred pairs) swing between -0.037 and +0.035.
