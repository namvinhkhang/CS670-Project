## overall
Per-movie centering adds +0.006 (DINO, DINO+CLIP), +0.007 (CLIP) and +0.016 (place, own pairs) balanced accuracy, all with CIs clear of 0; Qwen gains +0.002 and cannot be told from 0.
The gain sits on far negatives (+0.009 DINO, +0.012 CLIP) and not on neighbor negatives (+0.003 and +0.001, CIs include 0), so centering does not help the hard tier.
Other-movie accuracy drops by 0.027 to 0.052 for every family, consistent with centering removing a movie-wide style that made pairs from different movies easy to separate.

## ni
The centering gain is the same at every near-identical cutoff: +0.005 to +0.007 for DINO, CLIP and DINO+CLIP, +0.016 to +0.017 for place, +0.001 to +0.002 for Qwen (not clear of 0).
So centering does not work through the look-alike negatives either.
Qwen shows no effect at any cutoff.

## gap
Recall effects are small and mostly inside the noise for DINO, CLIP, DINO+CLIP and Qwen; only DINO at 1 to 2 shots (+0.020) and 3 to 7 shots (+0.019) is clear of 0.
The 21 or more shots bin is flat or lower for those four (-0.008 to -0.011, all inside the noise), so centering does not help the far-apart same-scene pairs.
Place recall falls by 0.078 to 0.119 at every gap while its balanced accuracy rises, which is consistent with a cutoff move.

## len
Same picture by scene length: DINO +0.034 and +0.022 (2 to 3 and 4 to 9 shots), CLIP +0.031 and DINO+CLIP +0.022 at 2 to 3 shots, nothing clear at 30 or more shots.
So centering helps recall in short scenes a little and in long scenes not at all.
Place recall falls by 0.062 to 0.114 at every length, again consistent with its cutoff moving.

## sim
DINO recall on color-dissimilar pairs rises by +0.027 (similarity below 0.3) and +0.020 (0.3 to 0.5), the only clear gains outside place; CLIP, DINO+CLIP and Qwen are inside the noise.
Even where centering could help most, same-scene pairs that differ in color, the gain is at most +0.027.
Place recall falls by 0.134, 0.117 and 0.071 in the first three bins, consistent with a cutoff move since its accuracy rose.

## scale
Almost all cells are inside the noise; the clear ones are DINO+CLIP on boxes_both (+0.008), wide+wide (+0.019) and same-scale pairs (+0.014), and DINO on close+close (-0.016).
Wide+close, the weak cell for the DINO features, does not change (DINO +0.007, DINO+CLIP +0.005, Qwen +0.004).
Place cells are small and noisy.

## people
No consistent effect: the clear cells are DINO +0.019 (1 and 3 or more people), DINO+CLIP +0.027 (2 and 3 or more) and Qwen -0.057 (3 and 3 or more), all on cells of a few hundred pairs.
Three clear cells out of 30 is about what chance gives at 95% intervals.
Centering is not a lever for the people count.
