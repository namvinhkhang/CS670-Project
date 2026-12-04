## rule
On val, DINOv3 `_fb` reaches AUC 0.840 against 0.817 for DINO v1 `_fb`, far above the 0.005 margin fixed before the run, so DINOv3 replaces DINO v1 everywhere (user decision 2026-12-04: full rerun).
The gain is not only from the MLP: DINOv3 cosine is 0.760 against 0.735, and DINOv3+CLIP `_fb` 0.846 against 0.829 for DINO+CLIP `_fb`.

## val_all
Headline rule (highest val AUC, a tie within 0.005 goes to the simpler model): MLP DINOv3+CLIP `_fb` 0.846, MLP DINOv3 `_fb` 0.840 (+0.007 for the concatenation, more than the tie margin), MLP Qwen `_fb` 0.829, zero-shot VLM 2B 0.809.
So the headline model is MLP DINOv3+CLIP `_fb` (user decision 2026-12-04), chosen on val only.

## v3v1
On test DINOv3 beats DINO v1 for every scorer tested: cosine +0.022 [+0.017, +0.027], MLP `_fb` +0.026 [+0.021, +0.031], MLP +CLIP `_fb` +0.021 [+0.016, +0.025] balanced accuracy (AUC +0.026, +0.025, +0.019).
The gain holds on neighbor negatives (+0.017 to +0.024) and on far negatives (+0.022 to +0.029), all CIs clear of 0.

## vlm2b
Against the zero-shot VLM 2B, plain DINOv3 is already ahead (+0.011 [+0.004, +0.017]), and so is plain DINOv3+CLIP (+0.013 [+0.007, +0.020]); with DINO v1 no plain model was.
`_fb` widens the margin to +0.024 (DINOv3) and +0.028 [+0.021, +0.034] (DINOv3+CLIP); the transductive `_fbc` adds a little more (+0.026, +0.030). MLP Qwen ties the VLM plain (-0.005 [-0.010, +0.001]) and passes it with `_fb` (+0.013).
MLP CLIP stays below the VLM in every setting (-0.054, -0.039, -0.033).

## fb_gain
The fallbacks help the DINOv3 families as they helped DINO v1: `_fb` minus plain is +0.013 [+0.010, +0.016] for DINOv3 and +0.015 [+0.011, +0.018] for DINOv3+CLIP (AUC +0.012, +0.013), on neighbor and far negatives alike.
On other-movie negatives the gain is small for DINOv3 (+0.004 [+0.000, +0.008]) and large for DINOv3+CLIP (+0.031 [+0.027, +0.035]).

## centering
Per-movie centering changes the overall score inside the noise (+0.003 [-0.001, +0.006] and +0.003 [-0.002, +0.006]); it helps on far negatives only (+0.006 [+0.002, +0.011], +0.005 [+0.000, +0.009]) and costs other-movie accuracy (-0.037, -0.044).
Same pattern as with DINO v1: centering removes the movie's look, which helps inside a movie and hurts across movies.

## place
At equal training data (the 60 train movies with place features) DINOv3 beats the provided place features: +0.021 [+0.011, +0.032] plain and +0.032 [+0.020, +0.043] `_fb` balanced accuracy (AUC +0.027, +0.035).
With DINO v1 this comparison was a tie, so features built for place recognition lose to a stronger generic encoder.

## kf3
With three keyframes per shot for every scorer, MLP DINOv3+CLIP `_fb` reaches 0.779 against 0.756 for the zero-shot VLM 4B, +0.023 [+0.017, +0.029] (AUC 0.856 against 0.840, +0.016 [+0.011, +0.021]).
MLP DINOv3 `_fb` is +0.015 [+0.010, +0.021] above the VLM 4B; MLP Qwen `_fb` is +0.006 [+0.000, +0.013] (borderline, AUC +0.001 [-0.004, +0.006], a tie); MLP CLIP full frame -0.020, DINOv3 cosine -0.053, histogram -0.068.
The ensemble of the VLM 4B, DINOv3+CLIP `_fb` and Qwen `_fb` (fit on val) is the best scorer, 0.791, +0.034 [+0.029, +0.039] over the VLM 4B. Neighbor negatives are the hardest tier for every scorer.

## kf3_val
On val the order is the same as on test: ensemble 0.862 AUC, MLP DINOv3+CLIP `_fb` 0.857, MLP DINOv3 `_fb` 0.851, MLP Qwen `_fb` 0.843, VLM 4B 0.835.
DINOv3+CLIP `_fb` is the best single scorer on val too, so the headline choice does not depend on the test set.

## kf_one_three
Three keyframes help every scorer: +0.008 to +0.015 balanced accuracy (histogram +0.008, VLM 4B +0.010, MLP DINOv3+CLIP `_fb` +0.012, MLP CLIP full `_fb` +0.015) and +0.009 to +0.018 AUC, every CI clear of 0.
The gain is about the same for trained and zero-shot scorers, so the three-keyframe ranking matches the one-keyframe ranking.

## lowres
Shrinking frames to 50% before the encoder changes nothing (every MLP balanced-accuracy CI includes 0); at 25% the `_fb` models lose a little AUC (-0.003 [-0.004, -0.001] DINOv3, -0.003 [-0.005, -0.001] DINOv3+CLIP), balanced accuracy inside the noise.
The 240p keyframes are not a bottleneck for DINOv3, as for DINO v1.

## alltrain
Drawing fresh pairs from all labeled train shots instead of the pairs.csv shots adds +0.002 [+0.001, +0.003] (DINOv3) and +0.003 [+0.002, +0.004] (DINOv3+CLIP) AUC; balanced accuracy +0.000 and +0.003 [+0.000, +0.005].
More shots of the same movies give almost nothing.

## clipfull
Inside DINOv3+CLIP, giving CLIP the full frame instead of its center crop changes balanced accuracy inside the noise (+0.002 [-0.001, +0.005] plain, -0.001 [-0.004, +0.002] `_fb`), AUC +0.003 and +0.002.
CLIP alone gained from the full frame (task 11); next to DINOv3 the crop no longer matters, and the crop is kept for the headline model.

## lcurve
Each doubling of the training movies adds +0.005 to +0.007 test AUC for the DINOv3 families and +0.007 to +0.010 for Qwen; the 100%-50% step is within 0.001 of the 50%-25% step for every model.
The curve has not flattened at 190 movies, so more labeled movies would still help.

## vlm4b
On img_1 the zero-shot VLM 4B is stronger than the 2B (2B minus 4B -0.008 [-0.012, -0.004]), and the DINOv3 MLPs still beat it: MLP DINOv3+CLIP `_fb` +0.020 [+0.014, +0.026], MLP DINOv3 `_fb` +0.016 [+0.010, +0.022] balanced accuracy (AUC +0.013 and +0.008, CIs clear of 0).
MLP Qwen `_fb` ties the 4B (+0.005 [-0.002, +0.011], AUC -0.004 [-0.008, +0.001]); CLIP, place, DINOv3 cosine and the histogram are below it.

## story
Same-story neighbor negatives cost the learned models and the VLM 0.048 to 0.072 balanced accuracy against different-story neighbors (MLP DINOv3 -0.048 [-0.078, -0.015], MLP DINOv3+CLIP -0.052, MLP Qwen -0.072, VLM -0.052), DINOv3 cosine and the histogram less (-0.022, CI includes 0, and -0.028).
Far negatives show the same direction (-0.026 to -0.058). As with DINO v1, a different scene inside the same story segment is harder: it shares cast, place or time with the anchor's scene.
