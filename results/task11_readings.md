# Readings for results/task11.md (scripts/reporting/task11_report.py prints each block under its table)

## story
Inside each tier, a negative from the same story segment is harder to reject than one across a story boundary. In the neighbor tier both kinds are the adjacent scene, so scene distance is fixed: the learned models and the VLM lose 0.051 (MLP CLIP) to 0.072 (MLP Qwen emb.) balanced accuracy on same-story neighbors, all CIs clear of 0 (place -0.039 [-0.077, +0.003]), against -0.017 [-0.042, +0.010] for DINO cosine and -0.028 [-0.051, -0.004] for the histogram.
Different-story neighbors sit farther away in shots (median 28 against 11 shots), but the gap holds inside each of four shot-distance bins (1 to 5, 6 to 15, 16 to 40, 41 or more shots) for MLP Qwen, MLP DINO and the VLM, so shot distance does not explain it (descriptive check, not tabulated). The trained scorers and the VLM respond to a coarser level of setting than the scene label: under a looser "same story" definition, part of their false-same errors would count as correct.
Far tier: same direction (-0.029 to -0.048 for the learned models), but only 576 far negatives share a story, and they are closer in time than the different-story ones, so story and distance are not separated there. Story covers 292 of 318 movies and only shots inside exactly one segment, 9,298 of the 16,634 test negatives.

## clip
On the full frame CLIP gains in every row: cosine +0.018 [+0.013, +0.022] balanced accuracy, the plain MLP +0.027 [+0.022, +0.032] (AUC 0.757 to 0.787) and the `_fb` MLP +0.022 [+0.018, +0.026] (AUC 0.773 to 0.799). The center crop, which drops the outer 40% of the width, cost CLIP more than half of its gap to DINO (MLP DINO `_fb` 0.737, MLP CLIP `_fb` 0.700 cropped, 0.722 full).
Combined with DINO, which already sees the whole frame, the gain shrinks to +0.005 [+0.003, +0.009] plain and +0.002 [-0.001, +0.006] `_fb` (AUC +0.006 and +0.005, CIs clear of 0), so most of what the cropped sides add is already in the DINO feature.
Earlier CLIP rows (tasks 5 to 10) used the crop and understate CLIP; DINO still leads CLIP on the full frame.

## clip_scale
The gain sits wherever at least one shot is not wide: +0.015 (`_fb` close+close) to +0.039 in the five cells with a medium or close shot for cosine and the CLIP MLPs, every CI clear of 0, but only +0.004 [-0.014, +0.021] (cosine), +0.011 [-0.005, +0.028] (plain) and +0.002 [-0.008, +0.014] (`_fb`) for wide+wide, inside the noise.
When a person fills the middle of the frame, the center crop keeps mostly the person and drops the background at the sides; in a wide shot the middle already shows the place. This agrees with the blackout result that the background carries the same-scene signal. CIs: `results/task11/eval_clipfull_*_test.csv`.

## clip_blackout
This settles the CLIP caveat of task 8b. On the full frame the area-matched controls are equal for CLIP too, and CLIP now behaves like DINO, DINO+CLIP and Qwen: retrained, removing people costs less than removing the same mask elsewhere, AUC +0.027 [+0.021, +0.032] plain and +0.023 [+0.018, +0.028] `_fb` (cropped: +0.006 [+0.000, +0.012], +0.005 [-0.000, +0.010]); largest person only +0.018 and +0.016.
The cropped CLIP's advantage for frames that keep only the people (+0.028 in both settings) disappears on the full frame (-0.000 [-0.005, +0.004], -0.001 [-0.006, +0.004]), as the audit predicted: it came from the crop hiding less of a people-only frame. All four families now agree that the background carries more same-scene signal than the people.

## lcurve
Every doubling of the train movies (48, 95, 190) raises test AUC by +0.005 to +0.010, every CI clear of 0, and the second doubling adds as much as the first for every model (DINO `_fb` +0.006 then +0.005, DINO+CLIP `_fb` +0.007 then +0.006, Qwen `_fb` +0.010 then +0.010). The curve is close to linear in the log of the number of movies and has not flattened at 190, so more labeled movies would still help; this fits the task 6 finding that the MLP overfits to the style of its train movies.
Qwen `_fb` gains the most per doubling: on 25% it is below DINO+CLIP `_fb` (0.807 against 0.813), on 100% slightly above (0.828 against 0.826), so its lead depends on the amount of training data.
The fallbacks are worth about two doublings for DINO and DINO+CLIP: `_fb` on 25% of the movies matches plain on 100% (DINO 0.804 against 0.803, DINO+CLIP 0.813 against 0.813); for Qwen `_fb` needs 50% to pass plain on 100% (0.818 against 0.812).
The CIs resample test movies only. The three subset draws spread by at most 0.006 (Qwen `_fb` on 25%, 0.804 to 0.810), less than one doubling step.

## kf3
Averaging the features of the three keyframes of each shot helps every scorer: +0.008 [+0.005, +0.011] balanced accuracy for DINO cosine and +0.011 to +0.014 for the six MLPs, AUC +0.014 to +0.015, every CI clear of 0. The trained `_fb` models gain about as much as the plain ones (DINO +0.013 against +0.011, DINO+CLIP +0.012 and +0.012, Qwen +0.011 against +0.014), so the gain adds to the fallbacks instead of replacing them, and it is the same for all three feature families.
The size is comparable to the fallbacks themselves (ref column: plain to `_fb` +0.010 DINO, +0.011 DINO+CLIP, +0.017 Qwen) and to about two doublings of the train movies in the learning curve (+0.005 to +0.010 AUC per doubling). A single middle frame is a noisy sample of a shot (blur, occlusion, a passing composition); the mean of three is a cheaper fix than more labels.
Val AUC (ensembles, for the headline rule): Qwen `_fb` kf3 0.8432, DINO+CLIP `_fb` kf3 0.8408, a gap of 0.0024, inside the 0.005 tie band; with img_1 only the two were 0.8292 and 0.8285. Test, for the record only: 0.762 and 0.758.

## lowres
Resolution does not limit accuracy. Halving the frame (397x240 to about 199x120, then resized up to 224 by the processor) changes nothing: -0.001 to +0.001 balanced accuracy and -0.000 to +0.001 AUC, every CI around 0. Quartering it (about 99x60) costs only 0.004 to 0.006 balanced accuracy and 0.005 to 0.006 AUC (CIs at or below 0, upper bounds -0.003 to -0.000), for cosine and the trained models alike.
The same-scene signal these frozen features use is coarse (layout, large regions, color), not fine detail, which fits the histogram baseline matching DINO cosine. Higher-resolution frames than MovieNet's 240P keyframes are unlikely to help this approach; more frames per shot (kf3) and more train movies (learning curve) did.

## alltrain
Drawing fresh pairs from all 285,621 labeled train shots instead of the 104,608 shots in the train rows of pairs.csv (2.7 times as many) gives a small, consistent ranking gain for all three families, AUC +0.002 [+0.001, +0.003] DINO `_fb`, +0.002 [+0.002, +0.003] DINO+CLIP `_fb`, +0.003 [+0.002, +0.004] Qwen `_fb`, but no clear change in balanced accuracy (+0.002, -0.000, +0.001, every CI around 0).
New shots of the same movies add far less than new movies: one doubling of the train movies gave +0.005 to +0.010 AUC for these models (learning curve). The overfitting is to the style of the train movies, not to their particular shots.
With the larger pool the best epoch comes later (DINO 78 to 92 against 51 to 86, DINO+CLIP 56 to 94 against 30 to 68, Qwen 73 to 100 against 32 to 58; run json files, not tabulated), and one Qwen seed peaked at the last epoch, so the fixed 100-epoch budget cuts these runs short; that was not tuned.
