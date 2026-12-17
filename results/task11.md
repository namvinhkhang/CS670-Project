# Task 11 follow-ups (test)

Every table is generated from the CSVs by `scripts/reporting/task11_report.py`; readings quote its cells. Nothing here was used to choose a model.

## Story segments: same-story against different-story negatives

Balanced accuracy, `_fb` models and baselines, test. All positives against the negatives of one cell, so cells differ only in their negatives. Negatives with a known story for both shots: neighbor 4355 same story, 699 different; far 576 same, 3668 different. A shot has a story only when exactly one MovieNet story segment covers it (`scripts/data/story_slices.py`). Differences: paired movie bootstrap (`eval_slice_contrast.py --set story`).

| model | neighbor same story | neighbor different story | neighbor: same minus different | far same story | far different story | far: same minus different |
|---|---|---|---|---|---|---|
| DINO cosine | 0.661 | 0.679 | -0.017 [-0.042, +0.010] | 0.685 | 0.697 | -0.012 [-0.031, +0.005] |
| histogram | 0.658 | 0.685 | -0.028 [-0.051, -0.004] | 0.686 | 0.717 | -0.032 [-0.058, -0.007] |
| zero-shot VLM | 0.699 | 0.751 | -0.052 [-0.078, -0.024] | 0.735 | 0.772 | -0.037 [-0.059, -0.018] |
| MLP DINO | 0.702 | 0.758 | -0.056 [-0.080, -0.030] | 0.732 | 0.772 | -0.040 [-0.063, -0.021] |
| MLP CLIP | 0.669 | 0.719 | -0.051 [-0.076, -0.024] | 0.692 | 0.727 | -0.035 [-0.054, -0.014] |
| MLP DINO+CLIP | 0.708 | 0.770 | -0.061 [-0.089, -0.035] | 0.738 | 0.786 | -0.048 [-0.069, -0.029] |
| MLP Qwen emb. | 0.709 | 0.781 | -0.072 [-0.094, -0.045] | 0.751 | 0.781 | -0.029 [-0.052, -0.012] |
| MLP place (98 movies) | 0.664 | 0.703 | -0.039 [-0.077, +0.003] | 0.686 | 0.733 | -0.047 [-0.096, -0.019] |

Inside each tier, a negative from the same story segment is harder to reject than one across a story boundary. In the neighbor tier both kinds are the adjacent scene, so scene distance is fixed: the learned models and the VLM lose 0.051 (MLP CLIP) to 0.072 (MLP Qwen emb.) balanced accuracy on same-story neighbors, all CIs clear of 0 (place -0.039 [-0.077, +0.003]), against -0.017 [-0.042, +0.010] for DINO cosine and -0.028 [-0.051, -0.004] for the histogram.
Different-story neighbors sit farther away in shots (median 28 against 11 shots), but the gap holds inside each of four shot-distance bins (1 to 5, 6 to 15, 16 to 40, 41 or more shots) for MLP Qwen, MLP DINO and the VLM, so shot distance does not explain it (descriptive check, not tabulated). The trained scorers and the VLM respond to a coarser level of setting than the scene label: under a looser "same story" definition, part of their false-same errors would count as correct.
Far tier: same direction (-0.029 to -0.048 for the learned models), but only 576 far negatives share a story, and they are closer in time than the different-story ones, so story and distance are not separated there. Story covers 292 of 318 movies and only shots inside exactly one segment, 9,298 of the 16,634 test negatives.

## CLIP on the full frame against the center crop

Test, 33,268 pairs, 5-seed ensembles, each comparison on identical pairs. `full`: the whole frame resized to 224x224 (as DINO); `crop`: the default CLIP processor (short side 224, center crop, the middle 60% of a 397x240 frame).

| model | crop bal | full bal | full minus crop, bal | crop AUC | full AUC | full minus crop, AUC |
|---|---|---|---|---|---|---|
| cosine | 0.645 | 0.663 | +0.018 [+0.013, +0.022] | 0.698 | 0.719 | +0.021 [+0.017, +0.025] |
| MLP CLIP plain | 0.685 | 0.712 | +0.027 [+0.022, +0.032] | 0.757 | 0.787 | +0.029 [+0.025, +0.034] |
| MLP CLIP _fb | 0.700 | 0.722 | +0.022 [+0.018, +0.026] | 0.773 | 0.799 | +0.026 [+0.023, +0.030] |
| MLP DINO+CLIP plain | 0.735 | 0.740 | +0.005 [+0.003, +0.009] | 0.813 | 0.819 | +0.006 [+0.004, +0.008] |
| MLP DINO+CLIP _fb | 0.746 | 0.749 | +0.002 [-0.001, +0.006] | 0.826 | 0.831 | +0.005 [+0.004, +0.007] |

On the full frame CLIP gains in every row: cosine +0.018 [+0.013, +0.022] balanced accuracy, the plain MLP +0.027 [+0.022, +0.032] (AUC 0.757 to 0.787) and the `_fb` MLP +0.022 [+0.018, +0.026] (AUC 0.773 to 0.799). The center crop, which drops the outer 40% of the width, cost CLIP more than half of its gap to DINO (MLP DINO `_fb` 0.737, MLP CLIP `_fb` 0.700 cropped, 0.722 full).
Combined with DINO, which already sees the whole frame, the gain shrinks to +0.005 [+0.003, +0.009] plain and +0.002 [-0.001, +0.006] `_fb` (AUC +0.006 and +0.005, CIs clear of 0), so most of what the cropped sides add is already in the DINO feature.
Earlier CLIP rows (tasks 5 to 10) used the crop and understate CLIP; DINO still leads CLIP on the full frame.

## Full minus crop by shot scale (detector boxes), balanced accuracy

Paired difference per shot-scale cell (CIs in `results/task11/eval_clipfull_*_test.csv`).

| model | wide+wide | wide+medium | wide+close | medium+medium | medium+close | close+close |
|---|---|---|---|---|---|---|
| cosine | +0.004 | +0.022 | +0.021 | +0.022 | +0.022 | +0.024 |
| MLP CLIP plain | +0.011 | +0.035 | +0.034 | +0.039 | +0.024 | +0.025 |
| MLP CLIP _fb | +0.002 | +0.025 | +0.028 | +0.027 | +0.034 | +0.015 |
| MLP DINO+CLIP plain | +0.011 | +0.007 | +0.004 | +0.011 | +0.006 | +0.003 |
| MLP DINO+CLIP _fb | -0.004 | +0.006 | +0.002 | +0.004 | +0.007 | +0.004 |

The gain sits wherever at least one shot is not wide: +0.015 (`_fb` close+close) to +0.039 in the five cells with a medium or close shot for cosine and the CLIP MLPs, every CI clear of 0, but only +0.004 [-0.014, +0.021] (cosine), +0.011 [-0.005, +0.028] (plain) and +0.002 [-0.008, +0.014] (`_fb`) for wide+wide, inside the noise.
When a person fills the middle of the frame, the center crop keeps mostly the person and drops the background at the sides; in a wide shot the middle already shows the place. This agrees with the blackout result that the background carries the same-scene signal. CIs: `results/task11/eval_clipfull_*_test.csv`.

## Blackout with area-matched controls: CLIP crop against CLIP full frame

Retrained models, ROC-AUC of the person mode minus its moved-mask control (positive = removing people costs less than removing the same area elsewhere), from `results/task11/blackout_b_clipfull.csv` (the task 8b rows reproduce `results/blackout_b.csv` exactly).

| run | re_person_minus_person_shift | re_largest_minus_largest_shift | re_keep_minus_keep_shift |
|---|---|---|---|
| clip_plain | +0.006 [+0.000, +0.012] | -0.005 [-0.010, +0.000] | +0.028 [+0.022, +0.034] |
| clip_full_plain | +0.027 [+0.021, +0.032] | +0.018 [+0.013, +0.022] | -0.000 [-0.005, +0.004] |
| clip_fb | +0.005 [-0.000, +0.010] | -0.005 [-0.011, -0.001] | +0.028 [+0.022, +0.034] |
| clip_full_fb | +0.023 [+0.018, +0.028] | +0.016 [+0.012, +0.021] | -0.001 [-0.006, +0.004] |

This settles the CLIP caveat of task 8b. On the full frame the area-matched controls are equal for CLIP too, and CLIP now behaves like DINO, DINO+CLIP and Qwen: retrained, removing people costs less than removing the same mask elsewhere, AUC +0.027 [+0.021, +0.032] plain and +0.023 [+0.018, +0.028] `_fb` (cropped: +0.006 [+0.000, +0.012], +0.005 [-0.000, +0.010]); largest person only +0.018 and +0.016.
The cropped CLIP's advantage for frames that keep only the people (+0.028 in both settings) disappears on the full frame (-0.000 [-0.005, +0.004], -0.001 [-0.006, +0.004]), as the audit predicted: it came from the crop hiding less of a people-only frame. All four families now agree that the background carries more same-scene signal than the people.

## Three keyframes per shot (mean feature) against the middle keyframe

`kf3`: mean of the L2-normalized features of img_0, img_1, img_2; ref: img_1 only. Test, paired on identical pairs.

| model | ref bal | kf3 bal | kf3 minus ref, bal | kf3 minus ref, AUC |
|---|---|---|---|---|
| DINO cosine | 0.673 | 0.681 | +0.008 [+0.005, +0.011] | +0.013 [+0.011, +0.015] |
| MLP DINO plain | 0.727 | 0.738 | +0.011 [+0.008, +0.015] | +0.014 [+0.012, +0.016] |
| MLP DINO _fb | 0.737 | 0.750 | +0.013 [+0.010, +0.016] | +0.014 [+0.012, +0.016] |
| MLP DINO+CLIP plain | 0.735 | 0.747 | +0.012 [+0.008, +0.015] | +0.015 [+0.012, +0.017] |
| MLP DINO+CLIP _fb | 0.746 | 0.758 | +0.012 [+0.008, +0.015] | +0.015 [+0.013, +0.017] |
| MLP Qwen emb. plain | 0.734 | 0.749 | +0.014 [+0.011, +0.018] | +0.014 [+0.012, +0.017] |
| MLP Qwen emb. _fb | 0.751 | 0.762 | +0.011 [+0.008, +0.014] | +0.014 [+0.012, +0.015] |

Averaging the features of the three keyframes of each shot helps every scorer: +0.008 [+0.005, +0.011] balanced accuracy for DINO cosine and +0.011 to +0.014 for the six MLPs, AUC +0.014 to +0.015, every CI clear of 0. The trained `_fb` models gain about as much as the plain ones (DINO +0.013 against +0.011, DINO+CLIP +0.012 and +0.012, Qwen +0.011 against +0.014), so the gain adds to the fallbacks instead of replacing them, and it is the same for all three feature families.
The size is comparable to the fallbacks themselves (ref column: plain to `_fb` +0.010 DINO, +0.011 DINO+CLIP, +0.017 Qwen) and to about two doublings of the train movies in the learning curve (+0.005 to +0.010 AUC per doubling). A single middle frame is a noisy sample of a shot (blur, occlusion, a passing composition); the mean of three is a cheaper fix than more labels.
Val AUC (ensembles, for the headline rule): Qwen `_fb` kf3 0.8432, DINO+CLIP `_fb` kf3 0.8408, a gap of 0.0024, inside the 0.005 tie band; with img_1 only the two were 0.8292 and 0.8285. Test, for the record only: 0.762 and 0.758.

## Lower resolution: frames shrunk to 50% and 25% before the encoder

`lr50`, `lr25`: frame shrunk by 0.5 or 0.25 (box filter), the processor then resizes to 224 as usual; ref: the original frame.

| model | ref bal | lr50 bal | lr50 minus ref, bal | lr50 minus ref, AUC | lr25 bal | lr25 minus ref, bal | lr25 minus ref, AUC |
|---|---|---|---|---|---|---|---|
| DINO cosine | 0.673 | 0.674 | +0.001 [-0.001, +0.003] | +0.000 [-0.000, +0.001] | 0.667 | -0.006 [-0.010, -0.003] | -0.006 [-0.008, -0.005] |
| MLP DINO plain | 0.727 | 0.726 | -0.001 [-0.003, +0.002] | +0.000 [-0.001, +0.001] | 0.723 | -0.004 [-0.008, -0.000] | -0.005 [-0.007, -0.003] |
| MLP DINO _fb | 0.737 | 0.737 | +0.000 [-0.002, +0.003] | +0.001 [-0.000, +0.002] | 0.731 | -0.005 [-0.009, -0.002] | -0.005 [-0.006, -0.003] |
| MLP DINO+CLIP plain | 0.735 | 0.735 | +0.001 [-0.002, +0.004] | +0.001 [-0.000, +0.002] | 0.730 | -0.005 [-0.009, -0.001] | -0.005 [-0.008, -0.003] |
| MLP DINO+CLIP _fb | 0.746 | 0.746 | -0.001 [-0.003, +0.002] | -0.000 [-0.001, +0.001] | 0.742 | -0.004 [-0.008, -0.000] | -0.005 [-0.007, -0.002] |

Resolution does not limit accuracy. Halving the frame (397x240 to about 199x120, then resized up to 224 by the processor) changes nothing: -0.001 to +0.001 balanced accuracy and -0.000 to +0.001 AUC, every CI around 0. Quartering it (about 99x60) costs only 0.004 to 0.006 balanced accuracy and 0.005 to 0.006 AUC (CIs at or below 0, upper bounds -0.003 to -0.000), for cosine and the trained models alike.
The same-scene signal these frozen features use is coarse (layout, large regions, color), not fine detail, which fits the histogram baseline matching DINO cosine. Higher-resolution frames than MovieNet's 240P keyframes are unlikely to help this approach; more frames per shot (kf3) and more train movies (learning curve) did.

## Fresh pairs from all train shots against fresh pairs from the pairs.csv shots

`all`: the `_fb` setting, but fresh pairs are drawn each epoch from every labeled, non-dark shot of the 190 train movies (`data/train_shots.csv`); ref: the task 6 `_fb` run, whose fresh pairs reuse only the shots of the train rows of pairs.csv. Same val/test pairs and features, paired on identical pairs.

| model | ref bal | all bal | all minus ref, bal | all minus ref, AUC |
|---|---|---|---|---|
| MLP DINO _fb | 0.737 | 0.738 | +0.002 [-0.001, +0.004] | +0.002 [+0.001, +0.003] |
| MLP DINO+CLIP _fb | 0.746 | 0.746 | -0.000 [-0.003, +0.002] | +0.002 [+0.002, +0.003] |
| MLP Qwen emb. _fb | 0.751 | 0.752 | +0.001 [-0.002, +0.004] | +0.003 [+0.002, +0.004] |

Drawing fresh pairs from all 285,621 labeled train shots instead of the 104,608 shots in the train rows of pairs.csv (2.7 times as many) gives a small, consistent ranking gain for all three families, AUC +0.002 [+0.001, +0.003] DINO `_fb`, +0.002 [+0.002, +0.003] DINO+CLIP `_fb`, +0.003 [+0.002, +0.004] Qwen `_fb`, but no clear change in balanced accuracy (+0.002, -0.000, +0.001, every CI around 0).
New shots of the same movies add far less than new movies: one doubling of the train movies gave +0.005 to +0.010 AUC for these models (learning curve). The overfitting is to the style of the train movies, not to their particular shots.
With the larger pool the best epoch comes later (DINO 78 to 92 against 51 to 86, DINO+CLIP 56 to 94 against 30 to 68, Qwen 73 to 100 against 32 to 58; run json files, not tabulated), and one Qwen seed peaked at the last epoch, so the fixed 100-epoch budget cuts these runs short; that was not tuned.

## Learning curve: 25%, 50% and 100% of the 190 train movies

Test AUC of 5-seed ensembles; 25% and 50% are the mean (range) over 3 nested subset draws, 100% is the task 6 run. Differences: test AUC of the larger minus the smaller fraction, averaged over subset draws, 95% CI from resampling test movies.

| model | 25% test AUC | 50% test AUC | 100% test AUC | 50-25 | 100-50 |
|---|---|---|---|---|---|
| MLP DINO plain | 0.791 (0.790 to 0.792) | 0.797 (0.796 to 0.797) | 0.803 | +0.005 [+0.005, +0.006] | +0.006 [+0.005, +0.007] |
| MLP DINO _fb | 0.804 (0.802 to 0.805) | 0.809 (0.808 to 0.810) | 0.815 | +0.006 [+0.005, +0.007] | +0.005 [+0.005, +0.006] |
| MLP DINO+CLIP plain | 0.802 (0.800 to 0.803) | 0.807 (0.807 to 0.808) | 0.813 | +0.005 [+0.005, +0.006] | +0.006 [+0.005, +0.007] |
| MLP DINO+CLIP _fb | 0.813 (0.812 to 0.814) | 0.820 (0.819 to 0.820) | 0.826 | +0.007 [+0.006, +0.008] | +0.006 [+0.005, +0.007] |
| MLP Qwen emb. plain | 0.798 (0.797 to 0.800) | 0.805 (0.805 to 0.805) | 0.812 | +0.007 [+0.005, +0.008] | +0.007 [+0.006, +0.009] |
| MLP Qwen emb. _fb | 0.807 (0.804 to 0.810) | 0.818 (0.816 to 0.819) | 0.828 | +0.010 [+0.008, +0.012] | +0.010 [+0.008, +0.012] |

Every doubling of the train movies (48, 95, 190) raises test AUC by +0.005 to +0.010, every CI clear of 0, and the second doubling adds as much as the first for every model (DINO `_fb` +0.006 then +0.005, DINO+CLIP `_fb` +0.007 then +0.006, Qwen `_fb` +0.010 then +0.010). The curve is close to linear in the log of the number of movies and has not flattened at 190, so more labeled movies would still help; this fits the task 6 finding that the MLP overfits to the style of its train movies.
Qwen `_fb` gains the most per doubling: on 25% it is below DINO+CLIP `_fb` (0.807 against 0.813), on 100% slightly above (0.828 against 0.826), so its lead depends on the amount of training data.
The fallbacks are worth about two doublings for DINO and DINO+CLIP: `_fb` on 25% of the movies matches plain on 100% (DINO 0.804 against 0.803, DINO+CLIP 0.813 against 0.813); for Qwen `_fb` needs 50% to pass plain on 100% (0.818 against 0.812).
The CIs resample test movies only. The three subset draws spread by at most 0.006 (Qwen `_fb` on 25%, 0.804 to 0.810), less than one doubling step.
