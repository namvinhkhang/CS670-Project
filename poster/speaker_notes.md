# Speaker notes: Two Frames, One Scene?

Glance list for the poster session. Numbers are test results on 64 held-out movies unless marked val. Balanced accuracy is written "bal".
Sources: `results/` files named in brackets.

## 30-second pitch

- Question: given two shots from one movie, are they the same scene? No order, no time stamps, just two frames.
- Method: frozen image features (DINO, CLIP, Qwen embedding) plus a small MLP, against untrained similarity and a zero-shot vision-language model (VLM).
- Result: the MLP ties a 4B VLM (0.75 bal); combining them gives 0.77.
- Mechanism: the models use the background, not the people.
- Failures: the next scene in the same set, big changes in framing or color, and scene labels that a person would also dispute.

## 2-minute walk-through (follow the panel numbers)

1. Task figure: left pair is one scene (wide vs. medium shot), right pair is two adjacent scenes.
2. Pipeline: encode each frame once, build an order-free pair feature, MLP outputs P(same).
3. Hero chart: grey = untrained, pink = zero-shot VLM, blue = our MLPs, orange = combiner.
4. Blackout: removing people hurts less than removing the same amount of background.
5. Failures: recall drops with distance and color change; three shared errors shown.
6. Contribution: unordered-pair setting, controlled comparison, area-matched control, human ceiling.

## The task and why it matters

- Scene = a continuous stretch of story in one place and time (MovieNet's scene segments).
- Use: film editing, search, summaries, chaptering; also grouping photos or screenshots taken in the same place.
- Different from scene segmentation: those methods [Rao 2020, ShotCoL, BaSSL] look at a window of consecutive shots and predict boundaries. We drop order and time, so only appearance is left.
- Why hard: one scene mixes wide shots and close-ups; adjacent scenes often reuse the set; some scenes cut between two places.

## Data

- MovieNet (Huang et al., ECCV 2020): 1,100 movies; 318 have scene labels (we use only these).
- Keyframes: 3 per shot at 240p (about 397 x 240 px). We use the middle one (`img_1`).
- Split by whole movie, official MovieNet split: train 190, val 64, test 64 movies.
- Scenes: 25,170 train, 8,954 val, 8,157 test. Pairs: 97,958 train, 33,452 val, 33,268 test.
- Test pairs: 16,634 same-scene, 8,308 adjacent-scene negatives, 8,326 distant-scene negatives.
- Features cached for 183,305 shots per family (only the shots that appear in pairs).
- Example movie (tt0047396): 123 scenes, 792 shots, 54 single-shot scenes, median 2 shots per scene.

## Annotations available

- Scene segments: shot ranges per scene (all 318 movies). This is the label.
- Person boxes (cast): 247 movies, on all 3 keyframes. Only 27% of test pairs have a box on both frames.
- Story segments (coarser than scenes): 292 movies, used in one analysis.
- Shot-scale labels: almost none for scene-labeled movies (14 of 318), so we measured scale from person-box area instead.
- Place and action tags on scenes: only some movies (empty in the sample movie); used in one analysis.

## Preprocessing and pairs

- Positive: two different shots of one scene (scene needs at least 2 shots).
- Negative: same anchor plus a shot from the adjacent scene ("neighbor", hardest) or a non-adjacent scene of the same movie ("far").
- A third tier, other movie, is a sanity reference only: never in training or the main score.
- Balanced 1:1, so chance is 0.50. Caps: 4 pairs per scene, 300 groups per movie, so long movies do not dominate.
- No cropping or augmentation beyond each encoder's own resize. CLIP's default center crop dropped 40% of the width; a later full-frame run fixed this (the poster shows full-frame CLIP).

## Features (all frozen)

- **DINO ViT-B/16** (Caron et al., ICCV 2021): self-supervised vision transformer, trained without labels by matching a student to a teacher on different crops. 768-d CLS vector. Good at layout, texture, objects; strong for near-duplicate and instance retrieval.
- **CLIP ViT-B/16** (Radford et al., ICML 2021): image encoder trained to match 400M images with their captions. 512-d vector. Semantic, language-like ("a kitchen at night").
- **Qwen3-VL-Embedding-2B**: embedding model built on a 2B vision-language model, trained for retrieval. 2048-d, last-token pooling.
- **DINO+CLIP**: the two vectors concatenated (1,280-d).
- **Place features** (provided by MovieNet, 2048-d): only 98 movies survive in the download, so a side result: 0.703 bal, ties DINO trained on the same movies.

### Why frozen?

- The question is what generic pretrained features already know about "same scene"; fine-tuning would change the features we are studying.
- 190 training movies is small: even the MLP overfits to the style of its train movies; fine-tuning an 86M-parameter ViT would overfit more.
- Compute: one consumer GPU. Features are extracted once and cached; every MLP run then takes minutes.
- Fair comparison: the same MLP and hyperparameters for every feature family.

## Model and training

- Pair feature: [f(A) x f(B), |f(A) - f(B)|] (elementwise product and absolute difference). Symmetric, so swapping A and B gives the same score.
- Product channel works like a learnable cosine; difference channel shows where the two frames differ. Ablation: the product channel carries most of it [further_a2].
- Pair features standardized with train-pair statistics (without that the net stalls).
- MLP: one hidden layer of 256, ReLU, dropout 0.5, sigmoid output. Parameters: 0.39M (DINO), 0.66M (DINO+CLIP), 1.05M (Qwen).
- AdamW, lr 1e-4, weight decay 0.1, batch 256, binary cross-entropy; epoch picked by val AUC.
- Hyperparameters tuned on val only: the grid was flat (spread 0.0009 AUC), so the problem is not tuning.
- 5 seeds per model; reported score = mean logit of the 5 seeds (seed spread only 0.0003 to 0.0006 AUC).

### What is `_fb`?

- "Fallback" setting chosen in task 6 to fight overfitting: (1) fresh training pairs drawn every epoch from the train shots, same rules; (2) Gaussian noise (sd 0.5) on the standardized pair features during training; 100 epochs.
- Chosen by val AUC among all fallbacks and combinations (24 configs). Test never chose anything.
- Gain over plain training (bal): DINO 0.727 to 0.737, DINO+CLIP 0.735 to 0.746, Qwen 0.734 to 0.751 [eval_before_test, eval_after_test].
- Every MLP on the poster is `_fb`.
- `_fbc` adds per-movie centering (subtract each movie's mean feature). It needs the test movie's frames, so it is a transductive ablation only: +0.002 to +0.016, all on distant negatives, and it hurts other-movie rejection.

## Baselines

- Random: 0.50.
- Cosine similarity of frozen features, one cutoff fitted on val: DINO 0.673 bal (AUC 0.733), Qwen-Emb cosine AUC 0.728.
- Color histogram: HSV 8x4x4 bins on a 64x36 thumbnail, histogram intersection: 0.680 bal (AUC 0.742). It beats DINO cosine: raw color is a strong cue for "same set".
- Zero-shot VLM, Qwen3-VL-2B and 4B Instruct: both frames plus "Do these two movie frames come from the same scene? Answer Yes or No." Score = logit(Yes) minus logit(No), averaged over both frame orders, cutoff from val. 2B 0.739 (AUC 0.816), 4B 0.747 (AUC 0.832).
- 4B: chosen by a rule written before any 4B result (val AUC +0.020 over 2B on the same 4,000 val pairs). 68 min for all pairs at 8.66 pairs/s on the GPU, 13.0 GB total VRAM.
- Combiner ("Ensemble"): logistic regression on the scores of VLM 4B + MLP Qwen + MLP DINO+CLIP, fitted on val pairs: 0.771 bal, AUC 0.855.

## Evaluation

- Balanced accuracy = (recall on same-scene pairs + recall on different-scene pairs) / 2. Chance 0.50 on any subset, even unbalanced slices.
- Cutoff: the threshold with the best balanced accuracy on val pairs, applied unchanged to test.
- ROC-AUC: threshold-free ranking quality.
- 95% CIs: 1,000 bootstrap resamples of test movies (not pairs, since pairs in one movie are correlated).
- Paired differences: two models scored on identical pairs, difference resampled the same way. "Tie" = CI includes 0.
- Slices: negative tier, shot distance, scene length, color similarity, shot scale (person-box area), number of people.
- Rule: never choose a model, cutoff, bin or fallback from test numbers. Val diagnostics decide.

## Results (test, 64 movies, 33,268 pairs)

| scorer | bal | AUC |
|---|---|---|
| color histogram | 0.680 | 0.742 |
| DINO cosine | 0.673 | 0.733 |
| VLM 2B zero-shot | 0.739 | 0.816 |
| VLM 4B zero-shot | 0.747 | 0.832 |
| MLP CLIP (full frame) | 0.722 | 0.799 |
| MLP DINO | 0.737 | 0.815 |
| MLP DINO+CLIP | 0.746 | 0.826 |
| MLP Qwen-Emb | 0.751 | 0.828 |
| combiner (VLM 4B + 2 MLPs) | 0.771 | 0.855 |

- MLP Qwen minus VLM 4B: +0.005 [-0.002, +0.011] bal, a tie. DINO+CLIP minus VLM 4B: -0.000 [-0.007, +0.006].
- Against the 2B VLM the MLPs were ahead (Qwen +0.013 [+0.007, +0.019]); the 4B closes that gap.
- Combiner over VLM 4B: +0.025 [+0.020, +0.029]. The VLM and the MLPs make different errors (about half overlap).
- Headline model rule (val AUC, ties within 0.005 go to the simpler model): Qwen `_fb` and DINO+CLIP `_fb` are tied.
- Size: DINO+CLIP uses two ViT-B encoders (about 86M parameters each) plus a 0.66M MLP, against a 4B-parameter VLM.

## What carries the signal (blackout)

- Person boxes from a Faster R-CNN v2 detector (COCO) on every shot; 79% of test pairs have a person on both frames.
- Conditions: people blacked out; the same mask moved to another spot (exact same pixel count, seeded wrap-around shift); people kept and background blacked out.
- Without retraining, blacking out people costs 0.089 to 0.126 bal, but a model trained on full frames is thrown off by any big black box, so we retrain on masked frames and compare with an equal-area control.
- Retrained on masked frames: people removed costs 0.037 to 0.047 AUC, the moved mask 0.048 to 0.064, for DINO, CLIP, DINO+CLIP and Qwen. So background pixels carry more scene signal than people pixels.
- Why the control matters: a first random-box control covered less area (51% vs 56%) and was too weak. The moved mask fixes area and shape.
- People carry movie identity: for CLIP and Qwen, removing people hurts telling movies apart more than the moved mask does. The cast is constant over a movie, so it does not separate scenes.
- CLIP caveat (solved): with the center crop CLIP's controls were unequal; on the full frame CLIP behaves like the others.
- Region types (SegFormer-B2 on ADE20K, DINO `_fb` only, same moved-mask control): after retraining, blacking out structure (walls, buildings), nature (sky, trees) or objects costs about what the same mask moved elsewhere costs (AUC +0.005, -0.001, -0.001); people cost less (+0.010). The signal is spread over the non-person frame, no one region type holds it. Losses follow area: structure (45% of a frame) -0.035 bal, people -0.021, nature and objects -0.009.

## Where it fails

- Hardest negative: the adjacent scene. MLP Qwen 0.724 bal on adjacent, 0.779 on distant.
- Same story segment makes adjacent negatives harder still: -0.051 to -0.072 bal for learned models and the VLM.
- Recall on same-scene pairs falls with shot distance: MLP Qwen 0.80 (1 to 2 shots apart) to 0.61 (21+).
- Color change: below histogram similarity 0.3, recall is 0.54 for MLP Qwen, 0.41 for VLM 4B, 0.20 for DINO cosine.
- Long scenes are harder: recall falls 0.09 to 0.13 from short scenes to scenes of 30+ shots.
- Shot scale: wide shot vs. close-up is the lowest cell for every model (detector boxes).
- Near-identical different-scene pairs (color near-duplicates) explain at most 0.01.
- False "same" errors are more color-similar than correct negatives for every model: color is a lure.
- The three examples: (1) wide shot vs. close-up with a color shift, (2) one scene label covering an exterior and an interior, (3) the next scene in the same street with the same car (a person would also say same).

## Labels and human check

- 100 test pairs (50 same, 25 adjacent, 25 distant), two annotators, same two frames the models see, blind to the label.
- Can't tell: A 12, B 18. On the 75 pairs both answered: A 0.747, B 0.813; MLP Qwen 0.760, DINO+CLIP 0.747, VLM 4B 0.733, VLM 2B 0.707. With n = 75 these are a tie (Wilson CIs about +/- 0.1).
- Annotator agreement: kappa 0.757 on the 75 pairs.
- 12 pairs where both annotators contradict the label: the models also contradict it on 10.
- Blind recheck of 50 model errors and 26 correct controls: the rater disagreed with the label on 16/40 errors vs. 2/23 controls (p = 0.009). The rater's scene answer follows their place answer 46/54 times.
- Reading: labels follow story segments; a person judging from two frames uses place. Part of the remaining error is that gap, not the features.

## Retrieval (the photo-grouping use case)

- Whole-movie search: 6,400 query shots on 64 test movies; the shots of the same movie are the candidates.
- MLP DINO+CLIP: hit@1 0.748 (top result is a same-scene shot), mAP 0.338. Random: hit@1 0.037, mAP 0.039.
- Reference using time (nearest shot index first, not a model): hit@1 0.940, mAP 0.836. Appearance finds one scene mate, not all of them.
- In retrieval DINO+CLIP beats Qwen (mAP 0.338 vs 0.311), the reverse of the pair task.
- Human review of 40 retrieval failures: 19 same, 11 different, 10 unsure.

## Extra checks (if asked)

- More data helps: +0.005 to +0.010 AUC per doubling of training movies (48, 95, 190), not flattened.
- Three keyframes per shot averaged (task 11): +0.011 to +0.014 bal for the MLPs (DINO, DINO+CLIP, Qwen, plain and `_fb`; `_fb` DINO+CLIP 0.758, Qwen 0.762), +0.008 for DINO cosine, as much as the fallbacks. Not run for CLIP alone, the histogram, the VLMs or the ensemble. Main results keep the middle keyframe so every scorer, including the one-frame VLM prompt, sees the same frame.
- Resolution: half resolution no change, quarter -0.005.
- The MLP is not just cosine plus color: a logistic regression on cosine + histogram stays 0.035 to 0.046 below it.
- Grayscale input costs every scorer; background color alone is far below the models.
- Which movies are hard: only mean scene length predicts it (longer scenes, harder); color, darkness, runtime and rating do not.
- Shared place tags and shared characters raise false "same" answers; CLIP and the VLM react most to cast.

## Limitations

- Main results use one keyframe per shot (three help the MLPs, see above); no audio, subtitles or time.
- Labels mix place and story; some pairs are ambiguous even to people.
- One dataset (MovieNet), 64 test movies; CIs over movies are wide-ish (about +/- 0.01 bal).
- The VLM is zero-shot with one prompt; prompt tuning or fine-tuning might help it.
- Bigger VLMs (8B) not run.

## Contribution vs. prior work

- Scene segmentation work (Rao et al. CVPR 2020, ShotCoL CVPR 2021, Wu et al. CVPR 2022, BaSSL ACCV 2022) predicts boundaries from ordered shot sequences and reports boundary AP. We study unordered pairs, which isolates appearance and fits photo collections.
- Controlled comparison on identical pairs: untrained cues, frozen features + MLP, zero-shot VLMs, with movie-level CIs and paired differences.
- Mechanism with a proper control: area-matched blackout shows background over people.
- Human ceiling and label rechecks quantify how much error is label ambiguity.

## Tough questions, short answers

- **Why not fine-tune the encoder?** Too few movies (190); the MLP already overfits movie style. And the question is what frozen features encode.
- **Why not use time order?** That is scene segmentation; we want an appearance-only score that works for unordered photos. With time, a trivial nearest-shot rule gets hit@1 0.940.
- **Is 0.75 good?** Two people on the same frames scored 0.75 and 0.81; models are within that range on the same 75 pairs.
- **Is the VLM comparison fair?** It is zero-shot with a fixed prompt and a val-fitted cutoff, same pairs. It is a strong baseline, not tuned; the MLP is trained on 190 movies.
- **Did you tune on test?** No. Every cutoff, epoch, fallback and the 4B decision came from val; test was read once per final model.
- **Why does the histogram beat DINO cosine?** Same set means same palette and light; DINO cosine is sensitive to viewpoint and framing.
- **Why is CLIP weakest?** Partly its center crop (40% of the width lost): full frame raised CLIP from 0.700 to 0.722. DINO still leads it.
- **Why is the adjacent scene hard?** Often the same set or location, and the story label changes while the place does not.
- **What does the blackout prove?** Under equal masked area, people pixels carry less scene information than background pixels.
- **Why balanced accuracy?** Slices are not balanced; balanced accuracy keeps chance at 0.50 everywhere.
- **Hardware?** One AMD RX 9070 XT (16 GB) with ROCm; VLM 4B took 68 minutes for all test and val pairs.

## Glossary

- AUC: probability a random same-scene pair scores above a random different-scene pair.
- hit@1: share of queries whose top result is from the same scene. mAP: mean average precision over all scene mates.
- Bootstrap over movies: resample whole test movies with replacement, recompute, take the 2.5 and 97.5 percentiles.
- Logit(Yes) - logit(No): the VLM's confidence in "Yes" relative to "No" for the next token.
- Kappa: agreement between two people corrected for chance.
- ViT-B/16: vision transformer, base size, 16 x 16 pixel patches.
