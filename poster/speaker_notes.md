# Speaker notes: Two Frames, One Scene?

Glance list for the poster session. Numbers are test results on 64 held-out movies unless marked val. Balanced accuracy is written "bal".
All DINO numbers are DINOv3. Two headline models (decided 2026-12-04): MLP DINOv3+CLIP `_fb` and MLP Qwen3-VL-Embedding-8B `_fb`. "Qwen" alone means the 2B embedding. Since task 16 (2026-12-06) the 8B embedding went through the slices, centering, blackout, retrieval, learning curve, all-train-shot and channel analyses too; the poster shows only the 8B (the 2B results stay in the report). Sources: the report (`report/latex/`, CVPR-style; `report/report.md` is the earlier draft) and the `results/` files in brackets.
Poster layout since the 2026-12-07 rewrite: 1 Problem and why it matters, 2 Method and hypothesis, 3 Experimental setup, 4 Principal results, 5 Background not people, 6 Failure cases and limitations; Contribution and references sit in the footer.

## 30-second pitch

- Question: given two shots from one movie, are they the same scene? No order, no time stamps, just the frames.
- Method: frozen image features (DINOv3, CLIP, Qwen embedding 2B and 8B) plus a small MLP, against untrained similarity and a zero-shot vision-language model (VLM).
- Result: two MLPs tie at the top, on DINOv3 + CLIP and on the Qwen 8B embedding; both beat a 4B VLM, 0.779 and 0.775 against 0.756 bal with three keyframes per shot; combining the VLM and both gives 0.793.
- Mechanism: the models lean on the background, not the people.
- Failures: the next scene in the same set, big changes in framing or color, and scene labels that a person would also dispute.

## 2-minute walk-through (follow the panel numbers)

1. Problem (1): the left pair is one scene (wide vs. medium shot), the right pair is two adjacent scenes. Frames make up shots, shots make up scenes; two frames alone rarely settle it. Beyond movies: video editing, photo grouping.
2. Method (2): hypothesis (a frame's setting marks its scene); pipeline figure: encode each keyframe once with a frozen encoder, build an order-free pair feature (product and absolute difference), MLP outputs P(same). Fresh pairs and noise curb overfitting; settings tuned once on val; baselines are random, cosine, histogram, zero-shot VLM. Full spoken text for sections 2 to 6 and the closing: the "Spoken script" sections below.
3. Setup (3): 318 movies split 190 / 64 / 64, 33,268 test pairs, AUC and balanced accuracy, 5 seeds, CIs over movies, nothing tuned on test.
4. Results (4), hero chart (three keyframes per shot): grey = untrained, pink = zero-shot VLM, blue = our MLPs, orange = ensemble. One-keyframe results are the bullets under it.
5. Blackout (5): removing people hurts less than removing the same amount of background (DINOv3, CLIP, Qwen 8B; the 2B is in the report only).
6. Failures and limitations (6): recall drops with distance and color change; three errors every headline scorer makes; the next scene, shot distance and color bullets; people vs. models on 75 pairs (a tie); then the three limitations.
7. Footer, Contribution: unordered-pair setting, same pairs for every scorer, CIs over movies, nothing chosen on test, blackouts put the signal in the background.

## Spoken script: section 2, Method and hypothesis (about 2.5 minutes)

**Hypothesis (10 s).** "Our idea is simple. A frame's setting, meaning the place, the lighting and the set, marks which scene it belongs to. So if frozen features capture that setting, a small model should be able to say whether two shots share a scene."

**Pipeline (about 90 s).** "Here is how it works. We start with two shots from one movie. MovieNet gives three keyframes per shot. Most of our experiments use the middle one; for the headline comparison we use all three, and the feature models average them while the VLM sees all three. Each image goes through a frozen encoder: DINOv3, CLIP, or the Qwen3-VL-Embedding 8B model. We never fine-tune them. That keeps the question clean, because we are asking what these features already know. It also suits 190 training movies, which is too little data to fine-tune a vision transformer without overfitting. And we extract features once and cache them, so every training run takes minutes on one consumer GPU.

"Next we combine the two feature vectors. The pair feature has two parts: the elementwise product, which shows which feature dimensions agree, and the absolute difference, which shows how far apart they are. Swapping A and B gives the same score, so order does not matter. These features come out tiny, about one over the dimension, so we rescale every dimension to mean zero and standard deviation one, using the training pairs only. Without that, training stalled.

"On top sits an MLP with one hidden layer of 256 units and dropout 0.5. It outputs the probability that the two shots share a scene. The product channel carries most of the signal: with only the product, DINOv3 loses 0.009 balanced accuracy, with only the difference 0.025. So the model learns which dimensions should match, something a plain cosine with equal weights cannot do."

**Overfitting (30 s).** "Early on, the MLP memorized the training movies. Train AUC reached 0.91 to 1.00 while validation stayed flat. Two fixes helped. First, we draw fresh training pairs every epoch from the same shots, so it never sees the same pairing twice. Second, we add noise to the features during training. Together they raised validation AUC from 0.803 to 0.813. We tuned settings once on validation, and every encoder reuses them. We never tuned on test."

**Baselines (20 s).** "We compare against four baselines. Random is 50 percent. Cosine similarity of the features reaches 0.695 for DINOv3. An HSV color histogram reaches 0.680. And a zero-shot Qwen3-VL 4B sees both frames and is asked whether they come from the same scene."

If asked: sizes (DINOv3 768-d, CLIP 512-d, DINOv3+CLIP 1,280-d, Qwen 8B 4,096-d int8; MLPs 0.66M and 2.10M parameters); AdamW, lr 1e-4, weight decay 0.1, batch 256, epoch by val AUC; 5 seeds averaged as mean logit; 16-configuration grid flat (val AUC 0.8022 to 0.8031); centering reached 0.8208 on val but is transductive, so ablation only.

## Spoken script: section 3, Experimental setup (about 1 minute)

"We use MovieNet, the 318 movies that come with scene labels. We split by whole movie, never by pair, because shots of one movie look alike and a pair-level split would leak: 190 movies for training, 64 for validation and 64 for test.

"From each movie we build pairs. A positive is two different shots of one scene. A negative takes the same anchor shot and pairs it with a shot from another scene, either the adjacent scene, which is the hard case, or a distant scene of the same movie. Positives and negatives are balanced one to one, so chance is exactly 50 percent. That gives 33,268 test pairs.

"We report two numbers. Balanced accuracy is the average of recall on same-scene pairs and recall on different-scene pairs, with the threshold picked on validation and applied unchanged to test. AUC measures how well the score ranks same-scene pairs above different-scene ones, with no threshold. Every learned model is the average of five seeds. Confidence intervals come from resampling whole test movies, not pairs, because pairs from one movie are correlated. And nothing, not a threshold, an epoch or a model, was chosen on the test set."

If asked: pairs are capped at 4 per scene and 300 groups per movie so long movies do not dominate; about 3.77 percent of keyframes are near-black and were dropped; differences between two models are paired on identical pairs and resampled the same way, and "tie" means the interval includes zero; the test set holds 16,634 same-scene pairs, 8,308 adjacent and 8,326 distant negatives.

## Spoken script: section 4, Principal results (about 2 minutes)

"This chart is the main result. Every scorer sees all three keyframes of each shot, so the comparison with the vision-language model is fair. Grey bars are untrained: a color histogram at 0.688 and the cosine similarity of DINOv3 features at 0.703. Pink is the zero-shot Qwen3-VL 4B, which sees both frames and answers whether they are the same scene: 0.756. Blue are our MLPs on frozen features.

"Two of them tie at the top. The MLP on DINOv3 plus CLIP reaches 0.779, 0.023 above the VLM, with a confidence interval of plus 0.017 to plus 0.029. The MLP on the Qwen 8B embedding reaches 0.775, 0.019 above. The two differ by 0.004, and the interval touches zero, so we call it a tie. CLIP alone is weaker, 0.737, and the MLP on DINOv3 alone gets 0.771.

"The orange bar combines the VLM and the two MLPs. It reaches 0.793, 0.036 above the VLM alone. That works because the VLM and the MLPs make partly different mistakes: both are wrong on only about 42 percent of the pairs that either one gets wrong.

"With a single middle keyframe per shot the picture is the same: 0.767 and 0.762 against 0.747 for the VLM. So even a small trained head on frozen features beats a 4-billion-parameter model that is asked the question directly.

"Last bullet: the photo-grouping use case. Given one shot, we rank every other shot of its movie, about 1,500 candidates. For 76 percent of queries with DINOv3 plus CLIP, and 73 percent with the 8B, the top result is a shot from the same scene. Random would be 4 percent."

If asked: hit@1 0.760 and 0.731, mAP 0.371 and 0.351, 6,400 anchors on the 64 test movies; a time-based reference that just returns the nearest shot in the movie gets hit@1 0.940, but it is not a model and needs order; the 8B ties on pairs but trails DINOv3 plus CLIP in retrieval (mAP -0.020); on the middle keyframe the MLPs lead the VLM 4B by +0.020 (DINOv3 plus CLIP) and +0.015 (8B).

## Spoken script: section 5, Background, not people (about 90 seconds)

"A natural guess is that models match scenes by who is in the frame. We tested it. We detect every person with a Faster R-CNN detector, which finds a person in both shots for 79 percent of the test pairs, and black them out. The three pictures show the original, the people removed, and a control where the exact same black mask is moved somewhere else. The control matters: it removes the same number of pixels, so any difference is about what is under the mask, not how much is hidden.

"If we only blank the frames the models were trained on, everything drops by 0.03 to 0.12, because a big black box is out of distribution. So we retrain each model on the altered frames. Now the bars: blue is the AUC lost when people are removed, orange when the moved mask is removed. For every model, blue is lower. Removing people costs less than removing an equal area of something else, by 0.007 to 0.023 AUC. So the background carries more scene signal than the people do.

"Two more findings. With pixel masks, DINOv3 loses more when walls, floors and buildings are removed than when an equal area is removed, so it reads the room itself. And people are not useless: blacking them out hurts telling movies apart more than the moved mask does. The cast marks the movie, not the scene."

If asked: our first control used random boxes and covered only 51.0 percent of the frame against 55.9 percent for people, so it was too weak; the moved mask fixes area and shape. CLIP is a special case, because its center crop breaks the area match, so the poster uses its full-frame version. Numbers: retrained person minus moved-mask AUC is +0.008 for DINOv3, +0.007 for DINOv3 plus CLIP, +0.009 [+0.004, +0.015] for the 8B and +0.023 for full-frame CLIP; structure minus an equal area is -0.010 [-0.015, -0.005] for DINOv3.

## Spoken script: section 6, Failure cases and limitations (about 2 minutes)

"Now where it fails. These two curves show recall on same-scene pairs. On the left, as the two shots get farther apart in the movie, recall falls from 0.814 for neighbors to 0.600 at 21 or more shots apart. On the right, recall depends strongly on color. When the two frames differ a lot in color, recall is 0.516; when they are similar, it is 0.965. Same scene, different look is the hardest case.

"The three examples show typical errors that every headline model gets wrong. A wide shot and a close-up with a color shift, missed. One scene whose label covers both an exterior and an interior, missed. And on the right, the next scene on the same street with the same car, wrongly called the same. A person would say the same here too.

"In numbers: the adjacent scene is the hardest negative, 0.736 for DINOv3 plus CLIP and 0.729 for the 8B, against 0.798 for distant scenes. Wide against close-up is the weakest framing, 0.739, compared with 0.785 when both shots have the same scale.

"The bar chart shows why we think labels are part of the story. Two annotators looked at 75 test pairs, from the same two frames. One scored 0.75 and the other 0.81. The models score between 0.72 and 0.75, so people and models tie. Where both annotators contradict the label, 12 pairs, DINOv3 plus CLIP agrees with the label on only one. The model sides with the people.

"The limitations. We use at most three small 240p keyframes per shot and no temporal context. Some labeled pairs are ambiguous, since a MovieNet scene is a story segment, not a place. And it is one dataset, although more movies still help, about 0.005 to 0.008 AUC per doubling, with no sign of flattening."

If asked: a blind recheck of model errors showed the rater's scene answer contradicts the label on 16 of 40 errors against 2 of 23 correct controls (23 of 42 against 2 of 24 for the 8B), mostly on missed positives; neighbors from the same story segment are harder still (-0.052 for DINOv3 plus CLIP); annotator agreement is kappa 0.757; the annotators saw only the two frames, blind to the label and to any model answer, and the chart scores the current models on the same 75 items; grayscale costs every model, so color is signal too, not only a lure.

## Spoken script: Contribution and closing (about 30 seconds)

"To sum up. Scene segmentation methods predict boundaries from ordered sequences of shots. We ask a different question, whether two unordered frames share a scene, which isolates what the images carry and fits photo collections. Every scorer sees the same pairs, our intervals resample movies, and nothing was chosen on the test set. And the area-matched blackouts show that the signal lives in the background. Thank you, happy to take questions."

## The task and why it matters

- Frames make up shots (sequences of frames), and shots make up scenes: a scene is a continuous stretch of story in one place and time (MovieNet's scene segments). A scene mixes many angles and characters, so two frames alone rarely settle it.
- Use: film editing, search, summaries, chaptering; also grouping photos or screenshots taken in the same place.
- Different from scene segmentation: those methods [Rao 2020, ShotCoL, BaSSL] look at a window of consecutive shots and predict boundaries. We drop order and time, so only appearance is left.
- Why hard: one scene mixes wide shots and close-ups; adjacent scenes often reuse the set; some scenes cut between two places.

## Data

- MovieNet (Huang et al., ECCV 2020): 1,100 movies; 318 have scene labels (we use only these; the poster says 318, and 190 + 64 + 64 adds up to it).
- Hierarchy: a scene (story segment) is made of shots; a shot is one continuous camera take; a keyframe is a single still image standing in for a shot. MovieNet gives 3 keyframes per shot (`img_0`, `img_1`, `img_2`), so shots and keyframes are different levels.
- Keyframes: 3 per shot at 240p (about 397 x 240 px). One-keyframe results use the middle one (`img_1`): the slices, blackouts, retrieval, human check and the result bullets under the hero chart. The hero chart itself uses all three (feature models average the three normalized features; the VLM and the histogram average their scores over the three same-index frame pairs), so the VLM and the MLPs see the same frames.
- Split by whole movie, official MovieNet split: train 190, val 64, test 64 movies.
- Scenes: 25,170 train, 8,954 val, 8,157 test. Pairs: 97,958 train, 33,452 val, 33,268 test.
- Test pairs: 16,634 same-scene, 8,308 adjacent-scene negatives, 8,326 distant-scene negatives.
- Features cached for 183,305 shots per family (only the shots that appear in pairs).
- Example movie (tt0047396): 123 scenes, 792 shots, 54 single-shot scenes, median 2 shots per scene.

## Annotations available

- Scene segments: shot ranges per scene (all 318 movies). This is the label.
- Person boxes (cast): 247 movies, on all 3 keyframes. Only 27% of test pairs have a box on both frames, so we also ran a person detector (79%).
- Story segments (coarser than scenes): used in one analysis.
- Shot-scale labels: almost none for scene-labeled movies (14 of 318), so we measured scale from person-box area instead.
- Place and action tags on scenes: only some movies; used in one analysis (25 tagged test movies).

## Preprocessing and pairs

- Positive: two different shots of one scene (scene needs at least 2 shots).
- Negative: same anchor plus a shot from the adjacent scene ("neighbor", hardest) or a non-adjacent scene of the same movie ("far").
- A third tier, other movie, is a sanity reference only: never in training or the main score.
- Balanced 1:1, so chance is 0.50. Caps: 4 pairs per scene, 300 groups per movie, so long movies do not dominate.
- No cropping or augmentation beyond each encoder's own resize. CLIP's default center crop sees only the middle 60% of the width; the poster's CLIP rows use the full frame.

## Features (all frozen)

- **DINOv3 ViT-B/16** (Siméoni et al., 2025): the successor of DINO, self-supervised (no labels), trained on a much larger image set (checkpoint `dinov3-vitb16-pretrain-lvd1689m`). 768-d CLS vector, whole frame resized to 224 x 224.
- **CLIP ViT-B/16** (Radford et al., ICML 2021): image encoder trained to match images with their captions. 512-d vector. Semantic, language-like ("a kitchen at night").
- **Qwen3-VL-Embedding-2B**: embedding model built on a 2B vision-language model, trained for retrieval. 2048-d, last-token pooling.
- **Qwen3-VL-Embedding-8B**: the same embedding model at 8B, 4096-d. Weights quantized to int8 by us (groups of 32), because the published quantized checkpoints expand to bf16 on our AMD card and do not fit. Headline model, tied with DINOv3+CLIP.
- **DINOv3+CLIP**: the two vectors concatenated (1,280-d). Headline model, tied with the Qwen 8B embedding.
- **Place features** (provided by MovieNet, 2048-d): only 98 movies survive in the download. At equal data DINOv3 beats them: +0.032 [+0.020, +0.043] bal (`_fb`).

### How the encoder and the headline were chosen

- DINOv3 replaced the DINO we started with by a rule written before its run (`_fb` val AUC higher by more than 0.005: 0.840 against 0.817), settings frozen.
- Headline model by val AUC, ties within 0.005 to the simpler model: DINOv3+CLIP `_fb` 0.846, DINOv3 `_fb` 0.840, Qwen `_fb` 0.829.
- The 8B embedding came last with its own rule (beat the 2B `_fb` by more than 0.005 val AUC: 0.844 against 0.829). It tied DINOv3+CLIP on val (0.844 against 0.846); we chose to name both instead of giving the tie to the simpler model.

### Why frozen?

- The question is what generic pretrained features already know about "same scene"; fine-tuning would change the features we are studying.
- 190 training movies is small: even the MLP overfits to the style of its train movies; fine-tuning an 86M-parameter ViT would overfit more.
- Compute: one consumer GPU. Features are extracted once and cached; every MLP run then takes minutes.
- Fair comparison: the same MLP and hyperparameters for every feature family.

## Model and training

- Pair feature: [f(A) x f(B), |f(A) - f(B)|] (elementwise product and absolute difference). Symmetric, so swapping A and B gives the same score.
- Product channel works like a learnable cosine; difference channel shows where the two frames differ. Ablation (DINOv3 `_fb`): product only loses 0.009 bal, difference only 0.025, so the product channel carries most of it.
- Pair features standardized per dimension (z-score): the mean and standard deviation of each of the 2 x d columns (product and absolute difference) are computed over the training pairs only, frozen, saved with the model, and applied unchanged to val and test pairs. The features are L2-normalized, so each entry is about 1/d; without rescaling the net stalled. Per-column statistics keep the score symmetric in A and B.
- MLP: one hidden layer of 256, ReLU, dropout 0.5, sigmoid output. Parameters: 0.39M (DINOv3), 0.66M (DINOv3+CLIP), 1.05M (Qwen), 2.10M (Qwen 8B).
- AdamW, lr 1e-4, weight decay 0.1, batch 256, binary cross-entropy; epoch picked by val AUC.
- Hyperparameters tuned on val only (once, with the starting DINO features), then frozen for every encoder: the grid was flat (spread 0.0009 AUC), so the problem is not tuning.
- 5 seeds per model; reported score = mean logit of the 5 seeds (seed spread only 0.0003 to 0.0006 AUC).

### What is `_fb`?

- "Fallback" setting chosen in task 6 to fight overfitting (plain training reached train AUC 0.91 to 1.00 by epoch 20 with validation flat): (1) fresh training pairs drawn every epoch from the same train shots, same rules, so the MLP never sees the same pairing twice and cannot memorize pairs; (2) Gaussian noise (sd 0.5) on the standardized pair features during training, so it cannot rely on tiny exact feature values; 100 epochs. It curbs overfitting but does not remove it: the shots are still those of 190 movies.
- Chosen by val AUC among all fallbacks and combinations (24 configs, with the starting DINO features). Test never chose anything.
- Gain over plain training (bal): DINOv3 0.750 to 0.763, DINOv3+CLIP 0.752 to 0.767, Qwen 0.734 to 0.751.
- Every MLP on the poster is `_fb`.
- `_fbc` adds per-movie centering (subtract each movie's mean feature). It needs the test movie's frames, so it is a transductive ablation only: +0.003 overall for DINOv3 (inside the noise), helps on distant negatives, costs other-movie rejection (-0.037 and -0.044).

## Baselines

- Random: 0.50.
- Cosine similarity of frozen features, one cutoff fitted on val: DINOv3 0.695 bal (AUC 0.759); CLIP 0.645, Qwen 0.670.
- Color histogram: HSV 8x4x4 bins, histogram intersection: 0.680 bal (AUC 0.742). It beats every cosine except DINOv3: raw color is a strong cue for "same set".
- Zero-shot VLM, Qwen3-VL-2B and 4B Instruct: both frames plus "Do these two movie frames come from the same scene? Answer Yes or No." Score = logit(Yes) minus logit(No), averaged over both frame orders, cutoff from val. One keyframe: 2B 0.739 (AUC 0.816), 4B 0.747 (AUC 0.832). Three keyframes: 4B 0.756 (AUC 0.840).
- 4B: chosen by a rule written before any 4B result (val AUC +0.020 over 2B on the same 4,000 val pairs). 68 min for all pairs at 8.66 pairs/s, 13.0 GB total VRAM.
- Ensemble: logistic regression on the scores of VLM 4B + MLP Qwen 8B + MLP DINOv3+CLIP, fitted on val pairs: one keyframe 0.783 (AUC 0.862), three keyframes 0.793 (AUC 0.872). With the 2B embedding instead: 0.781 and 0.791.

## Evaluation

- Balanced accuracy = (recall on same-scene pairs + recall on different-scene pairs) / 2. Chance 0.50 on any subset, even unbalanced slices.
- Cutoff: the threshold with the best balanced accuracy on val pairs, applied unchanged to test.
- ROC-AUC: threshold-free ranking quality.
- 95% CIs: 1,000 bootstrap resamples of test movies (not pairs, since pairs in one movie are correlated).
- Paired differences: two models scored on identical pairs, difference resampled the same way. "Tie" = CI includes 0.
- Slices: negative tier, story segment, shot distance, scene length, color similarity, shot scale (person-box area), number of people.
- Rule: never choose a model, cutoff, bin or fallback from test numbers. Val diagnostics decide.

## Results: three keyframes per shot (the hero chart)

| scorer | bal | AUC | minus VLM 4B, bal |
|---|---|---|---|
| color histogram | 0.688 | 0.755 | -0.068 |
| DINOv3 cosine | 0.703 | 0.770 | -0.053 |
| VLM 4B zero-shot | 0.756 | 0.840 | |
| MLP CLIP (full frame) | 0.737 | 0.817 | -0.020 |
| MLP Qwen-Emb 2B | 0.762 | 0.841 | +0.006 [+0.000, +0.013] |
| MLP DINOv3 | 0.771 | 0.851 | +0.015 [+0.010, +0.021] |
| MLP Qwen-Emb 8B | 0.775 | 0.855 | +0.019 [+0.013, +0.025] |
| MLP DINOv3+CLIP | 0.779 | 0.856 | +0.023 [+0.017, +0.029] |
| ensemble (VLM 4B + 2 MLPs) | 0.793 | 0.872 | +0.036 [+0.031, +0.042] |

- Why three keyframes for the hero: a fair comparison needs the VLM and the MLPs to see the same frames. Feature models average the three normalized features of a shot; the VLM and the histogram average their scores over the three same-index frame pairs.
- Three keyframes help every scorer by about the same amount (+0.008 to +0.015 bal; VLM 4B +0.010, DINOv3+CLIP +0.012, Qwen 8B +0.013), so the ranking matches one keyframe.
- AUC: DINOv3+CLIP minus VLM 4B +0.016 [+0.011, +0.021], Qwen 8B +0.014 [+0.009, +0.018]; Qwen 2B ties it (+0.001 [-0.004, +0.006]).
- The two headline models tie: DINOv3+CLIP minus Qwen 8B +0.004 [+0.000, +0.008] bal (under the 0.005 margin), AUC +0.002 [-0.001, +0.005].
- Val gives the same order (AUC: ensemble 0.864, DINOv3+CLIP 0.857, Qwen 8B 0.855, VLM 4B 0.835).

## Results: one keyframe (bullets on the poster, report Table 2)

| scorer | bal | AUC |
|---|---|---|
| color histogram | 0.680 | 0.742 |
| DINOv3 cosine | 0.695 | 0.759 |
| VLM 2B zero-shot | 0.739 | 0.816 |
| VLM 4B zero-shot | 0.747 | 0.832 |
| MLP CLIP (crop), `_fb` | 0.700 | 0.773 |
| MLP Qwen-Emb 2B, `_fb` | 0.751 | 0.828 |
| MLP Qwen-Emb 8B, `_fb` | 0.762 [0.751, 0.771] | 0.842 |
| MLP DINOv3, `_fb` | 0.763 | 0.840 |
| MLP DINOv3+CLIP, `_fb` | 0.767 [0.757, 0.776] | 0.845 |
| ensemble | 0.783 | 0.862 |

- DINOv3+CLIP minus VLM 4B: +0.020 [+0.014, +0.026] bal (AUC +0.013); minus VLM 2B: +0.028 [+0.021, +0.034].
- Even plain DINOv3 (no fallbacks) beats the 2B: +0.011 [+0.004, +0.017].
- Qwen 8B `_fb` minus VLM 4B: +0.015 [+0.009, +0.022] (AUC +0.011); minus VLM 2B: +0.023 [+0.017, +0.029]; minus Qwen 2B `_fb`: +0.011 [+0.006, +0.015]. DINOv3+CLIP minus Qwen 8B: +0.005 [-0.000, +0.010], a tie.
- Qwen 2B `_fb` ties the 4B (+0.005 [-0.002, +0.011]).
- The VLM and the MLP make partly different errors: both are wrong on 0.424 of the pairs either gets wrong (0.449 for Qwen 8B), so the ensemble adds +0.016 [+0.012, +0.020] over DINOv3+CLIP and +0.021 [+0.017, +0.024] over Qwen 8B.
- CLIP adds only +0.004 to DINOv3. Size: DINOv3+CLIP uses two ViT-B encoders (about 86M parameters each) plus a 0.66M MLP, against a 4B-parameter VLM.

## What carries the signal (blackout)

- Person boxes from a Faster R-CNN v2 detector (COCO) on every shot; 79% of test pairs have a person on both frames.
- Conditions: people blacked out; the same mask moved to another spot (exact same pixel count, seeded wrap-around shift); people kept and background blacked out.
- Without retraining, every blackout costs 0.033 to 0.122 bal: a model trained on full frames is thrown off by any big black box. So we retrain on masked frames and compare with the equal-area control.
- Retrained: removing people costs less AUC than removing the moved mask, for every model: DINOv3 +0.008 [+0.004, +0.012], DINOv3+CLIP +0.007, Qwen 2B +0.011, Qwen 8B +0.009 [+0.004, +0.015], CLIP full frame +0.023. Without retraining the 8B loses slightly more from people than from the moved mask (-0.009 [-0.015, -0.004] AUC). Background pixels carry more scene signal than people pixels.
- Why the control matters: a first random-box control covered less area (51.0% vs 55.9%) and was too weak. The moved mask fixes area and shape.
- Region types (SegFormer-B2 on ADE20K): retrained DINOv3 loses more when structure (walls, floors, buildings) is removed than an equal area elsewhere (-0.010 [-0.015, -0.005]); people are now an average region (-0.004, a tie). Full-frame CLIP still finds people less informative than an equal area. So DINOv3 reads the room itself.
- People carry movie identity: removing them hurts telling movies apart more than the moved mask for CLIP, Qwen 2B and 8B and DINOv3+CLIP (-0.010 to -0.026 movie AUC; 8B -0.013 [-0.024, -0.002]). The 8B has less movie identity than the 2B (movie AUC 0.660 against 0.694). The cast is constant over a movie, so it does not separate scenes.
- CLIP caveat: its center crop breaks the area match (inside the crop the person mask hides 68.3% vs 56.0% for the moved mask), so the poster uses full-frame CLIP.

## Where it fails (MLP DINOv3+CLIP `_fb`, one keyframe, unless noted)

- Hardest negative: the adjacent scene, 0.736 bal against 0.798 for distant scenes and 0.867 for other movies (Qwen 8B 0.729, 0.795, 0.860).
- Same story segment makes adjacent negatives harder still: -0.048 to -0.072 bal for the learned models and the VLM (DINOv3+CLIP -0.052, Qwen 8B -0.068 [-0.091, -0.040]).
- Recall on same-scene pairs falls with shot distance: 0.814 (1 to 2 shots apart) to 0.600 (21+); Qwen 2B 0.802 to 0.607, Qwen 8B 0.811 to 0.614, VLM 2B 0.715 to 0.518.
- Long scenes: recall 0.813 in scenes of 2 to 3 shots, 0.685 at 30+. Movies with long scenes are harder overall (per-movie rho -0.434 test, -0.475 val; Qwen 8B -0.454 and -0.522).
- Poster wording: next scene 0.736 (DINOv3+CLIP) and 0.729 (8B); shot distance, recall 0.814 to 0.600, wide against close-up the hardest framing (0.739); color change, recall 0.965 to 0.516.
- Color change: below histogram similarity 0.3, recall is 0.538 for Qwen 2B, 0.542 for Qwen 8B, 0.516 for DINOv3+CLIP, 0.401 for VLM 2B; above 0.7 it is 0.965.
- Grayscale costs every scorer (retrained DINOv3 -0.016 bal), so color is signal too, not only a lure.
- Shot scale (detector boxes): wide vs. close-up is the lowest cell for every model (DINOv3+CLIP 0.739 against 0.785 for same-scale pairs; Qwen 8B 0.750 against 0.771, and clearly below only wide+wide, wide+medium and medium+medium).
- Near-identical different-scene pairs (color near-duplicates) explain at most 0.01 (0.767 to 0.776 when removed).
- Shared cast and place: on neighbor negatives with a character in common, the VLM (+0.303) and CLIP (+0.269) say "same" much more often, DINOv3 less (+0.117), Qwen 8B in between (+0.159).
- The three examples: (1) wide shot vs. close-up with a color shift, (2) one scene label covering an exterior and an interior, (3) the next scene in the same street with the same car (a person would also say same). VLM 4B, DINOv3, DINOv3+CLIP and Qwen all get all three wrong.

## Labels and human check

- 100 test pairs (50 same, 25 adjacent, 25 distant), two annotators, same two frames the models see, blind to the label.
- Can't tell: A 12, B 18. On the 75 pairs both answered: A 0.747, B 0.813; models 0.707 to 0.760 (Qwen 2B 0.760, DINOv3+CLIP 0.747, Qwen 8B 0.720, VLM 4B 0.733, VLM 2B 0.707); the poster chart shows the 8B. With n = 75 these are a tie (Wilson CIs about +/- 0.1). The check was run with the DINO-era models.
- DINOv3+CLIP is right on 50/54 of the pairs both annotators got right, and agrees with the label on only 1/12 of the pairs where both annotators contradict it: it sides with the people (Qwen 8B too: 1/12, right on 49/54).
- Annotator agreement: kappa 0.757 on the 75 pairs.
- Blind recheck of 50 model errors and 26 correct controls: the rater disagreed with the label on 16/40 errors vs. 2/23 controls (p = 0.009). The rater's scene answer follows their place answer 46/54 times.
- Reading: labels follow story segments; a person judging from two frames uses place. Part of the remaining error is that gap, not the features.

## Retrieval (the photo-grouping use case)

- Whole-movie search: 6,400 query shots on 64 test movies; the other labeled shots of the movie are the candidates (median 1,541).
- MLP DINOv3+CLIP: hit@1 0.760 (top result is a same-scene shot), mAP 0.371. DINOv3 cosine: hit@1 0.754, mAP 0.318. Random: hit@1 0.037, mAP 0.039.
- Training raises mAP over cosine (+0.045) but barely hit@1 (+0.007, a tie): appearance finds one scene mate, not all of them.
- Reference using time (nearest shot index first, not a model): hit@1 0.940, mAP 0.836.
- Qwen 2B is clearly below DINOv3+CLIP here (mAP 0.311), unlike on pairs. Qwen 8B: mAP 0.351, hit@1 0.731 (poster: 73%), above the 2B (+0.040 mAP) but below DINOv3+CLIP (-0.020 mAP, -0.030 hit@1; scene-weighted -0.014 and -0.020): the tie on pairs does not carry to retrieval.
- Blind retrieval review with controls (80 items, tuning-phase model, one rater): "same" on 0.575 of wrong top-1 shots, 0.950 of correct top-1 shots, 0.050 of random far shots. Corrected: about 0.583 of wrong top-1 shots read as the same scene to a person.

## Extra checks (if asked)

- More data helps: +0.005 to +0.007 AUC per doubling of training movies for the DINOv3 models (Qwen 2B +0.007 to +0.010, Qwen 8B +0.0065 and +0.0079), not flattened at 190 movies.
- Resolution: half resolution no change, quarter -0.003 AUC.
- All labeled train shots for fresh pairs: +0.002 to +0.003 AUC, almost nothing (Qwen 8B +0.0029 AUC, +0.0024 [+0.0002, +0.0045] bal).
- Centering on the 8B: +0.007 [+0.004, +0.010] bal, far negatives +0.009, other-movie -0.033, same pattern as the others.
- CLIP full frame vs. crop: CLIP alone gains (+0.022 for `_fb`); inside DINOv3+CLIP the crop no longer matters.
- The MLP is not just cosine plus color: a logistic regression on DINOv3 cosine + histogram reaches 0.715, MLP DINOv3 `_fb` is +0.047 above it (Qwen 8B +0.039). Channel ablation for the 8B: product only loses nothing, difference only 0.010.
- No cross-movie scale problem: per-movie AUC within -0.003 to +0.005 of pooled AUC; per-movie cutoffs do not help.
- Color lure: false "same" errors are more color-similar than correct negatives for every model, but that follows from each score's correlation with color; DINOv3 scores correlate with color at rho 0.279 to 0.339 (Qwen 8B 0.285).

## Limitations

- At most three 240p keyframes per shot; no audio, subtitles or time.
- Labels mix place and story; some pairs are ambiguous even to people (poster: where both annotators contradict the label, DINOv3+CLIP agrees with it on 1 of 12).
- One dataset (MovieNet), 64 test movies; CIs over movies are about +/- 0.01 bal. More movies still help: +0.005 to +0.008 AUC per doubling (poster range over the DINOv3 families and the 8B).
- The MLP settings were tuned with the starting DINO features before DINOv3 replaced it by a fixed val rule.
- The VLM is zero-shot with one prompt; prompt tuning or fine-tuning might help it. Bigger VLMs (8B) not run.
- The Qwen 8B embedding went through every analysis incl. a blind recheck of its errors (rated 2026-12-06: scene answer contradicts the label on 23/42 errors against 2/24 controls, place answer matches the label on 40/69) except the retrieval failure review; its blackouts cover the person mode only.

## Contribution vs. prior work

On the poster this is the footer block: segmentation needs shots in order while this assigns scene membership without order; the same pairs for every scorer, CIs over movies, nothing chosen on test; blackouts put the signal in the background (DINOv3, CLIP, Qwen 8B).

- Scene segmentation work (Rao et al. CVPR 2020, ShotCoL CVPR 2021, Wu et al. CVPR 2022, BaSSL ACCV 2022) predicts boundaries from ordered shot sequences and reports boundary AP. We study unordered pairs, which isolates appearance and fits photo collections.
- Controlled comparison on identical pairs: untrained cues, frozen features + MLP, zero-shot VLMs, with movie-level CIs and paired differences.
- Mechanism with a proper control: area-matched blackout shows background over people, and pixel masks show DINOv3 uses the room's structure.
- Human ceiling and label rechecks quantify how much error is label ambiguity.

## Tough questions, short answers

- **Why not fine-tune the encoder?** Too few movies (190); the MLP already overfits movie style. And the question is what frozen features encode.
- **Why not use time order?** That is scene segmentation; we want an appearance-only score that works for unordered photos. With time, a trivial nearest-shot rule gets hit@1 0.940.
- **Is 0.77 good?** Two people on the same frames scored 0.75 and 0.81; models are within that range on the same 75 pairs.
- **Is the VLM comparison fair?** Same pairs, same frames (three keyframes for both in the hero chart), val-fitted cutoff. It is zero-shot with a fixed prompt, a strong baseline but not tuned; the MLP is trained on 190 movies.
- **Did you pick DINOv3 because it won on test?** No. The replacement rule (val AUC margin 0.005) was written before the run; val decided (0.840 vs 0.817).
- **Did you tune on test?** No. Every cutoff, epoch, fallback, the 4B decision, the encoder and the headline model came from val.
- **Why two headline models?** On val they are 0.002 AUC apart (0.846 and 0.844), inside our 0.005 tie margin, and on test they tie too. One is two small encoders (DINOv3 + CLIP, about 172M parameters), the other one 8B embedding model: the same accuracy from very different features.
- **Why does the histogram beat most cosines?** Same set means same palette and light; cosine in a generic feature space is sensitive to viewpoint and framing. Only DINOv3 cosine (0.695) is above the histogram (0.680).
- **Why is CLIP weakest?** Partly its center crop: full frame raises CLIP alone by +0.022. DINOv3 still leads it by a wide margin.
- **Why is the adjacent scene hard?** Often the same set or location, and the story label changes while the place does not.
- **What does the blackout prove?** Under equal masked area, people pixels carry less scene information than background pixels.
- **Why balanced accuracy?** Slices are not balanced; balanced accuracy keeps chance at 0.50 everywhere.
- **Hardware?** One AMD RX 9070 XT (16 GB) with ROCm; VLM 4B took 68 minutes for all test and val pairs; DINOv3 extraction about 260 images/s.

## Glossary

- AUC: probability a random same-scene pair scores above a random different-scene pair.
- hit@1: share of queries whose top result is from the same scene. mAP: mean average precision over all scene mates.
- Bootstrap over movies: resample whole test movies with replacement, recompute, take the 2.5 and 97.5 percentiles.
- Logit(Yes) - logit(No): the VLM's confidence in "Yes" relative to "No" for the next token.
- Kappa: agreement between two people corrected for chance.
- ViT-B/16: vision transformer, base size, 16 x 16 pixel patches.
