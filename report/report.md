---
title: "Same Scene or Not? What Frozen Image Features Reveal About Shared Settings in Movie Shots"
authors:
  - Vinh Khang Nguyen
  - James Rust
course: CS670, UMass Amherst
date: 2026-12-04
tags: [cs670, report, movienet, scene-matching]
---

# Same Scene or Not? What Frozen Image Features Reveal About Shared Settings in Movie Shots

%% Figures: report/figures, regenerate with scripts/make_figures.py --dino dinov3 (see Reproducibility). Numbers: checked by scripts/check_task12.py %%

**Abstract.** We ask which image features tell us that two shots of a movie come from the same scene, and why. Each shot is a frozen feature vector (DINOv3, DINO, CLIP, Qwen3-VL-Embedding 2B and 8B, or MovieNet place features), and a small order-free MLP predicts whether two shots share a scene. On 33,268 balanced test pairs from 64 held-out MovieNet movies, a color histogram reaches 0.680 balanced accuracy and DINOv3 cosine similarity 0.695. With one keyframe per shot, an MLP trained on fresh pairs each epoch reaches 0.767 (AUC 0.845) on DINOv3 and CLIP features and 0.762 (AUC 0.842) on Qwen3-VL-Embedding-8B features, a tie; the two headline models lead a zero-shot Qwen3-VL-2B judge by 0.028 and 0.023 and Qwen3-VL-4B by 0.020 and 0.015. When every scorer sees three keyframes per shot, they reach 0.779 and 0.775 against 0.756 for the 4B, and an ensemble of the 4B and both reaches 0.793. Replacing DINO with DINOv3 raised every DINO-based pair score by 0.02 to 0.03. The analysis is the main contribution. Errors concentrate on neighboring scenes, scenes of the same story segment, long scenes, distant shots, wide shots paired with close-ups, and above all pairs whose colors differ. Area-matched blackouts show that people carry less same-scene signal than an equal area of background, and for DINOv3 that walls, floors and buildings carry more. A blind human recheck shows that many remaining errors sit where the scene label and the visible place disagree, and two annotators score within noise of the models on the same items.

> [!summary] Completed work and proposed extensions
> **Completed (all numbers in this report):** data audit and pairs on all 318 scene-labeled movies; DINO, DINOv3, CLIP, Qwen3-VL-Embedding (2B, and 8B with in-house int8 weights) and place features; untrained baselines (random, cosine, color histogram, zero-shot Qwen3-VL-2B and 4B); the pair MLP with tuning, fallbacks, a centering ablation and an ensemble; slices; person blackout with area-matched controls and region masks; whole-movie retrieval; three keyframes, lower resolution, CLIP on the full frame, all train shots and a learning curve; analyses of what the MLP uses; a 100-pair human check with two annotators and a blind recheck of 50 errors. The DINO v1 analyses were all rerun with DINOv3.
> **Proposed, not run:** boundary AP from the pair scorer, in-domain pretraining, larger VLM judges and embedding models, and temporal context (Section 6.2).

## 1. Introduction

Two photos of a trip, or a screenshot and the video it came from, often show the same place from a different angle, with different people in view. Deciding whether two images share a setting is therefore harder than near-duplicate detection, and it is the skill that place-level photo grouping needs. Movies give a labeled version of this problem: MovieNet [2] splits 318 movies into scenes, runs of consecutive shots in one place and time.

**Task.** Given two shots from one movie, decide whether they belong to the same scene. Order and time gap do not matter, so a scene that cuts back and forth between two camera angles is a positive at any distance. Each shot is represented by its middle keyframe (three keyframes in Section 4.3). This differs from scene boundary detection [1, 3, 4, 5], which asks where a scene ends along the timeline and can use the neighboring shots as context. We remove that context on purpose, so that every result speaks about what the frames of each shot carry.

**Why it is hard.** The label creates two kinds of hard pairs. Same scene, different look: a close-up and a wide shot of one room, or a reverse angle. Different scene, similar look: an adjacent scene with the same cast and lighting, or a place that returns later. Some scene labels also group shots that no image model can link, such as an opening shot of Earth from space and a credit card over a courtyard (Figure 1, last row).

![Figure 1](figures/fig_examples.png)
*Figure 1. Example scenes (middle keyframes, shot ids). Rows: an easy scene, a close-up and wide shot of one place, a place that returns in a later scene (labeled different), and a scene of visually unrelated shots.*

**Contributions.**
1. A pair benchmark on MovieNet keyframes with negatives tiered by difficulty (neighboring scene, far scene, other movie), split by whole movie, with confidence intervals from resampling movies.
2. A controlled comparison of five frozen feature families, untrained similarity, a color histogram and two zero-shot vision-language models on identical pairs, on one and on three keyframes per shot.
3. Evidence on what the models use: slices (gap, scene length, story segment, color, shot scale, people), person and region blackouts with area-matched controls, channel and grayscale ablations.
4. Evidence on the ceiling: a two-annotator human check and a blind recheck of model errors, which point to label ambiguity as a main limit.

## 2. Related work

**Movie scene segmentation.** Rao et al. [1] introduced MovieScenes and a local-to-global boundary model. MovieNet [2] absorbed it as the 318 scene-labeled movies and reports a boundary AP of 0.465 for its MS-LSTM, with place features alone at 0.442 against 0.210 to 0.227 for audio, character and action. ShotCoL [3], ScN [4] and BaSSL [5] pretrain shot encoders with self-supervision on MovieNet and train boundary heads with context windows, reaching AP 53.4 to 57.40 against 41.26 (ImageNet ResNet-50) and 43.23 (Places) for frozen generic features. These numbers measure boundaries with temporal context and are not comparable with our pair accuracy. We share their data split (190/64/64 movies) and their observation that longer scenes are visually more diverse [4, 5].

**Shot-pair similarity.** Baraldi et al. [6] train a Siamese network on the middle frames of shot pairs and cluster shots into scenes in broadcast documentaries. They evaluate the clustering, not the pair decision, and report no failure analysis. We study the pair decision itself, with frozen features, and ask which cues carry it.

**Frozen representations and VLM judges.** DINO [7] and DINOv3 [15] learn features without labels that capture layout and object boundaries; CLIP [8] follows what captions mention. We use them as frozen encoders, plus Qwen3-VL-Embedding-2B and -8B [9], and ask Qwen3-VL-2B-Instruct and Qwen3-VL-4B-Instruct [9] the pair question zero-shot as baselines that see both images at once.

**People against background.** In action recognition, models lean on the scene: a Places365 ResNet-50 classifies UCF-101 actions at 59.7% from the scene alone [10]. We run the opposite test for scene matching, removing the people, and add a control that removes the same area elsewhere, because black boxes shift the input distribution [14].

**Label ambiguity.** REFRAMED [11] reports, for one movie, that MovieNet boundaries over-segment when neighboring shots show different views of one scene, and BaSSL [5] notes noise in the ground truth. ComicScene154 [12] finds no shared definition of a scene among annotators. We measure this directly for pairs with two annotators and a blind recheck.

## 3. Method

```mermaid
flowchart LR
  A[keyframe, 240P] --> B[frozen encoder: DINOv3 / DINO / CLIP / Qwen-Emb / place]
  B --> C[L2-normalize]
  C --> D["[f(a)·f(b), |f(a)-f(b)|], standardized"]
  D --> E[MLP 256, ReLU, dropout 0.5]
  E --> F["P(same scene)"]
```

**Pair model.** With $\hat f$ the L2-normalized frozen feature of a keyframe, the score is

$$s(a,b) = \sigma\big(\mathrm{MLP}([\hat f(a) \odot \hat f(b),\ |\hat f(a) - \hat f(b)|])\big),$$

which is symmetric in $a$ and $b$ by construction (checked exactly). The product and difference of unit vectors are tiny (about $1/d$ per dimension), and training stalled until we standardized them with train-pair statistics. The MLP has one hidden layer of 256 units, dropout 0.5, and is trained with binary cross-entropy and AdamW (lr $10^{-4}$, weight decay 0.1, batch 256). The epoch is chosen by validation AUC. The concatenated models join the normalized vectors of two families (DINOv3+CLIP, DINO+CLIP). Every family uses the same MLP and hyperparameters.

**Features.** DINOv3 ViT-B/16 [15]: normalized CLS token, 768-d, whole frame resized to 224×224. DINO ViT-B/16 [7]: CLS token, 768-d, same input. CLIP ViT-B/16: projected image embedding, 512-d; its processor resizes the short side to 224 and center-crops, so it sees only the middle 60% of the width (Section 5.5 tests the full frame). Qwen3-VL-Embedding-2B: last-token embedding, 2048-d, bf16, renormalized in fp32. Qwen3-VL-Embedding-8B: the same pooling, 4096-d, with linear weights quantized in-house to int8 in groups of 32 (published quantized checkpoints expand to bf16 on our ROCm stack and save no memory). MovieNet place features: 2048-d, provided for only 98 of the 318 movies because the released archive is truncated.

**Design choices.** We tuned on DINO only, with validation AUC only: 16 configurations (learning rate, dropout, weight decay, width) gave validation AUC 0.8022 to 0.8031, and logistic regression on the same inputs 0.7995. The plain MLP memorized the training movies (train AUC 0.91 to 1.00 by epoch 20, validation flat), and it did not clearly beat the zero-shot VLM. We therefore screened three fallbacks and all their combinations (24 configurations, validation AUC, 2 seeds): (a) noise or dropout on the standardized inputs, (b) fresh training pairs every epoch, drawn with the same rules from the cached train shots, and (c) per-movie centering of the features. Fresh pairs with noise 0.5 raised validation AUC from 0.8031 to 0.8132 and is our final setting (`_fb`, 100 epochs). Centering raised it further to 0.8208, but it subtracts a mean over all shots of each movie, test movies included, so it is transductive and reported only as an ablation (`_fbc`).

**DINOv3.** After the DINO v1 study we added DINOv3 with a rule written before the run: it replaces DINO if its `_fb` validation AUC is higher by more than 0.005. It reached 0.840 against 0.817 for DINO `_fb`, so every analysis built on DINO was rerun with DINOv3, and DINOv3+CLIP replaced DINO+CLIP, with the settings above frozen (no new tuning or fallback screening). The headline model is chosen by validation AUC, a tie within 0.005 going to the simpler model: MLP DINOv3+CLIP `_fb` (0.846) against MLP DINOv3 `_fb` (0.840) and MLP Qwen `_fb` (0.829). Qwen3-VL-Embedding-8B came last, with its own rule (beat the 2B `_fb` by more than 0.005 validation AUC; 0.844 against 0.829). It then tied MLP DINOv3+CLIP `_fb` on validation (0.844 against 0.846), and instead of giving the tie to the simpler model we name both as headline models.

**Baselines.** Random scores; cosine similarity in each feature space and an HSV color histogram (8×4×4 bins, intersection), each thresholded at a cutoff chosen on validation; and the zero-shot VLMs. A VLM sees both frames with the prompt "Do these two movie frames come from the same scene? Answer Yes or No."; its score is the logit of Yes minus the logit of No, averaged over both frame orders (the two orders correlate at 0.845 for the 2B). The 4B uses the same prompt and pairs, with its cutoff fit on 4,000 validation pairs.

**Person boxes and regions.** MovieNet boxes mark only cast members and cover 27% of test pairs on both shots, so we ran a torchvision Faster R-CNN v2 [13] (COCO, score ≥ 0.5) on every keyframe. It recovers 0.922 of the MovieNet boxes and covers 79% of test pairs. The boxes drive the shot-scale slices (largest person box as a share of the frame, cut at terciles of the train pairs) and the blackout ablation. For pixel-level region masks we used SegFormer-B2 trained on ADE20K [16], grouped into person, structure (walls, floors, buildings), nature and objects.

## 4. Experiments

### 4.1 Data and protocol

We use all 318 MovieNet movies with scene labels and the official split (Table 1). A positive pair is two different shots of one scene; each positive comes with a negative that shares its anchor and takes a shot from the adjacent scene (`neighbor`) or a non-adjacent scene of the same movie (`far`), so the anchor is identical in both classes and chance is 50%. We cap 4 positives per scene and 300 groups per movie, drop near-black keyframes (3.77% of shots), and sample once with seed 0. Other-movie negatives are a reference set only, never used in training or the main score. 28.5% of scenes have a single shot and give no positive.

*Table 1. Data per split.*

| split | movies | movies with MovieNet boxes | scenes | main pairs | neighbor neg. | far neg. |
|---|---|---|---|---|---|---|
| train | 190 | 146 | 25170 | 97958 | 24501 | 24478 |
| val | 64 | 51 | 8954 | 33452 | 8307 | 8419 |
| test | 64 | 50 | 8157 | 33268 | 8308 | 8326 |

**Metrics.** Balanced accuracy at a cutoff that maximizes balanced accuracy on validation pairs, and ROC-AUC. Each learned family is scored as the mean logit of 5 seeds (seed standard deviation 0.0003 to 0.0006 AUC). 95% intervals come from resampling the 64 test movies 1,000 times, and models are compared by paired differences on identical pairs. No model, cutoff, bin or fallback was chosen on test numbers. One disclosure: the decision to try fallbacks was first read on test; on the 4,443 validation pairs scored by the VLM the same decision follows (DINO+CLIP AUC +0.008 [-0.002, +0.018] against the VLM).

### 4.2 Main results (one keyframe per shot)

*Table 2. Test results, 64 movies, 33,268 pairs, middle keyframe only. Balanced accuracy (95% CI for single entries), AUC, and balanced accuracy per negative tier (`_fb` for the MLPs). DINO and DINO+CLIP are the first study, kept for reference. Place features cover 98 movies and are scored on their own 8,538 pairs. The ensemble is a logistic regression on the VLM 4B, MLP Qwen 8B `_fb` and MLP DINOv3+CLIP `_fb` scores, fit on validation. Bold: the two headline models.*

| model | bal. acc. | AUC | neighbor | far |
|---|---|---|---|---|
| random | 0.499 | 0.499 | | |
| color histogram | 0.680 [0.670, 0.689] | 0.742 | 0.657 | 0.703 |
| DINO cosine | 0.673 [0.665, 0.681] | 0.733 | 0.659 | 0.687 |
| DINOv3 cosine | 0.695 [0.687, 0.703] | 0.759 | 0.676 | 0.715 |
| zero-shot Qwen3-VL-2B | 0.739 [0.730, 0.748] | 0.816 | 0.710 | 0.768 |
| zero-shot Qwen3-VL-4B | 0.747 [0.737, 0.756] | 0.832 | 0.719 | 0.774 |
| MLP CLIP, plain / `_fb` | 0.685 / 0.700 | 0.757 / 0.773 | 0.676 | 0.723 |
| MLP place, plain / `_fb` | 0.703 / 0.704 | 0.775 / 0.779 | 0.674 | 0.735 |
| MLP DINO, plain / `_fb` | 0.727 / 0.737 | 0.803 / 0.815 | 0.710 | 0.763 |
| MLP DINO+CLIP, plain / `_fb` | 0.735 / 0.746 | 0.813 / 0.826 | 0.717 | 0.775 |
| MLP Qwen-Emb. 2B, plain / `_fb` | 0.734 / 0.751 | 0.812 / 0.828 | 0.724 | 0.779 |
| MLP DINOv3, plain / `_fb` | 0.750 / 0.763 | 0.828 / 0.840 | 0.734 | 0.791 |
| **MLP Qwen-Emb. 8B, plain / `_fb`** | 0.754 / **0.762 [0.751, 0.771]** | 0.834 / **0.842** | 0.729 | 0.795 |
| **MLP DINOv3+CLIP, plain / `_fb`** | 0.752 / **0.767 [0.757, 0.776]** | 0.833 / **0.845** | 0.736 | 0.798 |
| ensemble VLM 4B + Qwen 8B + DINOv3+CLIP | 0.783 | 0.862 | 0.749 | 0.817 |

**Similarity alone is a low bar, and color sets it.** Untrained, the color histogram (0.680) matches or beats cosine similarity in DINO (0.673), CLIP (0.645) and Qwen (0.670) space. DINOv3 cosine (0.695) is the only similarity above it. A learned model has to clear about 0.68 to 0.70 to show it uses more than palette, lighting and one generic similarity.

**A newer encoder of the same size helps everywhere.** On identical pairs DINOv3 beats DINO by +0.022 [+0.017, +0.027] in cosine, +0.026 [+0.021, +0.031] as `_fb` MLP and +0.021 [+0.016, +0.025] when concatenated with CLIP, on neighbor (+0.017 to +0.024) and far (+0.022 to +0.029) negatives alike.

**Learned models beat the zero-shot VLMs.** Even the plain DINOv3 MLP is ahead of the 2B VLM (+0.011 [+0.004, +0.017]), which no plain DINO v1 model was. With fresh pairs and noise the margin grows: MLP DINOv3+CLIP `_fb` is +0.028 [+0.021, +0.034] ahead of the 2B (AUC +0.029) and +0.020 [+0.014, +0.026] ahead of the 4B (AUC +0.013); MLP DINOv3 `_fb` +0.024 and +0.016. MLP Qwen `_fb` passes the 2B (+0.013 [+0.007, +0.019]) and ties the 4B (+0.005 [-0.002, +0.011]). The 8B embedding beats the 2B one by +0.011 [+0.006, +0.015] and leads the 2B VLM by +0.023 [+0.017, +0.029] and the 4B by +0.015 [+0.009, +0.022] (AUC +0.011 [+0.006, +0.015]). The two headline models tie: MLP DINOv3+CLIP `_fb` minus MLP Qwen 8B `_fb` is +0.005 [-0.000, +0.010] (AUC +0.003 [-0.001, +0.006]). The fallbacks add +0.013 [+0.010, +0.016] (DINOv3) and +0.015 [+0.011, +0.018] (DINOv3+CLIP), against +0.010 (DINO) to +0.017 (Qwen) in the first study.

**Features.** CLIP is 0.063 below DINOv3 and adds only +0.004 [+0.001, +0.007] when concatenated with it. Place features, built for places, lose to DINOv3 even at equal data: a DINOv3 `_fb` trained on the same 60 training movies leads place `_fb` by +0.032 [+0.020, +0.043] (plain +0.021 [+0.011, +0.032]); DINO v1 had only tied with them (+0.012 [-0.001, +0.027]).

**Ensemble.** The VLM and the MLPs fail on partly different pairs (both are wrong on 0.424 of the pairs that either gets wrong for the 4B and MLP DINOv3+CLIP `_fb`, 0.449 for the 4B and MLP Qwen 8B `_fb`), so a logistic combiner fit on validation helps: 0.783, +0.016 [+0.012, +0.020] over MLP DINOv3+CLIP `_fb`, +0.021 [+0.017, +0.024] over MLP Qwen 8B `_fb` and +0.036 [+0.031, +0.042] over the 4B. With the 2B embedding in its place the ensemble is 0.002 lower (balanced accuracy -0.002 [-0.005, -0.000], AUC -0.002 [-0.003, -0.001]).

**Centering (transductive ablation).** Per-movie centering changes the DINOv3 models by +0.003 overall, inside the noise; it helps on far negatives (+0.006 [+0.002, +0.011] for DINOv3) and costs other-movie accuracy (-0.037 and -0.044). It removes a movie-wide style, which helps within a movie and hurts across movies, as in the first study (other-movie -0.027 to -0.052).

![Figure 2](figures/fig_tier.png)
*Figure 2. Balanced accuracy by negative tier (test, `_fb` models, middle keyframe, 95% CIs from resampling movies). The VLM was not scored on other-movie pairs.*

### 4.3 Three keyframes per shot

MovieNet gives three keyframes per shot. A fair comparison with a VLM needs both sides to see the same frames, so every headline scorer was rerun on all three: the feature models average the three normalized features of a shot, the VLM 4B and the histogram average their scores over the three same-index keyframe pairs. The rules (cutoff, headline model) are unchanged.

*Table 3. Test results with three keyframes per shot, 64 movies, 33,268 pairs. Last column: paired difference against the VLM 4B on three keyframes.*

| scorer | bal. acc. | AUC | minus VLM 4B, bal. acc. |
|---|---|---|---|
| color histogram | 0.688 | 0.755 | -0.068 [-0.077, -0.060] |
| DINOv3 cosine | 0.703 | 0.770 | -0.053 [-0.060, -0.046] |
| MLP CLIP full frame `_fb` | 0.737 | 0.817 | -0.020 [-0.026, -0.013] |
| zero-shot Qwen3-VL-4B | 0.756 [0.746, 0.765] | 0.840 | |
| MLP Qwen-Emb. 2B `_fb` | 0.762 | 0.841 | +0.006 [+0.000, +0.013] |
| MLP DINOv3 `_fb` | 0.771 | 0.851 | +0.015 [+0.010, +0.021] |
| **MLP Qwen-Emb. 8B `_fb`** | **0.775 [0.765, 0.784]** | **0.855** | **+0.019 [+0.013, +0.025]** |
| **MLP DINOv3+CLIP `_fb`** | **0.779 [0.770, 0.787]** | **0.856** | **+0.023 [+0.017, +0.029]** |
| ensemble VLM 4B + Qwen 8B + DINOv3+CLIP | 0.793 | 0.872 | +0.036 [+0.031, +0.042] |

Three keyframes help every scorer by about the same amount, +0.008 to +0.015 balanced accuracy (VLM 4B +0.010, MLP DINOv3+CLIP `_fb` +0.012, MLP Qwen 8B `_fb` +0.013 [+0.010, +0.015]), so the ranking is the same as on one keyframe. MLP DINOv3+CLIP `_fb` beats the 4B by +0.023 in balanced accuracy and +0.016 [+0.011, +0.021] in AUC; MLP Qwen 8B `_fb` beats it by +0.019 and +0.014 [+0.009, +0.018] in AUC and ties MLP DINOv3+CLIP `_fb` (+0.004 [+0.000, +0.008] for DINOv3+CLIP, under the 0.005 tie margin; AUC +0.002 [-0.001, +0.005]); MLP Qwen 2B `_fb` ties the 4B in AUC (+0.001 [-0.004, +0.006]). With DINO v1 in place of DINOv3 the best MLP had only tied the 4B on three keyframes. On validation the order is the same (AUC: ensemble 0.864, DINOv3+CLIP `_fb` 0.857, Qwen 8B `_fb` 0.855, VLM 4B 0.835). The rest of the analysis uses the middle keyframe, where every condition was run.

### 4.4 Retrieval

The use case is closer to retrieval: given an anchor, rank every other labeled shot of its movie (median pool 1,541 shots). On 6,400 anchors from the 64 test movies (Table 4), the learned models raise mAP over cosine similarity (DINOv3 +0.045 [+0.040, +0.049]) but barely move hit@1 (+0.007 [-0.002, +0.015]). MLP Qwen 2B, close to the top on pairs, is clearly below DINOv3+CLIP here (mAP -0.060 [-0.067, -0.053], hit@1 -0.071 [-0.083, -0.058]). DINOv3 raises mAP over DINO v1 by +0.033 to +0.045 on the same anchors. The 8B embedding was not run on the retrieval pool. A temporal reference that ranks shots by distance in the movie (not a model) reaches 0.836 mAP: scenes are contiguous, and frozen appearance features recover only part of that structure.

*Table 4. Retrieval on the 64 test movies (shot-weighted; CIs in `results/task14/v3/retrieval_v3.md`).*

| method | mAP | hit@1 |
|---|---|---|
| random | 0.039 | 0.037 |
| DINOv3 cosine | 0.318 | 0.754 |
| MLP CLIP `_fb` | 0.244 | 0.655 |
| MLP Qwen 2B `_fb` | 0.311 | 0.690 |
| MLP DINOv3 `_fb` | 0.363 | 0.761 |
| MLP DINOv3+CLIP `_fb` | 0.371 | 0.760 |
| temporal reference | 0.836 | 0.940 |

## 5. Analysis

### 5.1 Where the models fail

In this section MLP Qwen is the 2B embedding: the 8B came last and was run on the main pairs and three keyframes only. Figure 3 breaks the test pairs down (middle keyframe, `_fb` models). Every statement below holds for every learned model unless noted. Cell intervals have half-widths of about 0.01 to 0.03, so smaller differences are inside the noise.

- **Neighbor scenes are the hardest negatives** (Figure 2): MLP DINOv3+CLIP 0.736 on neighbor, 0.798 on far, 0.867 on other-movie negatives. Neighbors from the same MovieNet story segment are harder still: against different-story neighbors they cost the learned models and the VLM 0.048 to 0.072 balanced accuracy (MLP DINOv3 -0.048 [-0.078, -0.015], MLP Qwen -0.072), since they share cast, place or time with the anchor's scene.
- **Distance and scene length.** Recall of positives falls from 0.814 at a gap of 1 to 2 shots to 0.600 at 21 or more (MLP DINOv3+CLIP; MLP Qwen 0.802 to 0.607, VLM 0.715 to 0.518), and from 0.813 in scenes of 2 to 3 shots to 0.685 in scenes of 30 or more. Movies with longer scenes are harder overall (Spearman rho of per-movie accuracy with mean scene length -0.434 on test and -0.475 on validation for MLP DINOv3+CLIP `_fb`), and movies whose shots mostly show people are easier (+0.326 and +0.351); color diversity and saturation show no relation.
- **Color is the strongest single factor.** When the two frames of a positive differ in color (histogram similarity below 0.3), recall is 0.538 for MLP Qwen, 0.516 for MLP DINOv3+CLIP, 0.478 for MLP DINOv3 and 0.401 for the VLM; above 0.7 it is 0.903 (CLIP) to 0.965 (DINOv3+CLIP) on the full test set. DINOv3 narrowed this gap: MLP DINO reached only 0.392 below 0.3. Color is also signal, not only a lure: on grayscale frames every scorer loses, a retrained DINOv3 `_fb` by 0.016 [0.012, 0.019] (DINO 0.025), and the losses sit where the colors of the two frames already differ.
- **Look-alike negatives explain little.** Removing different-scene pairs flagged as near-identical by color (880 test negatives at a cutoff of 0.60, swept from 0.60 to 0.95) raises MLP DINOv3+CLIP from 0.767 to 0.776, and every learned model and the VLM by 0.007 to 0.010 (the histogram gains more, since the flag is its own feature).
- **Change of view.** With detector boxes, a wide shot paired with a close-up is the lowest shot-scale cell for every model: MLP DINOv3 0.737, CLIP 0.671, DINOv3+CLIP 0.739, Qwen 0.736, VLM 0.730, against 0.784, 0.713, 0.785, 0.760 and 0.756 when both shots have the same scale. Paired by movie it is below every other cell for the two DINOv3 models (-0.034 to -0.060); for CLIP, Qwen and the VLM it ties the close-up cells, so their difficulty is close-ups in general. Pairs with three or more people in both shots are easier than single-person pairs for every model (+0.028 to +0.050).
- **Shared cast and place type.** On neighbor negatives with a character in common, the VLM (+0.303 [+0.264, +0.346]) and MLP CLIP `_fb` (+0.269) say "same" far more often than on pairs with different named people, MLP DINOv3 `_fb` about half as much (+0.117), even inside color bins. A shared `place_tag` raises false "same" for the DINOv3, CLIP and Qwen models and the VLM (MLP DINOv3 `_fb` +0.231, VLM +0.191, 25 tagged test movies).

![Figure 3](figures/fig_slices.png)
*Figure 3. Recall of same-scene pairs by shot gap, scene length and color similarity, and balanced accuracy by shot-scale pair (detector boxes), test, 95% CIs.*

### 5.2 People or background?

We black out the detected people (55.9% of the frame on average where a person is found) and, as control, the same mask moved by a random wrap-around offset, which keeps the area exactly. A first control with random boxes of the same sizes covered only 51.0% because the boxes overlapped; it cost the same as removing people, which looked like "no person effect" but was a weaker intervention. Two more modes remove only the largest person, or keep only the people and black out the rest.

Applied to the original models, every blackout costs 0.033 to 0.122 balanced accuracy (Figure 4, left), largely because black boxes are out of distribution. Retraining on altered frames is the cleaner test (Figure 4, right). A retrained DINOv3 `_fb` loses 0.039 when people are removed and 0.044 when the moved mask is removed; in AUC, removing people costs 0.008 [0.004, 0.012] less than the control for DINOv3 `_fb`, 0.007 [0.003, 0.012] less for DINOv3+CLIP `_fb` and 0.011 [0.006, 0.015] less for Qwen `_fb`. **The people carry less same-scene signal than an equal area elsewhere, so the background carries more.** The effect is about half the size it had for DINO (0.022 [0.017, 0.027]) and DINO+CLIP (0.018 [0.013, 0.022]). CLIP is not a clean test: its center crop breaks the area match (inside the crop the person mask hides 68.3% of what CLIP sees against 56.0% for the moved mask).

Pixel masks from SegFormer separate the background further. Retrained, removing structure (walls, floors, buildings) costs DINOv3 `_fb` more than removing an equal area elsewhere (-0.010 [-0.015, -0.005]; DINOv3+CLIP with full-frame CLIP -0.006 [-0.010, -0.001]), while people are now an average region (-0.004 [-0.009, +0.000]). DINO (+0.008 [+0.002, +0.014]) and full-frame CLIP (+0.017 [+0.012, +0.023]) still find people less informative than an equal area. So the encoder decides where the signal sits: older features read "not the people", DINOv3 reads the room itself. People do matter for telling movies apart: blacking them out lowers the movie AUC (far against other-movie pairs) more than the moved mask for CLIP, Qwen and DINOv3+CLIP (-0.010 to -0.026), not for DINOv3 alone, so the cast is movie identity, not scene evidence.

![Figure 4](figures/fig_blackout.png)
*Figure 4. Change in test balanced accuracy when regions are blacked out, `_fb` models. Solid bars: people (all, largest, or only people kept); faded bars: the same mask moved elsewhere. Left: original models; right: retrained on altered frames. Qwen was run for the person mode only.*

### 5.3 What the MLP learns

- **Not a reweighting of cosine and color.** A logistic regression on DINOv3 cosine and the histogram score reaches 0.715; MLP DINOv3 `_fb` is +0.047 [+0.040, +0.055] above it and MLP DINOv3+CLIP `_fb` +0.051 [+0.044, +0.058] above the regression on both cosines and the histogram. Only CLIP ties its regression (+0.002 [-0.006, +0.011]).
- **Mostly the product channel.** With only $\hat f(a) \odot \hat f(b)$ as input MLP DINOv3 `_fb` loses 0.009 balanced accuracy, with only the difference 0.025. The MLP learns which feature dimensions must agree, which an equally weighted cosine cannot express.
- **No cross-movie scale problem.** Mean per-movie AUC is within -0.003 to +0.005 of pooled AUC for every model, and a per-movie cutoff does not help. Movies differ in difficulty, not in score scale.
- **Inputs.** Halving the 240P resolution changes nothing and a quarter costs 0.003 AUC; drawing fresh pairs from all labeled train shots instead of the pair-file shots adds 0.002 to 0.003 AUC; each doubling of the training movies adds 0.005 to 0.007 AUC for the DINOv3 models and 0.007 to 0.010 for Qwen, with no sign of flattening at 190 movies. CLIP alone gains from the full frame (+0.022 [+0.018, +0.026] for `_fb`), but next to DINOv3 the crop no longer matters (+0.002 AUC).

### 5.4 Labels and the ceiling

**Human check.** Two annotators labeled the same 100 test pairs (50 positive, 25 neighbor, 25 far) from the two frames alone, with a "can't tell" option. They answered "can't tell" on 0.120 and 0.180 of the items and reached 0.750 and 0.793 on the items they answered. On the 75 items both answered, the annotators score 0.747 and 0.813, MLP Qwen `_fb` 0.760, DINO+CLIP `_fb` 0.747 and the VLM 0.707; with 75 items the interval is about ±0.10, so models and people tie. MLP DINOv3+CLIP `_fb` is right on 50/54 of the items both annotators got right and agrees with the label on only 1/12 of the items where both annotators contradict it: the model sides with the people. Annotator agreement is kappa 0.757, and both are weakest on same-scene pairs (0.689 and 0.721).

**Blind error recheck.** One rater saw 50 random errors of MLP Qwen `_fb` mixed with 26 correct controls, without the label or the model's answer, and gave a scene answer and a place answer for each (Figure 5). The rater's scene answer contradicted the label on 16/40 answered errors against 2/23 controls (Fisher p = 0.009), almost all on missed positives (12/18): many pairs the label calls the same scene look like different places to a person. Close-ups without visible place were not over-represented (9/50 errors, 4/26 controls), which revises our own first by-eye pass, done with the labels visible, that had put close-ups first. The rater's scene answer followed the place answer on 46/54 items, and the place answer matched the label on 47/63, so the errors sit where the scene label and the visible place come apart. Retrieval failures tell the same story: of 40 wrong top-1 shots, one annotator called 19 the same scene, 11 different and 10 unsure.

![Figure 5](figures/fig_errors.png)
*Figure 5. Left: categories of 50 errors of MLP Qwen `_fb` derived from the blind recheck. Right: share of errors and correct controls where the rater's scene answer contradicts the label, and where no place is in view (95% Wilson intervals).*

**Color as a lure.** Every model's false-same errors are more color-similar than its correct negatives, but that follows from the correlation of each score with color. DINOv3 scores (cosine and MLPs) track color less than DINO scores (Spearman rho 0.279 to 0.339 against 0.333 to 0.410), in line with the grayscale result, and the histogram baseline still rejects 0.439 to 0.531 of each model's neighbor false-same errors.

### 5.5 Limitations

At most three keyframes at 240P per shot, and no temporal context. Frozen features with a small head; in-domain self-supervised pretraining [3, 5] was not tried. Pairs were sampled once (seed 0) and only shots in the pair file have features, so fresh pairs recombine those shots (all train shots were tried, Section 5.3). Place features cover 98 movies. CLIP sees a center crop except where stated. The DINOv3 choice was made after the DINO study, by a validation rule fixed before its run. The human samples are small (100 pairs, two annotators; 76-item recheck with one rater), and the human check and recheck used the DINO-era models. Many slice contrasts are read without correction for multiple comparisons; we treat only effects with intervals clear of zero as findings. The 8B embedding was evaluated on pairs and three keyframes only, not on slices, blackouts, retrieval or the analyses of Section 5. The VLMs are 2B and 4B models with one prompt, with cutoffs fit on 4,443 and 4,000 validation pairs. The target is MovieNet's scene segment, not physical place, and Section 5.4 shows the two differ.

## 6. Conclusion

### 6.1 Findings

1. Same-scene detection from shot keyframes is far from solved: the two headline models, MLPs on DINOv3+CLIP and on Qwen3-VL-Embedding-8B, reach 0.767 and 0.762 balanced accuracy (AUC 0.845 and 0.842) on one keyframe and 0.779 and 0.775 on three, and a color histogram already reaches 0.680.
2. A small MLP on frozen features clearly beats similarity in its own feature space and beats zero-shot VLMs that see the same frames: MLP DINOv3+CLIP `_fb` leads Qwen3-VL-4B by 0.020 on one keyframe and 0.023 on three, MLP Qwen 8B `_fb` by 0.015 and 0.019. The encoder matters as much as the head: DINOv3 adds 0.02 to 0.03 over DINO at every level, and place features lose to it at equal data.
3. The models fail on adjacent scenes of the same story, distant and long-scene positives, wide against close-up pairs and, most of all, on positives whose colors differ.
4. With area-matched controls, people carry less same-scene signal than an equal area of background; for DINOv3, structure (walls, floors, buildings) carries more than an average region.
5. People score within noise of the models from two frames, and many remaining errors are pairs where the scene label and the visible place disagree. Label ambiguity, not only the features, limits this task.

### 6.2 Proposed extensions (not run)

- **Labels:** boundary AP from the pair scorer as a reference row next to the boundary literature, and a relabeling by physical place to separate the two targets.
- **Models:** in-domain self-supervised pretraining of the encoder, larger zero-shot judges (Qwen3-VL-8B), the 8B embedding in the slice, blackout and retrieval analyses, and prompts that ask about the place rather than the scene.
- **Context:** neighboring shots or the story segment as extra input, which our setup removes on purpose.

## Reproducibility

All code is in `scripts/` and takes paths as arguments; seeds are fixed. Environment: Python 3.12, PyTorch 2.11 (ROCm build) on one AMD RX 9070 XT, transformers with SDPA attention, Qwen models in bf16. Order of runs: `build_pairs.py` and `check_pairs.py` (pairs, split checks), `pair_hist.py`, `extract_features.py` (DINO 313 images/s, CLIP 318, Qwen 52.6, DINOv3 about 260, Qwen 8B int8 about 20), `baselines.py` and `vlm_baseline.py` (2B 14.3 pairs/s, 4B 9.1), `train_pair_mlp.py` (about 0.6 s per epoch), `evaluate.py` (cutoffs, bootstrap, slices, paired differences), `detect_people.py` and `run_task8b.sh` (blackout), `run_task9.sh` (retrieval), `score_human_check.py` and `score_recheck.py`, `run_task11.sh` and `run_task13.sh` (follow-ups), `run_task14.sh` and `run_task14b.sh` (three keyframes, VLM 4B, DINOv3 reruns; `v3_shadow.py` reruns the task 13 scripts unchanged on DINOv3 inputs), `run_qwen8b.sh` and `run_task15.sh` (Qwen3-VL-Embedding-8B: own int8 weights in `int8_qwen.py`, val rule, test, three keyframes, ensemble), then `task14_report.py`, `make_figures.py --dino dinov3 --qwen8b results/qwen8b/eval_test_ref8b.csv` and `proposal_numbers.py`. `selfcheck.py` recomputes the headline cells with scikit-learn from the prediction files, and `check_task12.py` checks that every number in this report appears in a generated results file. Per-pair predictions are archived as a release (`scripts/pack_preds.sh`). Frames and features are not redistributed (MovieNet license).

## References

[1] A. Rao, L. Xu, Y. Xiong, G. Xu, Q. Huang, B. Zhou, D. Lin. A Local-to-Global Approach to Multi-modal Movie Scene Segmentation. CVPR 2020.
[2] Q. Huang, Y. Xiong, A. Rao, J. Wang, D. Lin. MovieNet: A Holistic Dataset for Movie Understanding. ECCV 2020.
[3] S. Chen, X. Nie, D. Fan, D. Zhang, V. Bhat, R. Hamid. Shot Contrastive Self-Supervised Learning for Scene Boundary Detection. CVPR 2021.
[4] H. Wu, K. Chen, Y. Luo, R. Qiao, B. Ren, H. Liu, W. Xie, L. Shen. Scene Consistency Representation Learning for Video Scene Segmentation. CVPR 2022.
[5] J. Mun, M. Shin, G. Han, S. Lee, S. Ha, J. Lee, E.-S. Kim. Boundary-aware Self-supervised Learning for Video Scene Segmentation (BaSSL). ACCV 2022, arXiv:2201.05277.
[6] L. Baraldi, C. Grana, R. Cucchiara. A Deep Siamese Network for Scene Detection in Broadcast Videos. ACM Multimedia 2015.
[7] M. Caron, H. Touvron, I. Misra, H. Jégou, J. Mairal, P. Bojanowski, A. Joulin. Emerging Properties in Self-Supervised Vision Transformers. ICCV 2021.
[8] A. Radford et al. Learning Transferable Visual Models From Natural Language Supervision. ICML 2021.
[9] Qwen Team, Alibaba. Qwen3-VL-2B-Instruct, Qwen3-VL-4B-Instruct, Qwen3-VL-Embedding-2B and Qwen3-VL-Embedding-8B. Model releases on Hugging Face (Qwen/Qwen3-VL-2B-Instruct, Qwen/Qwen3-VL-4B-Instruct, Qwen/Qwen3-VL-Embedding-2B, Qwen/Qwen3-VL-Embedding-8B), 2025.
[10] J. Choi, C. Gao, J. C. E. Messou, J.-B. Huang. Why Can't I Dance in the Mall? Learning to Mitigate Scene Bias in Action Recognition. NeurIPS 2019, arXiv:1912.05534.
[11] I. Sterner, M. Lapata, A. Lascarides, F. Keller. REFRAMED: Towards Realistic Audio Description Generation for Movies. COLM 2026, arXiv:2608.09765.
[12] S. Paval, I. P. Yamshchikov, P. Meißner. ComicScene154: A Scene Dataset for Comic Analysis. EMNLP 2025, arXiv:2508.16190.
[13] S. Ren, K. He, R. Girshick, J. Sun. Faster R-CNN: Towards Real-Time Object Detection with Region Proposal Networks. NeurIPS 2015.
[14] M. Kobayashi, N. Ding, T. Tamaki. Disentangling Static and Dynamic Information for Reducing Static Bias in Action Recognition. ICCV 2025 Workshops, arXiv:2509.23009.
[15] O. Siméoni et al. DINOv3. arXiv:2508.10104, 2025. Checkpoint facebook/dinov3-vitb16-pretrain-lvd1689m.
[16] E. Xie, W. Wang, Z. Yu, A. Anandkumar, J. M. Alvarez, P. Luo. SegFormer: Simple and Efficient Design for Semantic Segmentation with Transformers. NeurIPS 2021.

%% References checked 2026-12-02: authors of [3], [4], [5], [11], [12], [14] verified against arXiv/CVF pages. [9] has no paper, the model cards are cited. [15] and [16] added 2026-12-04, verify [15] against arXiv before submission. %%
