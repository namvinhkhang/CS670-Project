---
title: "Same Scene or Not? What Frozen Image Features Reveal About Shared Settings in Movie Shots"
authors:
  - Vinh Khang Nguyen
  - James Rust
course: CS670, UMass Amherst
date: 2026-12-02
tags: [cs670, report, movienet, scene-matching]
---

# Same Scene or Not? What Frozen Image Features Reveal About Shared Settings in Movie Shots

%% Add teammates to the author list. Figures: report/figures, regenerate with scripts/make_figures.py. Numbers: checked by scripts/check_task12.py %%

**Abstract.** We ask which image features tell us that two shots of a movie come from the same scene, and why. Each shot is one frozen feature vector (DINO, CLIP, Qwen3-VL-Embedding, or MovieNet place features), and a small order-free MLP predicts whether two shots share a scene. On 33,268 balanced test pairs from 64 held-out MovieNet movies, plain cosine similarity reaches 0.673 balanced accuracy and a color histogram 0.680. The learned models reach 0.737 (DINO) to 0.751 (Qwen embedding) once they see fresh training pairs every epoch, and the two best pass a zero-shot Qwen3-VL-2B judge (0.739) by a small margin, clear in AUC for both. The analysis is the main contribution. Errors concentrate on neighboring scenes, long scenes, distant shots, wide shots paired with close-ups, and above all on pairs whose colors differ. A person blackout with an area-matched control shows that the background carries more same-scene signal than the people. A blind human recheck shows that a large share of the remaining errors sit where the scene label and the visible place disagree, and two annotators score within noise of the models on the same items.

> [!summary] Completed work and proposed extensions
> **Completed (all numbers in this report):** data audit and pair construction on all 318 scene-labeled movies; DINO, CLIP, Qwen3-VL-Embedding and place features; untrained baselines (random, cosine, color histogram, zero-shot VLM); the pair MLP with tuning, fallbacks and a centering ablation; slice analysis; person blackout with area-matched controls; whole-movie retrieval; a 100-pair human check with two annotators; a blind recheck of 50 errors.
> **Proposed, not run:** lower-resolution and 3-keyframe reruns, CLIP on the full frame, extraction of all train shots, a learning curve, and the further analyses listed in Section 6.2. Nothing from these appears in the results.

## 1. Introduction

Two photos of a trip, or a screenshot and the video it came from, often show the same place from a different angle, with different people in view. Deciding whether two images share a setting is therefore harder than near-duplicate detection, and it is the skill that place-level photo grouping needs. Movies give a labeled version of this problem: MovieNet [2] splits 318 movies into scenes, runs of consecutive shots in one place and time.

**Task.** Given two shots from one movie, decide whether they belong to the same scene. Order and time gap do not matter, so a scene that cuts back and forth between two camera angles is a positive at any distance. Each shot is represented by its middle keyframe. This differs from scene boundary detection [1, 3, 4, 5], which asks where a scene ends along the timeline and can use the neighboring shots as context. We remove that context on purpose, so that every result speaks about what one frame of each shot carries.

**Why it is hard.** The label creates two kinds of hard pairs. Same scene, different look: a close-up and a wide shot of one room, or a reverse angle. Different scene, similar look: an adjacent scene with the same cast and lighting, or a place that returns later. Some scene labels also group shots that no image model can link, such as an opening shot of Earth from space and a credit card over a courtyard (Figure 1, last row).

![Figure 1](figures/fig_examples.png)
*Figure 1. Example scenes (middle keyframes, shot ids). Rows: an easy scene, a close-up and wide shot of one place, a place that returns in a later scene (labeled different), and a scene of visually unrelated shots.*

**Contributions.**
1. A pair benchmark on MovieNet keyframes with negatives tiered by difficulty (neighboring scene, far scene, other movie), split by whole movie, with confidence intervals from resampling movies.
2. A controlled comparison of four frozen feature families, untrained similarity, a color histogram and a zero-shot vision-language model on identical pairs.
3. Evidence on what the models use: a slice analysis (gap, scene length, color, shot scale, people) and a person blackout with an area-matched control.
4. Evidence on the ceiling: a two-annotator human check and a blind recheck of model errors, which point to label ambiguity as a main limit.

## 2. Related work

**Movie scene segmentation.** Rao et al. [1] introduced MovieScenes and a local-to-global boundary model. MovieNet [2] absorbed it as the 318 scene-labeled movies and reports a boundary AP of 0.465 for its MS-LSTM, with place features alone at 0.442 against 0.210 to 0.227 for audio, character and action. ShotCoL [3], ScN [4] and BaSSL [5] pretrain shot encoders with self-supervision on MovieNet and train boundary heads with context windows, reaching AP 53.4 to 57.40 against 41.26 (ImageNet ResNet-50) and 43.23 (Places) for frozen generic features. These numbers measure boundaries with temporal context and are not comparable with our pair accuracy. We share their data split (190/64/64 movies) and their observation that longer scenes are visually more diverse [4, 5].

**Shot-pair similarity.** Baraldi et al. [6] train a Siamese network on the middle frames of shot pairs and cluster shots into scenes in broadcast documentaries. They evaluate the clustering, not the pair decision, and report no failure analysis. We study the pair decision itself, with frozen features, and ask which cues carry it.

**Frozen representations and VLM judges.** DINO [7] features capture layout and object boundaries without labels; CLIP [8] follows what captions mention. We use both as frozen encoders, plus Qwen3-VL-Embedding-2B [9], and ask Qwen3-VL-2B-Instruct [9] the pair question zero-shot as a baseline that sees both images at once.

**People against background.** In action recognition, models lean on the scene: a Places365 ResNet-50 classifies UCF-101 actions at 59.7% from the scene alone [10]. We run the opposite test for scene matching, removing the people, and add a control that removes the same area elsewhere, because black boxes shift the input distribution [14].

**Label ambiguity.** REFRAMED [11] reports, for one movie, that MovieNet boundaries over-segment when neighboring shots show different views of one scene, and BaSSL [5] notes noise in the ground truth. ComicScene154 [12] finds no shared definition of a scene among annotators. We measure this directly for pairs with two annotators and a blind recheck.

## 3. Method

```mermaid
flowchart LR
  A[middle keyframe, 240P] --> B[frozen encoder: DINO / CLIP / Qwen-Emb / place]
  B --> C[L2-normalize]
  C --> D["[f(a)·f(b), |f(a)-f(b)|], standardized"]
  D --> E[MLP 256, ReLU, dropout 0.5]
  E --> F["P(same scene)"]
```

**Pair model.** With $\hat f$ the L2-normalized frozen feature of a keyframe, the score is

$$s(a,b) = \sigma\big(\mathrm{MLP}([\hat f(a) \odot \hat f(b),\ |\hat f(a) - \hat f(b)|])\big),$$

which is symmetric in $a$ and $b$ by construction (checked exactly). The product and difference of unit vectors are tiny (about $1/d$ per dimension), and training stalled until we standardized them with train-pair statistics. The MLP has one hidden layer of 256 units, dropout 0.5, and is trained with binary cross-entropy and AdamW (lr $10^{-4}$, weight decay 0.1, batch 256). The epoch is chosen by validation AUC. The concatenated model joins the normalized DINO and CLIP vectors. Every family uses the same MLP and hyperparameters.

**Features.** DINO ViT-B/16: CLS token, 768-d, whole frame resized to 224×224. CLIP ViT-B/16: projected image embedding, 512-d; its processor resizes the short side to 224 and center-crops, so it sees only the middle 60% of the width. Qwen3-VL-Embedding-2B: last-token embedding, 2048-d, bf16, renormalized in fp32. MovieNet place features: 2048-d, provided for only 98 of the 318 movies because the released archive is truncated.

**Design choices.** We tuned on DINO only, with validation AUC only: 16 configurations (learning rate, dropout, weight decay, width) gave validation AUC 0.8022 to 0.8031, and logistic regression on the same inputs 0.7995. The plain MLP memorized the training movies (train AUC 0.91 to 1.00 by epoch 20, validation flat), and it did not clearly beat the zero-shot VLM. We therefore screened three fallbacks and all their combinations (24 configurations, validation AUC, 2 seeds): (a) noise or dropout on the standardized inputs, (b) fresh training pairs every epoch, drawn with the same rules from the cached train shots, and (c) per-movie centering of the features. Fresh pairs with noise 0.5 raised validation AUC from 0.8031 to 0.8132 and is our final setting (`_fb`, 100 epochs). Centering raised it further to 0.8208, but it subtracts a mean over all shots of each movie, test movies included, so it is transductive and reported only as an ablation (`_fbc`).

**Baselines.** Random scores; cosine similarity in each feature space and an HSV color histogram (8×4×4 bins, intersection), each thresholded at a cutoff chosen on validation; and the zero-shot VLM. The VLM sees both frames with the prompt "Do these two movie frames come from the same scene? Answer Yes or No."; its score is the logit of Yes minus the logit of No, averaged over both frame orders (the two orders correlate at 0.845).

**Person boxes.** MovieNet boxes mark only cast members and cover 27% of test pairs on both shots, so we ran a torchvision Faster R-CNN v2 (COCO, score ≥ 0.5) on every keyframe. It recovers 0.922 of the MovieNet boxes and covers 79% of test pairs. The boxes drive the shot-scale slices (largest person box as a share of the frame, cut at terciles of the train pairs) and the blackout ablation.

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

### 4.2 Main results

*Table 2. Test results, 64 movies, 33,268 pairs. Balanced accuracy (95% CI for single entries), AUC, and balanced accuracy per negative tier (`_fb` for the MLPs). Place features cover 98 movies and are scored on their own 8,538 pairs.*

| model | bal. acc. | AUC | neighbor | far |
|---|---|---|---|---|
| random | 0.499 | 0.499 | | |
| color histogram | 0.680 [0.670, 0.689] | 0.742 | 0.657 | 0.703 |
| DINO cosine | 0.673 [0.665, 0.681] | 0.733 | 0.659 | 0.687 |
| zero-shot Qwen3-VL-2B | 0.739 [0.730, 0.748] | 0.816 | 0.710 | 0.768 |
| MLP CLIP, plain / `_fb` | 0.685 / 0.700 | 0.757 / 0.773 | 0.676 (`_fb`) | 0.723 (`_fb`) |
| MLP DINO, plain / `_fb` | 0.727 / 0.737 | 0.803 / 0.815 | 0.710 | 0.763 |
| MLP DINO+CLIP, plain / `_fb` | 0.735 / 0.746 | 0.813 / 0.826 | 0.717 | 0.775 |
| MLP Qwen-Emb., plain / `_fb` | 0.734 / 0.751 | 0.812 / 0.828 | 0.724 | 0.779 |
| MLP place, plain / `_fb` | 0.703 / 0.704 | 0.775 / 0.779 | 0.674 | 0.735 |

**Similarity alone is a low bar, and color sets it.** Untrained, the color histogram (0.680) matches or beats cosine similarity in DINO (0.673), CLIP (0.645) and Qwen (0.670) space. A learned model has to clear about 0.68 to show it uses more than palette and lighting.

**Learned models beat similarity and, with fresh pairs, the VLM.** The plain MLPs reach 0.727 to 0.735 for DINO, DINO+CLIP and Qwen, level with the zero-shot VLM (0.739). With fresh pairs and noise (`_fb`) they improve by +0.010 (DINO) to +0.017 (Qwen), all with intervals clear of 0, while place moves by only +0.001. Paired against the VLM on identical pairs, MLP Qwen is ahead by 0.013 [0.007, 0.019] balanced accuracy and 0.012 [0.008, 0.016] AUC, DINO+CLIP by 0.007 [0.000, 0.015] and 0.010 [0.004, 0.016] AUC, and DINO ties (-0.002 [-0.010, 0.005]). Our headline rule (highest validation AUC, ties within 0.005 to the simpler model) picks MLP Qwen `_fb`, tied with DINO+CLIP `_fb`.

**Features.** DINO beats CLIP by about 0.04 in every row. Place features, built for places, do not beat DINO: DINO `_fb` retrained on the same 60 training movies leads place by 0.012 [-0.001, +0.027], a tie, so about half of the full-data gap (0.022) is training data and the rest is inside the noise. Qwen embeddings and DINO+CLIP are tied at the top.

**Centering (transductive ablation).** Per-movie centering adds +0.006 (DINO, DINO+CLIP), +0.007 (CLIP) and +0.016 (place) balanced accuracy, with intervals clear of 0 (Qwen +0.002, not clear of 0). The gain sits on far negatives, not on neighbor negatives, and other-movie accuracy drops by 0.027 to 0.052. It removes a movie-wide style, which helps within a movie and hurts across movies.

![Figure 2](figures/fig_tier.png)
*Figure 2. Balanced accuracy by negative tier (test, `_fb` models, 95% CIs from resampling movies). The VLM was not scored on other-movie pairs.*

### 4.3 Retrieval

The use case is closer to retrieval: given an anchor, rank every other labeled shot of its movie (median pool 1,541 shots). On 6,400 anchors from the 64 test movies (Table 3), the learned models raise mAP over cosine similarity (DINO +0.044 [+0.039, +0.048]) but barely move hit@1. MLP Qwen, best on pairs, is clearly below DINO+CLIP here (mAP -0.027 [-0.034, -0.020], hit@1 -0.058 [-0.070, -0.047]). A temporal reference that ranks shots by distance in the movie (not a model) reaches 0.836 mAP: scenes are contiguous, and frozen appearance features recover only part of that structure.

*Table 3. Retrieval on the 64 test movies (shot-weighted; CIs in `results/retrieval.md`).*

| method | mAP | hit@1 |
|---|---|---|
| random | 0.039 | 0.037 |
| DINO cosine | 0.275 | 0.734 |
| MLP CLIP `_fb` | 0.244 | 0.655 |
| MLP Qwen `_fb` | 0.311 | 0.690 |
| MLP DINO `_fb` | 0.319 | 0.740 |
| MLP DINO+CLIP `_fb` | 0.338 | 0.748 |
| temporal reference | 0.836 | 0.940 |

## 5. Analysis

### 5.1 Where the models fail

Figure 3 breaks the test pairs down. Every statement below holds for every learned model unless noted. Cell intervals have half-widths of about 0.01 to 0.02, so smaller differences are inside the noise.

- **Neighbor scenes are the hardest negatives** (Figure 2): MLP Qwen 0.724 on neighbor, 0.779 on far, 0.853 on other-movie negatives. Fallbacks do not change the gap.
- **Distance and scene length.** Recall of positives falls from 0.802 at a gap of 1 to 2 shots to 0.607 at 21 or more (MLP Qwen; DINO+CLIP 0.775 to 0.571), and from 0.803 in scenes of 2 to 3 shots to 0.671 in scenes of 30 or more.
- **Color is the strongest single factor.** When the two frames of a positive differ in color (histogram similarity below 0.3), recall is 0.538 for MLP Qwen, 0.454 for DINO+CLIP, 0.392 for DINO and 0.401 for the VLM; above 0.7 it is 0.903 (CLIP) to 0.965. (The histogram baseline is 0 below 0.3 by construction, its cutoff is 0.414.)
- **Look-alike negatives explain little.** Removing different-scene pairs flagged as near-identical by color (880 test negatives at a cutoff of 0.60, swept from 0.60 to 0.95) raises MLP Qwen from 0.751 to 0.759, and every learned model and the VLM by about 0.01 (the histogram gains more, since the flag is its own feature).
- **Change of view.** With detector boxes, a wide shot paired with a close-up is the lowest shot-scale cell for every model: DINO 0.702, CLIP 0.671, DINO+CLIP 0.722, Qwen 0.736, VLM 0.730, against 0.759, 0.713, 0.766, 0.760 and 0.756 when both shots have the same scale. For Qwen and the VLM it is only marginally below the close-up cells (0.737, 0.731), so their difficulty is close-ups in general. Pairs with several people in both shots are easier than single-person pairs for Qwen and the VLM (Qwen 0.775 for 3+3 against 0.730 for 1+1).

![Figure 3](figures/fig_slices.png)
*Figure 3. Recall of same-scene pairs by shot gap, scene length and color similarity, and balanced accuracy by shot-scale pair (detector boxes), test, 95% CIs.*

### 5.2 People or background?

We black out the detected people (55.9% of the frame on average where a person is found) and, as control, the same mask moved by a random wrap-around offset, which keeps the area exactly. A first control with random boxes of the same sizes covered only 51.0% because the boxes overlapped; it cost the same as removing people, which looked like "no person effect" but was a weaker intervention. Two more modes remove only the largest person, or keep only the people and black out the rest.

Applied to the original models, every blackout costs 0.037 to 0.126 balanced accuracy (Figure 4, left), largely because black boxes are out of distribution. Retraining on altered frames is the cleaner test (Figure 4, right). A retrained DINO `_fb` loses 0.036 when people are removed and 0.057 when the moved mask is removed; in AUC, removing people costs 0.022 [0.017, 0.027] less than the control for DINO `_fb`, 0.018 [0.013, 0.022] less for DINO+CLIP `_fb` and 0.011 [0.006, 0.015] less for Qwen `_fb`. **For these models the people carry less same-scene signal than an equal area elsewhere, so the background carries more.** CLIP shows no difference (+0.005 [-0.000, +0.010]), but its center crop breaks the area match: inside the crop, the person mask hides 68.3% of what CLIP sees against 56.0% for the moved mask, so CLIP's rows are not a clean test. Person boxes also contain background, so "keep" frames are not people only.

![Figure 4](figures/fig_blackout.png)
*Figure 4. Change in test balanced accuracy when regions are blacked out, `_fb` models. Solid bars: people (all, largest, or only people kept); faded bars: the same mask moved elsewhere. Left: original models; right: retrained on altered frames. Qwen was run for the person mode only.*

### 5.3 Labels and the ceiling

**Human check.** Two annotators labeled the same 100 test pairs (50 positive, 25 neighbor, 25 far) from the two frames alone, with a "can't tell" option. They answered "can't tell" on 0.120 and 0.180 of the items and reached 0.750 and 0.793 on the items they answered. On the 75 items both answered, the annotators score 0.747 and 0.813, MLP Qwen `_fb` 0.760, DINO+CLIP `_fb` 0.747 and the VLM 0.707; with 75 items the interval is about ±0.10, so models and people tie. Annotator agreement on those items is kappa 0.757, and both are weakest on same-scene pairs (0.689 and 0.721).

**Blind error recheck.** One rater saw 50 random errors of MLP Qwen `_fb` mixed with 26 correct controls, without the label or the model's answer, and gave a scene answer and a place answer for each (Figure 5). The rater's scene answer contradicted the label on 16/40 answered errors against 2/23 controls (Fisher p = 0.009), almost all on missed positives (12/18): many pairs the label calls the same scene look like different places to a person. Close-ups without visible place were not over-represented (9/50 errors, 4/26 controls), which revises our own first by-eye pass, done with the labels visible, that had put close-ups first. The rater's scene answer followed the place answer on 46/54 items, and the place answer matched the label on 47/63, so the errors sit where the scene label and the visible place come apart. Retrieval failures tell the same story: of 40 wrong top-1 shots, one annotator called 19 the same scene, 11 different and 10 unsure.

![Figure 5](figures/fig_errors.png)
*Figure 5. Left: categories of 50 errors of MLP Qwen `_fb` derived from the blind recheck. Right: share of errors and correct controls where the rater's scene answer contradicts the label, and where no place is in view (95% Wilson intervals).*

**Color as a lure.** Every model's false-same errors are more color-similar than its correct negatives, but that follows from the correlation of each score with color (Spearman rho 0.198 to 0.410). The informative cells are the VLM, whose errors lean on color (neighbor AUC 0.693) more than its overall score does (rho 0.267), and the histogram baseline, which rejects roughly half of each model's false-same errors.

### 5.4 Limitations

One middle keyframe at 240P per shot, and no temporal context. Frozen features with a small head; in-domain self-supervised pretraining [3, 5] was not tried. Pairs were sampled once (seed 0) and only shots in the pair file have features, so fresh pairs recombine those shots. Place features cover 98 movies. CLIP sees a center crop. The human samples are small (100 pairs, two annotators; 76-item recheck with one rater). Many slice contrasts are read without correction for multiple comparisons; we treat only effects with intervals clear of zero as findings. The VLM is a 2B model with one prompt, and its cutoff was fit on 4,443 validation pairs. The target is MovieNet's scene segment, not physical place, and Section 5.3 shows the two differ.

## 6. Conclusion

### 6.1 Findings

1. Same-scene detection from one frame per shot is far from solved: the best models reach 0.751 balanced accuracy and 0.828 AUC, and a color histogram already reaches 0.680.
2. A small MLP on frozen features clearly beats similarity in its own feature space (DINO 0.737 against 0.673, Qwen 0.751 against 0.670), and the two best pass a zero-shot 2B VLM by 0.007 to 0.013, but only after fresh training pairs reduce the memorization of movie style. DINO beats CLIP, and place features do not beat DINO at equal training data.
3. The models fail on adjacent scenes, distant and long-scene positives, wide against close-up pairs and, most of all, on positives whose colors differ.
4. With an area-matched control, the background carries more same-scene signal than the people for DINO, DINO+CLIP and Qwen.
5. People score within noise of the models from two frames, and many remaining errors are pairs where the scene label and the visible place disagree. Label ambiguity, not only the features, limits this task.

### 6.2 Proposed extensions (not run)

- **Inputs:** CLIP on the full frame (settles the CLIP blackout rows), all 3 keyframes per shot (ShotCoL [3] reports a small gain), a lower-resolution rerun, and features for every train shot so fresh pairs bring new shots.
- **What the MLP learns:** logistic regression on the cosines and the histogram score against the MLP, product-only and difference-only inputs, and a movie/scene/shot variance split of each feature family; a learning curve on 25%, 50% and 100% of the train movies.
- **Failures:** per-movie AUC against pooled AUC (calibration across movies), shared cast and shared `place_tag` as slices, grayscale features for the color dependence, background-only color histograms, and a VLM plus MLP combiner fitted on validation.
- **Labels:** a retrieval human review with controls, and boundary AP from the pair scorer as a reference row next to the boundary literature.

## Reproducibility

All code is in `scripts/` and takes paths as arguments; seeds are fixed. Environment: Python 3.12, PyTorch 2.11 (ROCm build) on one AMD RX 9070 XT, transformers with SDPA attention, Qwen models in bf16. Order of runs: `build_pairs.py` and `check_pairs.py` (pairs, split checks), `pair_hist.py`, `extract_features.py` (DINO 313 images/s, CLIP 318, Qwen 52.6), `baselines.py` and `vlm_baseline.py` (14.3 pairs/s), `train_pair_mlp.py` (about 0.6 s per epoch), `evaluate.py` (cutoffs, bootstrap, slices, paired differences), `detect_people.py` and `run_task8b.sh` (blackout), `run_task9.sh` (retrieval), `score_human_check.py` and `score_recheck.py`, then `make_figures.py` and `proposal_numbers.py`. `selfcheck.py` recomputes the headline cells with scikit-learn from the prediction files, and `check_task12.py` checks that every number in this report appears in a generated results file. Per-pair predictions are archived as a release (`scripts/pack_preds.sh`). Frames and features are not redistributed (MovieNet license).

## References

[1] A. Rao, L. Xu, Y. Xiong, G. Xu, Q. Huang, B. Zhou, D. Lin. A Local-to-Global Approach to Multi-modal Movie Scene Segmentation. CVPR 2020.
[2] Q. Huang, Y. Xiong, A. Rao, J. Wang, D. Lin. MovieNet: A Holistic Dataset for Movie Understanding. ECCV 2020.
[3] S. Chen, X. Nie, D. Fan, D. Zhang, V. Bhat, R. Hamid. Shot Contrastive Self-Supervised Learning for Scene Boundary Detection. CVPR 2021.
[4] H. Wu, K. Chen, Y. Luo, R. Qiao, B. Ren, H. Liu, W. Xie, L. Shen. Scene Consistency Representation Learning for Video Scene Segmentation. CVPR 2022.
[5] J. Mun, M. Shin, G. Han, S. Lee, S. Ha, J. Lee, E.-S. Kim. Boundary-aware Self-supervised Learning for Video Scene Segmentation (BaSSL). ACCV 2022, arXiv:2201.05277.
[6] L. Baraldi, C. Grana, R. Cucchiara. A Deep Siamese Network for Scene Detection in Broadcast Videos. ACM Multimedia 2015.
[7] M. Caron, H. Touvron, I. Misra, H. Jégou, J. Mairal, P. Bojanowski, A. Joulin. Emerging Properties in Self-Supervised Vision Transformers. ICCV 2021.
[8] A. Radford et al. Learning Transferable Visual Models From Natural Language Supervision. ICML 2021.
[9] Qwen Team, Alibaba. Qwen3-VL-2B-Instruct and Qwen3-VL-Embedding-2B. Model releases on Hugging Face (Qwen/Qwen3-VL-2B-Instruct, Qwen/Qwen3-VL-Embedding-2B), 2025.
[10] J. Choi, C. Gao, J. C. E. Messou, J.-B. Huang. Why Can't I Dance in the Mall? Learning to Mitigate Scene Bias in Action Recognition. NeurIPS 2019, arXiv:1912.05534.
[11] I. Sterner, M. Lapata, A. Lascarides, F. Keller. REFRAMED: Towards Realistic Audio Description Generation for Movies. COLM 2026, arXiv:2608.09765.
[12] S. Paval, I. P. Yamshchikov, P. Meißner. ComicScene154: A Scene Dataset for Comic Analysis. EMNLP 2025, arXiv:2508.16190.
[13] S. Ren, K. He, R. Girshick, J. Sun. Faster R-CNN: Towards Real-Time Object Detection with Region Proposal Networks. NeurIPS 2015.
[14] M. Kobayashi, N. Ding, T. Tamaki. Disentangling Static and Dynamic Information for Reducing Static Bias in Action Recognition. ICCV 2025 Workshops, arXiv:2509.23009.

%% References checked 2026-12-02: authors of [3], [4], [5], [11], [12], [14] verified against arXiv/CVF pages. [9] has no paper, the model cards are cited. %%
