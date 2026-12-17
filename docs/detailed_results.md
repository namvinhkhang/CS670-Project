# Same-scene detection on MovieNet keyframes

> **Long form.** This is the full technical write-up of the project: every table, the reasoning behind each choice and the later task-by-task additions.
> The short version, with setup and reproduction steps, is the [main README](../README.md). File paths below are relative to the repository root.
> The written report (LaTeX and markdown drafts) is kept out of this repository; the poster in `poster/` summarizes it.

CS670 course project (UMass Amherst). Given two shots from one movie, decide whether they belong to the same scene.
Each shot is its middle keyframe, run through a frozen DINOv3, CLIP or Qwen3-VL-Embedding model, and a small MLP on
order-free pair features predicts P(same scene). The analysis is the main deliverable: what makes it work, and what stops it.

**Where things stand:** tasks 0 to 16 are done (2026-12-06). That covers the pipeline, baselines, learned models, sliced evaluation, person blackout, retrieval,
the human check, error analysis, follow-ups, the further analysis (section 6), the DINOv3 rerun and the Qwen3-VL-Embedding-8B run. The report
(`report/latex/`, a CVPR-style PDF; `report/report.md` is the earlier markdown draft) and the poster cover two headline models.

Two models tie on validation AUC (0.8463 and 0.8440), so we name both as headline (decided 2026-12-04). On the middle keyframe of the test movies, the MLP on
DINOv3+CLIP features reaches 0.767 balanced accuracy and 0.845 ROC-AUC. That is +0.028 [+0.021, +0.034] over the zero-shot Qwen3-VL-2B baseline
(0.739 / 0.816), and random sits at 0.50. With three keyframes per shot it reaches 0.779, +0.023 [+0.017, +0.029] over the zero-shot Qwen3-VL-4B shown the same three frames.
The MLP on Qwen3-VL-Embedding-8B features (own int8 weights) reaches 0.762 / 0.842, which is +0.023 [+0.017, +0.029] over the 2B VLM and +0.015 [+0.009, +0.022] over the 4B;
on three keyframes it reaches 0.775, +0.019 [+0.013, +0.025] over the 4B. The two headline models tie on test as well
(DINOv3+CLIP minus 8B: +0.005 [-0.000, +0.010] on one keyframe, +0.004 [+0.000, +0.008] on three).

Task 16 then ran the 8B through every analysis the 2B had been through: slices, centering, channels, learning curve, story, color lure, task 13 (including A3, A4, B2, D1, D2),
person blackout with the area-matched control, all train shots, human check and retrieval. The 8B fails where the other headline models fail. After retraining,
removing people costs it less than removing the moved mask (AUC +0.009 [+0.004, +0.015]). In retrieval it stays behind DINOv3+CLIP (mAP 0.351 against 0.371).
The report and poster show the 2B and the 8B side by side (see [Task 16](#task-16-the-8b-through-the-2b-analyses)). A blind recheck of 50 sampled 8B errors (rated 2026-12-06)
gives the same picture as for the 2B: the rater's scene answer contradicts the label on 23/42 errors against 2/24 controls.

**Read first:** [section 2](#2-current-progress) for results, [section 6](#6-further-analysis-why-it-works-and-where-it-fails) for why,
`results/task14/v3/task14.md`, `results/qwen8b/slices_8b.md` and `results/eval.md` for the full tables, `results/NOTES.md` for decisions and surprises, `tasks.md` for the task-by-task log.

## Contents

1. [Goals and dataset](#1-goals-and-dataset)
2. [Current progress](#2-current-progress)
3. [What we did and why](#3-what-we-did-and-why)
4. [Directory guide](#4-directory-guide)
5. [Google Colab](#5-google-colab)
6. [Further analysis: why it works and where it fails](#6-further-analysis-why-it-works-and-where-it-fails)
7. [Glossary of names used in files](#7-glossary-of-names-used-in-files)

---

## 1. Goals and dataset

### Goals

- **Question:** can frozen image features tell whether two shots from one movie come from the same scene? Order and time gap
  do not matter.
- **Label:** "same scene" means the same MovieNet scene segment (story continuity), not the same physical place. A segment can
  span several places and one place can recur in several scenes. Decided 2026-11-29, see `results/NOTES.md`. This probably
  explains the hard neighbor-scene negatives and why the provided place features do not help.
- **What counts as success:** a clear gain over untrained baselines (cosine similarity, color histogram) and over a zero-shot
  vision-language model, plus an explanation of where it fails (scene gap, scene length, color change, shot scale, people).
- **Larger use case:** matching photos or screenshots to the same place.

### Dataset: MovieNet

MovieNet (Huang et al., ECCV 2020) is not in this repository. It is large, restricted, and read-only here.
We use the annotations, the 240P keyframes (3 per shot, about 397x240, we use the middle one `img_1`), the official split and
an optional provided place feature.

| Fact | Value |
|---|---|
| Movies in the list / split | 1,100 (660 train / 220 val / 220 test) |
| Movies with scene labels (the usable set) | 318 (190 train / 64 val / 64 test) |
| Scenes in those movies | 42,281, median 4 shots per scene, 28.5% single-shot |
| Movies with person boxes | 247 of 318 (146 / 51 / 50) |
| Movies with non-null `place_tag` | 111 of 318 (tags are coarse, e.g. "living room") |
| Movies with the provided place features | 98 of 318 (the zip is truncated, so only a quarter of test is covered) |
| Near-black middle keyframes | 3.77% (148 movies start on a black shot 0), dropped from pairs |
| Surprises | 52 movies have a scene over 200 shots (max 783). Boxes exist on all 3 keyframes per shot. |

Audit tables: `results/data_audit.md`, `data/audit_movies.csv`. Example frames: `results/example_grid.png`.

### Pairs (`data/pairs.csv`, 180,578 rows)

- **Positive:** two different shots of one scene (scenes need at least 2 shots).
- **Negative:** the same anchor plus a shot from another scene, in tiers: `neighbor` (scene i-1 or i+1), `far` (same movie, not adjacent),
  `other_movie` (reference only, never trained on, never in the main score).
- **Main set:** balanced 1:1, so chance is 50%. 164,678 pairs (82,339 positive, 82,339 negative), capped at 4 pairs per scene and 300 groups
  per movie. Test: 33,268 main pairs (16,634 same, 8,308 neighbor, 8,326 far).
- **Splits are by whole movie**, never by pair or scene, using the official split.
- Median color-histogram similarity by tier: same 0.50, neighbor 0.35, far 0.30, other movie 0.21. Color alone already separates a lot,
  which is why a color baseline is included.

---

## 2. Current progress

All numbers: test split, 64 movies, 33,268 main pairs, balanced accuracy / ROC-AUC, 5-seed ensembles, cutoff chosen on validation
pairs only. Sources: `results/task14/v3/eval/eval_before_v3.md` (plain), `eval_after_v3.md` (`_fb`), `results/task14/v3/task14.md` (VLM 4B,
three keyframes, paired differences). The DINO v1 versions of every table are in `results/eval.md`.

### Results, middle keyframe (`img_1`)

| Model | Bal. acc. | AUC | Note |
|---|---|---|---|
| Random | 0.499 | 0.499 | sanity |
| Cosine similarity, DINOv3 | 0.695 | 0.759 | cutoff tuned on val |
| Color histogram (HSV) | 0.680 | 0.742 | |
| Zero-shot Qwen3-VL-2B-Instruct | 0.739 | 0.816 | score = logit yes minus logit no, both frame orders |
| Zero-shot Qwen3-VL-4B-Instruct | 0.747 | 0.832 | same prompt and score |
| MLP on DINOv3 (plain) | 0.750 | 0.828 | |
| MLP on CLIP (plain) | 0.685 | 0.757 | center crop |
| MLP on DINOv3+CLIP (plain) | 0.752 | 0.833 | |
| MLP on Qwen3-VL-Embedding-2B (plain) | 0.734 | 0.812 | |
| MLP on place features (plain) | 0.703 | 0.775 | only 98 movies, own pairs |
| MLP DINOv3, `_fb` | 0.763 | 0.840 | fresh train pairs + noise 0.5 |
| MLP CLIP, `_fb` | 0.700 | 0.773 | |
| **MLP DINOv3+CLIP, `_fb`** | **0.767** | **0.845** | headline (val AUC 0.846) |
| MLP Qwen embeddings, `_fb` | 0.751 | 0.828 | |
| MLP on Qwen3-VL-Embedding-8B (plain) | 0.754 | 0.834 | own int8 weights, `results/qwen8b/qwen8b.md` |
| **MLP Qwen3-VL-Embedding-8B, `_fb`** | **0.762** | **0.842** | headline (val AUC 0.844, a tie) |
| MLP place features, `_fb` | 0.704 | 0.779 | |

Paired on identical pairs (balanced accuracy), DINOv3+CLIP `_fb` is +0.028 [+0.021, +0.034] ahead of the zero-shot VLM 2B, and even plain DINOv3 is ahead
(+0.011 [+0.004, +0.017]). Against the 4B: DINOv3+CLIP `_fb` +0.020 [+0.014, +0.026], Qwen 8B `_fb` +0.015 [+0.009, +0.022], Qwen 2B `_fb` ties (+0.005 [-0.002, +0.011]).
The two headline models tie: DINOv3+CLIP `_fb` minus Qwen 8B `_fb` +0.005 [-0.000, +0.010] (AUC +0.003 [-0.001, +0.006]); 8B-referenced tables at the end of `results/qwen8b/qwen8b.md`.
DINOv3 against DINO v1 (`_fb`): +0.026 [+0.021, +0.031]. With DINO v1 the best models (Qwen `_fb` 0.751, DINO+CLIP `_fb` 0.746) passed the 2B VLM only narrowly.

### Results, three keyframes per shot (every scorer sees all three)

| Model | Bal. acc. | AUC |
|---|---|---|
| Color histogram | 0.688 | 0.755 |
| Cosine similarity, DINOv3 | 0.703 | 0.770 |
| Zero-shot Qwen3-VL-4B-Instruct | 0.756 | 0.840 |
| MLP CLIP full frame, `_fb` | 0.737 | 0.817 |
| MLP Qwen embeddings 2B, `_fb` | 0.762 | 0.841 |
| **MLP Qwen3-VL-Embedding-8B, `_fb`** | **0.775** | **0.855** |
| MLP DINOv3, `_fb` | 0.771 | 0.851 |
| **MLP DINOv3+CLIP, `_fb`** | **0.779** | **0.856** |
| Ensemble (VLM 4B + DINOv3+CLIP `_fb` + Qwen 8B `_fb`, fitted on val) | 0.793 | 0.872 |

Minus the VLM 4B: DINOv3+CLIP `_fb` +0.023 [+0.017, +0.029], Qwen 8B `_fb` +0.019 [+0.013, +0.025], ensemble +0.036 [+0.031, +0.042] (with the 2B embedding
in place of the 8B the ensemble is 0.791, user choice 2026-12-05: the reported ensemble uses the 8B). Three keyframes help every scorer by about the same
amount (+0.008 to +0.015; 8B +0.013), so the ranking is the one-keyframe ranking.

### What we found

Slice numbers below come from the DINO v1 evaluation (`results/eval.md`); the DINOv3 versions are in `results/task14/v3/eval/`.

- **Neighbor-scene negatives are the hardest tier.** Adjacent scenes often share a location and lighting. Neighbors from the same story segment cost the learned models and the VLM another 0.051 to 0.072 (task 11).
- **Recall falls with distance inside a scene,** by about 0.2 across the gap bins, and by 0.09 to 0.13 as scenes get longer.
- **Color change is the biggest failure.** When the two frames differ strongly in color (histogram similarity below 0.3), recall is 0.538 for Qwen and 0.392 for DINO.
  Grayscale does not rescue these pairs (section 6, B4): they lack shared content, and a color bias is not the cause.
- **Near-identical different-scene pairs explain little.** Dropping them gains at most 0.01 at any cutoff of the sweep.
- **Shot scale:** wide against close-up is the lowest cell for every model (with detector boxes, 79% of test pairs). Pairs with many people on both shots are easiest for Qwen and the VLM.
- **Person blackout (task 8, 8b):** blacking out people costs a pretrained model 0.089 to 0.126 balanced accuracy and a retrained one 0.035 to 0.055.
  With an exact area-matched control (the same mask moved elsewhere), retrained DINO, DINO+CLIP and Qwen lose *less* when people are removed than
  when the moved mask is removed (AUC difference +0.011 to +0.025), CLIP shows no difference. With DINOv3 that gap halves (retrained AUC +0.007 to +0.012,
  `results/task14/v3/blackout_v3.md`). The background carries more same-scene signal than the people region.
- **The MLP overfits the train movies.** Train AUC reaches 0.91 to 1.00 by epoch 20 while val and test AUC stay flat at 0.75 to 0.81 (DINO v1, task 6). The movie share of the feature variance is
  small (section 6, A3), so the overfit is to particular scenes and shots. More movies still help: +0.005 to +0.007 AUC per doubling for DINOv3 and +0.0065 to +0.0079 for the 8B, not flattened at 190 movies.
- **Retrieval (task 9, `results/task14/v3/retrieval_v3.md`):** whole-movie pool, 6,400 anchors. DINOv3+CLIP `_fb` mAP 0.371 / hit@1 0.760, DINOv3 `_fb` 0.363 / 0.761,
  Qwen 2B `_fb` 0.311 / 0.690, Qwen 8B `_fb` 0.351 / 0.731 (task 16, `results/qwen8b/t16/retrieval_8b.md`), random 0.039 / 0.037, temporal reference 0.836 / 0.940. Blind review with controls (`results/retrieval_review/scores.md`): a person calls 0.575 of wrong top-1 shots the same scene against 0.950 of true hits and 0.050 of random far shots, so about 0.583 of the failures read as the same scene.
- **Human check (task 10, `results/human_check/scores.md`):** two annotators on 100 test pairs, kappa 0.757. On the same 75 items: annotators 0.747 and 0.813,
  Qwen `_fb` 0.760, DINO+CLIP `_fb` 0.747, VLM 0.707, a tie at that sample size. Blind recheck of 50 errors: the rater's scene answer is opposite to the label on 16 of 40 errors against 2 of 23 controls.
- **Follow-ups (task 11, `results/task11.md`):** CLIP on the full frame gains +0.018 to +0.027 (its center crop caused most of the DINO-CLIP gap; next to DINOv3 the crop no longer matters);
  50% resolution changes nothing; fresh pairs from all train shots add only +0.002 to +0.003 AUC.
- **Place features lose to a strong generic encoder:** trained on the same 60 movies, DINOv3 beats the provided place features by +0.032 [+0.020, +0.043] (`_fb`). With DINO v1 this was a tie.

### Qwen3-VL-Embedding-8B

In bf16 the 8B needs 15.2 GiB of weights, too much for a 16 GB card that also drives the desktop, so it runs on our own int8 weights (W8A16, one scale per 32 input
columns). Pilot on 510 frames (`results/qwen8b_pilot/compare.md`): cosine 0.99872 to the exact bf16 model, inside the bf16 batch noise in the tails, at 19.5 img/s.
The published GGUF Q8_0 through llama.cpp (Vulkan) was worse and slower (0.99553, 8.9 img/s). Rule written before any result (`tasks.md` task 14): the 8B counts
as better only if its `_fb` val AUC beats the 2B `_fb` by more than 0.005; test features are extracted only after that (`scripts/pipelines/run_qwen8b.sh`).
It passed: 8B `_fb` val AUC 0.8440 against 0.8292 (+0.0148). On test (`results/qwen8b/qwen8b.md`) the 8B `_fb` is +0.011 [+0.006, +0.015] above the 2B `_fb`
(AUC +0.015 [+0.011, +0.018]), clear on far negatives (+0.016 [+0.011, +0.021]) and borderline on neighbor negatives (+0.005 [-0.000, +0.011]). Without training
the 8B cosine is already 0.704 against 0.670 for the 2B, so the features themselves are better. Full extraction: 2.5 h at 20 img/s for 183,305 frames.
Task 15 (`scripts/pipelines/run_qwen8b_keyframes.sh`, 2026-12-05): keyframes 0 and 2 extracted the same way, `_fb` on the mean of three, and the ensemble refit with the 8B.
Task 16 (below) then ran the 8B through every analysis the 2B had gone through. The report and poster now carry both sizes (slices, blackout, retrieval, task 13 cells); the 8B tables live in `results/qwen8b/`.

### Task 16: the 8B through the 2B analyses

Same settings as the 2B runs, nothing tuned on test, test numbers (64 movies, 5-seed ensembles). Scripts: `scripts/pipelines/run_qwen8b_analyses.sh` (CPU and training steps), `scripts/pipelines/run_qwen8b_analyses_gpu.sh` (extraction steps) and `scripts/pipelines/run_qwen8b_reports.sh` (blackout evaluation, D2, all-train evaluation), outputs in `results/qwen8b/` and `results/qwen8b/t16/`. The extraction ran at 19 img/s with 13.2 to 13.4 GB of total VRAM
(`--vram-frac 0.7`, below the 14.0 to 14.5 GB band the owner allowed).

| Item | Result for the 8B (`_fb` unless noted) | Same as the 2B? |
|---|---|---|
| Slices (`slices_8b.md`) | Neighbor negatives hardest (0.729 [0.716, 0.741], far 0.795). Recall falls 0.811 to 0.614 with shot gap and 0.799 to 0.697 with scene length. Lowest color cell 0.542 [0.512, 0.570] (histogram similarity below 0.3). Wide against close-up is the lowest scale cell (0.750 [0.731, 0.767]) but overlaps close+close. Near-identical negatives explain at most 0.009. | Yes, every pattern |
| Centering `_fbc` | +0.007 [+0.004, +0.010] balanced accuracy, +0.006 AUC; far +0.009 [+0.004, +0.014], neighbor +0.005 [+0.000, +0.009], other-movie -0.033 [-0.042, -0.024] | Yes (gain on far negatives, cost on other-movie) |
| Channels (A2) | Product only -0.000 [-0.003, +0.002], difference only -0.010 [-0.014, -0.007] | Yes, the product channel carries it |
| Learning curve | AUC per doubling of train movies +0.0065 [+0.0050, +0.0078] (25 to 50%), +0.0079 [+0.0067, +0.0092] (50 to 100%); plain +0.0045 and +0.0055. Not flattened | Yes (2B: +0.005 to +0.010) |
| Story slices | Same-story minus different-story balanced accuracy -0.078 [-0.092, -0.063]; neighbor -0.068 [-0.091, -0.040], far -0.037 [-0.062, -0.018] | Yes (DINOv3+CLIP -0.071, VLM 4B -0.066) |
| Color lure | False-same AUC against color similarity 0.671 [0.654, 0.688] (neighbor), 0.652 [0.630, 0.673] (far); rho 0.285; the histogram baseline is right on 0.482 / 0.567 of the errors | Yes (2B 0.645 and 0.606 at rho 0.233) |
| Task 13 | A1: the MLP beats a logistic regression on cosine + histogram by +0.039 [+0.033, +0.045]. B1: pooled minus within-movie AUC -0.001 [-0.005, +0.002]. B3: a shared place tag raises the false-same rate inside color bins by +0.265 [+0.218, +0.311] (neighbor), shared cast by +0.159 [+0.124, +0.196] (neighbor) and +0.055 [+0.017, +0.096] (far). C2: right on 49/54 items where both annotators are right, 1/12 where both contradict the label | Yes |
| Task 13 A3, A4, B2, D1 (`task13/further_{a3,a4,b2,d1}.md`) | A3: movie share 0.113 (2B 0.163, DINOv3 0.078). A4: the 8B cosine beats the DINOv3 cosine in every tier (AUC +0.010 [+0.004, +0.015] neighbor, +0.036 [+0.031, +0.042] other-movie). B2: scene length (rho -0.454 test, -0.522 val) and people share (+0.288, +0.281) replicate on both splits. D1: cue AUCs 0.510 to 0.585 on false same | Yes (less movie identity than the 2B) |
| Paired slice contrasts, detector boxes (`eval_det_slices_8b.md`) | Wide+close is the lowest scale cell (0.750); clearly below wide+wide, wide+medium and medium+medium (-0.025 to -0.034); 3+3 against 1+1 +0.034 [+0.011, +0.058] | Yes (DINOv3+CLIP depends more on scale) |
| Person blackout (`blackout_8b.md`) | Retrained, person minus person_shift AUC +0.012 [+0.006, +0.017] plain, +0.009 [+0.004, +0.015] `_fb` (2B +0.015 and +0.011, DINOv3 +0.011 and +0.008). Pretrained -0.007 [-0.012, -0.003] and -0.009 [-0.015, -0.004] | Yes after retraining (people carry less than an equal area) |
| Task 13 D2 (`task13/further_d2.md`) | Movie AUC person minus shift -0.013 [-0.024, -0.002] (`_fb` retrained), cosine -0.025 [-0.034, -0.016]; movie AUC `_fb` 0.660 (2B 0.694); scene AUC after retraining +0.008 [+0.002, +0.014] | Yes (people carry movie identity) |
| All train shots (`t16/eval_alltrain_test.csv`) | 0.7645 / 0.8452 against 0.7621 / 0.8423: balanced accuracy +0.0024 [+0.0002, +0.0045], AUC +0.0029 [+0.0020, +0.0037] | Yes (2B +0.003 AUC) |
| Human check (same 75 items) | 8B 0.720; annotators 0.747 and 0.813, DINOv3+CLIP 0.747, 2B 0.760, VLM 4B 0.733 | A tie at that sample size |
| Retrieval, 6,400 anchors | Shot-weighted mAP 0.351 [0.330, 0.371], hit@1 0.731 [0.706, 0.755]; scene-weighted 0.297 / 0.537. Below DINOv3+CLIP `_fb` (mAP -0.020 [-0.026, -0.015], hit@1 -0.030 [-0.041, -0.019]), above the 2B (+0.040 [+0.035, +0.045] / +0.041 [+0.032, +0.050]) | The 8B improves on the 2B but trails DINOv3+CLIP |

Reading: the 8B gives better features than the 2B (retrieval +0.040 mAP) but is not a different kind of model. It fails on neighbor scenes, long
scenes, color change and shared place or cast, like the others. Its tie with DINOv3+CLIP on pairs does not carry over to retrieval, where DINOv3+CLIP leads on mAP and hit@1.
**Not run (also not for the 2B):** blackout modes `largest` and `keep`, grayscale, lower resolution, region masks (D3), retrieval failure analysis. **Blind recheck of the 8B errors (rated 2026-12-06, `results/error_analysis_8b/recheck/scores.md`):** 50 sampled errors and 26 correct controls; the rater's scene answer contradicts the label on 23/42 answered errors against 2/24 controls (p < 0.001), mostly on missed positives (15/23); no-place frames 5/50 against 2/26; the scene answer follows the place answer on 51/65 items and the place answer matches the label on 40/69. Derived categories: true miss 19, unrelated content in one scene label 17, returning place 7, close-up 5, label in doubt 2.

### Done and missing

| Task | Status | Main files |
|---|---|---|
| 0 to 3b: setup, data audit, example grid, pairs, pilot | done | `results/data_audit.md`, `data/pairs.csv` |
| 4: feature extraction (DINO, CLIP, Qwen, place) | done | `features/` (not in git), `scripts/features/extract_features.py` |
| 5, 5b: untrained and zero-shot VLM baselines | done | `results/baselines.csv`, `results/vlm_baseline.csv` |
| 6: learned models, tuning, fallbacks | done | `results/task6_*summary.csv`, `results/NOTES.md` |
| 7a, 7b: evaluation, slices, before and after | done | `results/eval.md`, `results/eval_det_slices.md` |
| 8, 8b: person blackout, area-matched controls, Qwen blackout | done | `results/blackout*.md` |
| 9: retrieval version (recall@k, mAP), failure analysis | done | `results/retrieval.md`, `retrieval_scene.md`, `retrieval_failures/` |
| 10: human check (2 annotators, 100 pairs) | done | `results/human_check/scores.md` |
| 10: error analysis, blind recheck, color lure | done | `results/error_analysis.md`, `error_analysis/recheck/scores.md`, `false_same_color.md` |
| 11: follow-ups (CLIP full frame, story, learning curve, 3 keyframes, lower resolution, all train shots) | done (Colab fallback optional, not built) | `results/task11.md`, `learning_curve.csv` |
| 12: final figures, numbers for the proposal, base report | done | `report/report.md`, `report/figures/`, `results/proposal_numbers.md` |
| 13: further analysis (section 6) | done | `results/further_*.md` (readings in `further_*_readings.md`) |
| 14: three keyframes for every headline scorer, VLM 4B, DINOv3 rerun of everything, D3 for more families, write-up and poster | done | `results/task14/v3/task14.md`, `report/report.md`, `poster/` |
| 14, item 4: Qwen3-VL-Embedding-8B, own int8 | done (val rule passed) | `results/qwen8b/qwen8b.md`, `results/qwen8b_pilot/compare.md` |
| 15: two headline models (8B-referenced evaluation, 8B on three keyframes, ensemble with the 8B, report and poster) | done | `results/qwen8b/qwen8b.md`, `scripts/pipelines/run_qwen8b_keyframes.sh`, `report/report.md`, `poster/` |
| 16: the 8B through the 2B analyses | done 2026-12-06 (report and poster carry the 2B and the 8B; the 8B error recheck is rated and in the report) | `results/qwen8b/slices_8b.md`, `results/qwen8b/blackout_8b.md`, `results/qwen8b/t16/`, `results/qwen8b/task13/`, `scripts/pipelines/run_qwen8b_analyses.sh`, `scripts/pipelines/run_qwen8b_analyses_gpu.sh`, `scripts/pipelines/run_qwen8b_reports.sh` |

### Next steps

1. **Proposal doc:** record the plan changes (5 seeds instead of 3, VLM and Qwen baselines, fallbacks, boxes on all 3 keyframes, DINOv3 as the DINO family).
   `scripts/reporting/proposal_numbers.py` still carries DINO v1 numbers.
2. **References:** verify reference [15] (DINOv3) in the report before submission.

### Open questions

- Whether to build the optional Colab fallback (see section 5).
- Not run on purpose: Qwen blackout for `largest` and `keep` (the DINO results already show the direction), a blackout with a 0.8 detector cutoff.

---

## 3. What we did and why

The order follows `tasks.md`. Each line says what was done and the reason. Details, timings and failed attempts are in `results/NOTES.md`.

**Pairs and splits**
- *Pairs from scene boundaries, balanced 1:1, capped per scene and per movie.* Long scenes would otherwise dominate (12.3M within-scene pairs uncapped), and balance makes chance exactly 50%.
- *Neighbor / far / other-movie tiers.* Neighbor scenes are the hard, realistic negatives. Other-movie pairs are an easy reference and are never trained on.
- *Split by whole movie with the official split.* Shots of one movie look alike, so a pair-level split would leak.
- *Scene segment as the label.* It matches the annotation and the data. Place tags could not be the label for the whole set: they exist for only 111 of 318 movies and are coarse categories, so one tag can cover different physical places.

**Features and baselines**
- *Frozen features, small MLP.* This isolates what the features already encode and keeps training to seconds per run. Features: DINO ViT-B/16 (later DINOv3 ViT-B/16), CLIP ViT-B/16, Qwen3-VL-Embedding-2B (instructor request), and the provided place features (optional, 98 movies).
- *Cosine and color-histogram baselines.* The histogram baseline (0.680) matches untrained DINO, so a learned model has to beat it by a margin before we can say it adds anything beyond color.
- *Zero-shot Qwen3-VL-2B baseline (instructor request).* The strongest non-trained comparison. Both frame orders averaged because order changes the score (the two orders correlate at 0.842). The 4B was added in task 14 as a stronger zero-shot reference.
- *Near-identical different-scene pairs flagged with color histograms, as a sweep (0.60 to 0.95).* Color is not the feature under test, and one cutoff chosen on test would be cherry-picking.

**Learned models**
- *Order-free pair features `[f(a)*f(b), |f(a)-f(b)|]`, standardized with train statistics.* Symmetric by construction (checked exactly). Without standardization the net stalls.
- *Hyperparameters tuned on validation only, then frozen* (hidden 256, dropout 0.5, lr 1e-4, wd 0.1, 20 epochs). The grid is flat (val AUC spread 0.0009), so the choice barely matters. Test was never used for any choice.
- *5 seeds instead of the proposal's 3,* chosen with the user because early stopping makes single runs seed dependent. Reported as a 5-seed ensemble, CIs by resampling movies (1,000 resamples).
- *Fallbacks for overfitting (`_fb`, `_fbc`):* the MLP memorizes train movies, so we tried feature noise, fresh train pairs each epoch, and per-movie centering, screened on DINO by validation AUC. `_fb` (fresh pairs + noise) is the final setting. `_fbc` also centers per movie using unlabeled test-movie shots, so it is transductive and reported only as an ablation.
- *DINOv3 replaced DINO v1 by a rule fixed in advance* (task 14): DINOv3 `_fb` had to beat DINO v1 `_fb` on val AUC by more than 0.005; it did (0.840 against 0.817), so every DINO experiment was rerun with DINOv3 at the frozen settings.
- *Headline model by a fixed rule:* highest val AUC, a tie within 0.005 goes to the simpler model. DINOv3+CLIP `_fb` (0.846) against DINOv3 `_fb` (0.840) and Qwen `_fb` (0.829).
  The 8B `_fb` (0.844) then tied DINOv3+CLIP `_fb`; instead of giving the tie to the simpler model, the owner chose to name both as the headline (2026-12-04).

**Evaluation**
- *Sliced evaluation:* tier, gap inside the scene, scene length, color similarity, near-identical negatives, shot scale, people count. The aim is to show *where* it fails, not only the overall number.
- *Shot scale from person boxes (largest box share of the frame, cut at train terciles).* MovieNet boxes cover only 27% of pairs, so we ran a Faster R-CNN detector on every shot to cover 79%. Two earlier readings changed because of it.
- *Paired contrasts with movie-level bootstrap* between slice cells, because separate CIs of cells that hold different pairs say nothing about the gap.

**Person blackout ablation**
- *Do people carry the signal?* Remove people from every frame, re-extract, and compare a pretrained and a retrained model, each against a control that removes a region of the same area.
- *First control was too weak* (5 points less area), so we added exact area-matched controls (the same mask moved), a largest-person-only mode, and a keep-only-people mode. That changed the conclusion for DINO-based models and Qwen.

**Engineering choices forced by the hardware** (details in `CLAUDE.md` and `results/NOTES.md`): the movienet interpreter only, a 50% GPU memory cap (raised to 0.7 for the 8B after a total-VRAM check),
Qwen's Conv3d patch embedding run as a linear layer, `MIOPEN_FIND_MODE=FAST` for the detector, own int8 weights for the 8B (published quantized checkpoints expand to bf16 on ROCm and save no memory).

---

## 4. Directory guide

```
README.md          front page: results, setup, how to reproduce
CLAUDE.md          instructions for the Claude Code assistant used on this project (rules, lessons); background, not required reading
tasks.md           the task list, ticked as done, with results under each item
list.v1.txt        the 1,100 movie ids (bare imdb ids)
requirements.txt   Python packages (torch comes from AMD's ROCm index, see the README)
docs/              this file
scripts/           all code in stage folders: data/ features/ models/ evaluation/ blackout/ analysis/ reporting/ pipelines/ (scripts/README.md)
data/              pairs.csv and the per-pair tables (histogram similarity, slice facts), audit table, pilot data
results/           tables, figures and notes (results/README.md is the index)
poster/            poster panels, figures, speaker notes
```


Not in git (ignored, see `.gitignore`): `report/` (written report), `archives/` (prediction tarballs), `frames/`, `annotation.v1/`, `place_feature/`, the MovieNet zips and JSON files, `features*/`,
`data/boxes/`, logs, the raw prediction CSVs, and `results/human_check/key.csv`.

### `scripts/` by stage

| Stage | Scripts |
|---|---|
| Data and pairs | `build_pairs.py`, `check_pairs.py`, `audit.py`, `pair_hist.py`, `pair_grid.py`, `example_grid.py`, `build_slices.py`, `extract_place_features.py`, `count_annotations.py` |
| Features | `extract_features.py` (dino, dinov3, clip, qwen, with optional blackout masks, grayscale, keyframe, downscale and `--int8-group` for the 8B), `check_features.py`, `run_extract_features.sh` |
| Baselines | `baselines.py`, `vlm_baseline.py` (+ `run_vlm_baseline.sh`), `make_baseline_preds.py` |
| Learned models | `train_pair_mlp.py`, `tune_pair_mlp.py`, `tune_fallbacks.py`, `check_task6.py` |
| Evaluation | `evaluate.py`, `eval_report.py`, `eval_compare.py`, `eval_slice_contrast.py`, `eval_det_slices.py` |
| Person blackout | `detect_people.py`, `compare_boxes.py`, `blackout.py`, `eval_blackout.py`, `blackout_report.py`, `run_person_blackout.sh`, `run_blackout_area_matched.sh` |
| Retrieval | `build_retrieval_pool.py`, `run_retrieval.sh`, `retrieval.py`, `retrieval_failures.py`, `failures_dup_check.py`, `retrieval_compare.py` |
| Human check and errors | `make_human_sheet.py`, `score_human_check.py`, `error_sample.py`, `error_report.py`, `make_recheck_sheet.py`, `score_recheck.py`, `false_same_color.py` |
| Follow-ups (task 11) | `run_followups.sh`, `story_slices.py`, `learning_curve.py`, `mean_keyframes.py`, `task11_report.py`, `clip_crop_area.py` |
| Further analysis (task 13) | `further_common.py` plus one script per item (`further_a1.py` to `further_d3.py`, `further_d1_frames.py`), `run_further_analysis.sh` (GPU steps), `check_task13.py` (every quoted number is in a table), `check_regions.py` (D3 masks) |
| Three keyframes and DINOv3 (task 14) | `run_dinov3_keyframes.sh`, `run_dinov3_rerun.sh`, `task14_report.py`, `v3_shadow.py` (reruns the task 13 scripts on DINOv3 through a symlink root) |
| Qwen3-VL-Embedding-8B | `int8_qwen.py` (own int8 weights), `qwen8b_pilot.py` (pilot and comparison), `install_llamacpp.sh` (Vulkan llama.cpp for the GGUF check), `run_qwen8b.sh` (extract, train, val rule, test, 8B-referenced evaluation `refeval`), `run_qwen8b_keyframes.sh` (8B on three keyframes, ensemble with the 8B) |
| Write-up | `make_figures.py`, `proposal_numbers.py`, `check_task12.py` (every number in the report traces to a results file), `make_poster_figures.py`, `build_poster.py` |
| Task 16 (8B through the 2B analyses) | `run_qwen8b_analyses.sh` (centering, channels, learning curve, task 13 on a symlink root), `run_qwen8b_analyses_gpu.sh` (pool, masked and all-train extraction, retrieval, blackout training), `run_qwen8b_reports.sh` (blackout evaluation, D2, all-train evaluation), `qwen8b_slices.py` (slice tables from `eval_test_ref8b.csv`); new flags `--vram-frac` (trainer, retrieval), `retrieval.py --qwen`, `learning_curve.py --families` |
| Housekeeping | `pack_preds.sh` (pack and upload prediction CSVs, see below), `selfcheck.py` (sampler rules, headline cells, trainer checks), `test_qwen_embed.py`, `test_qwen_instruct.py` (smoke tests) |

### `results/` by purpose

| Looking for | Open |
|---|---|
| Headline results with DINOv3, three keyframes, VLM 4B | `task14/v3/task14.md` (16 tables with readings), `task14/v3/eval/eval_before_v3.md`, `eval_after_v3.md`, `eval_det_slices_v3.md` |
| Sliced results with DINO v1, a reading under every table | `eval.md` (built from `eval_before.md`, `eval_after.md`, `eval_before_after.md`, `eval_centering.md`) |
| Slices with detector boxes and paired contrasts | `eval_det_slices.md`, `slice_contrast.csv` |
| Further analysis (section 6) | `further_a1.md` to `further_d3.md`, readings in `further_*_readings.md`; DINOv3 reruns in `task14/v3/task13/`, D3 for more families in `task14/further_d3_*.md` and `task14/v3/d3/` |
| Person blackout | `blackout.md` (task 8), `blackout_b.md` (area-matched, largest, keep), `blackout_q.md` (Qwen), each with `*_readings.md`; DINOv3 in `task14/v3/blackout_v3.md` |
| Baselines and tuning | `baselines.csv`, `vlm_baseline.csv`, `tuning_dino.csv`, `tuning_fallbacks_dino*.csv`, `task6_*summary.csv` |
| Decisions, timings, surprises | `NOTES.md` |
| Data audit and example images | `data_audit.md`, `example_grid.png`, `pairs_grid_*.png` |
| Human labeling sheets and scores | `human_check/sheet_a.html`, `sheet_b.html`, `human_check/scores.md` |
| Retrieval | `retrieval.md`, `retrieval_scene.md`, `retrieval_failures/`; DINOv3 in `task14/v3/retrieval_v3.md`, `retrieval_v3_vs_v1.md` |
| Error analysis | `error_analysis.md`, `error_analysis/recheck/scores.md`, `false_same_color.md` |
| Task 11 follow-ups | `task11.md` (tables with readings), `learning_curve.csv`, `task11/eval_*.csv` |
| Qwen3-VL-Embedding-8B | `qwen8b_pilot/compare.md` (int8 against bf16 and GGUF), `qwen8b/qwen8b.md` (full run: val rule and test tables, from `eval_val.csv`, `eval_test.csv`, `decision.txt`) |
| The 8B through the 2B analyses (task 16) | `qwen8b/slices_8b.md` (+ `slices_8b_readings.md`), `qwen8b/t16/` (centering, channels, learning curve, story, retrieval tables), `qwen8b/task13/further_*.md`, `qwen8b/false_same_color_8b.md`, `qwen8b/human_check_8b.md`, `qwen8b/blackout_8b.md`, `qwen8b/eval_det_slices_8b.md`; rating sheet `error_analysis_8b/recheck/sheet_recheck.html` |
| Report and its numbers | `../report/report.md`, `proposal_numbers.md` |
| Raw per-pair predictions | not in git: `preds_*.csv`, `task8*/`, `task9/`, `task11/`, `task13/`, `task14/` preds and curves (restore with `scripts/pipelines/pack_preds.sh unpack`) |


### Prediction files

The raw prediction CSVs (about 1.8 GB) are gitignored. They live as zstd tarballs in the private GitHub release `preds-archive`.
`scripts/pipelines/pack_preds.sh` rebuilds and uploads only the groups whose content changed (`status` shows which). On a fresh clone run
`scripts/pipelines/pack_preds.sh unpack` (needs the `gh` CLI logged in with access to the repo).

---

## 5. Google Colab

Colab cannot run everything here. The keyframes alone are a 174 GB archive (`frames/`), and the cached features add about 2.8 GB. Feature extraction, the VLM baseline and the blackout re-extraction all read those frames.

---

## 6. Further analysis: why it works and where it fails

Task 13 asked *why*, after `results/eval.md` had shown *what* is hard. It ran on DINO v1 features (the headline family at the time) and was rerun on DINOv3
in task 14 (`results/task14/v3/task13/`, in those tables `dino` means DINOv3). Test numbers are descriptive only, nothing was chosen on them, and many contrasts
are read without correction. Each item below gives the DINO v1 result first, then what changed with DINOv3. Source: `results/further_<item>.md` and its
`_readings.md`; the DINOv3 numbers are in `results/NOTES.md`, section "Task 14".

### In short

- **Why it works.** The MLP learns *which* feature dimensions must agree, which a cosine with equal weights cannot express (A1, A2), and it uses color as well as
  structure (A1, B4). The scene signal sits in the frame around the people: background color alone is far too weak (D1), and structure (walls, floors, buildings)
  holds more than an equal area elsewhere for DINOv3 (D3).
- **What stops it.** The label is a story segment, not a place: a shared place type or a shared character makes different scenes look alike, and a cut to a
  different person inside one scene looks like a new scene (B3). Long scenes are hard (B2). Color-different same-scene pairs fail because they share little
  content, and grayscale makes them worse, not better (B4). Some errors are label doubt: where both annotators contradict the label, the models side with them (C2).
- **What does not help.** Calibration per movie (B1: there is no cross-movie scale problem). **What does:** a stronger encoder (DINOv3), more labeled movies, and
  combining models whose errors differ (C1).

### A. What the MLP learns

| # | Question | Answer (DINO v1, task 13) | With DINOv3 (task 14) |
|---|---|---|---|
| A1 | Does the MLP add anything beyond cosine and color? | Yes. A logistic regression on cosine + histogram similarity loses to the MLP: DINO `_fb` +0.035 [+0.028, +0.042] balanced accuracy, Qwen `_fb` +0.046, DINO+CLIP `_fb` +0.041. Color adds to cosine (+0.028 for DINO), and its LR weight is as large as the cosine weight. Exception: CLIP `_fb` ties its LR (+0.002), its center crop leaves little beyond cosine and color. | Same reading, larger gap: DINOv3 `_fb` +0.047 [+0.040, +0.055], DINOv3+CLIP `_fb` +0.051. |
| A2 | Which input channel does it use? | The product `f(a)*f(b)` carries almost all of it: product only loses 0.001 to 0.007 on test, the absolute difference only 0.021 to 0.028. The MLP is a learned weighting of per-dimension agreement. | Same: product only -0.009, difference only -0.025 (DINOv3 `_fb`). |
| A3 | How much of each feature is movie, scene, shot? | The movie share is modest: DINO 0.073, place 0.089, CLIP and Qwen 0.163 to 0.187. About half or more is shot-to-shot variation inside a scene (0.483 to 0.579). So the overfitting is to the train movies' particular scenes and shots, not to a large movie component. The movie share follows the other-movie cost of centering, not its gain. | DINOv3 (`task14/v3/task13/further_a3.md`, unit length): movie 0.078 (DINO v1 0.073), still the smallest of the families (Qwen 0.163, CLIP 0.177, CLIP full 0.187, place 0.089). Scene structure above chance 0.191 (v1 0.170), now above Qwen (0.188) and CLIP (0.156), below place (0.207); shot residual 0.553 (v1 0.579). Same reading: no large movie component, so the overfit is to particular scenes and shots. CLIP, CLIP full, Qwen and place are the same features as before. |
| A4 | Why is CLIP weaker than DINO even untrained? | CLIP's cosine separates scenes worse at both tiers (neighbor AUC 0.680 against 0.716, far 0.715 against 0.750, also in d'). The center crop explains more than half: on the full frame the gap shrinks to -0.016 and -0.013. Against other movies the order flips (CLIP 0.873, DINO 0.839): CLIP and Qwen tell movies apart, DINO tells scenes apart inside a movie. | Next to DINOv3 the crop no longer matters inside DINOv3+CLIP (+0.002 / -0.001, task 14). |

### B. Why pairs fail

| # | Question | Answer (DINO v1, task 13) | With DINOv3 (task 14) |
|---|---|---|---|
| B1 | Is part of the error a cross-movie scale problem? | No. Mean per-movie AUC minus pooled AUC is -0.003 to +0.005 for every model, and a per-movie cutoff (an oracle that uses test labels) changes balanced accuracy by -0.005 to +0.002. Movies do differ in difficulty (per-movie balanced accuracy sd 0.033 to 0.046). Centering helps inside movies, not as a scale fix. | Same (-0.003 to +0.005). |
| B2 | Which movies are hard? | Movies with long scenes, on both splits: Spearman rho of per-movie balanced accuracy with mean scene length -0.474 test / -0.540 val (Qwen `_fb`), -0.480 / -0.553 (DINO+CLIP `_fb`). People share is weaker evidence (positive on test for all three models, on val only partly). No relation for color diversity, saturation, dark shots, runtime or rating; year does not replicate; Action and Drama differences follow scene length. | Same: rho -0.434 test, -0.475 val (DINOv3+CLIP `_fb`); people share now replicates (+0.326 / +0.351). |
| B3 | How much of the hard-negative problem is "same place, different scene"? | Much of it. On neighbor negatives in the 25 tagged test movies, a shared place tag raises the false-same rate inside color bins by +0.152 to +0.235 for the learned models and +0.191 for the VLM (DINO cosine +0.077). A shared character raises it most for CLIP (+0.269 to +0.300) and the VLM (+0.303), about half as much for DINO (+0.122 to +0.128). Mirror image: same-scene pairs showing different people (shot and reverse shot) are missed more (VLM -0.314, DINO MLPs -0.132 to -0.151). Caveat: coarse tags, cast only for named people. | Shared character: DINOv3 `_fb` +0.117, VLM +0.303, CLIP `_fb` +0.269; shared place tag DINOv3 `_fb` +0.231, VLM +0.191. |
| B4 | Are the features color-bound? | Color is signal, not only a lure: on grayscale frames every scorer loses (retrained DINO `_fb` -0.025 [-0.029, -0.020], CLIP full `_fb` -0.018). Grayscale does not rescue the color-different positives: ranking inside the lowest color bin gets worse (AUC -0.045 for retrained DINO `_fb`). The low recall there is missing shared content, not a color bias. | Grayscale costs a retrained DINOv3 `_fb` 0.016. |

### C. Models and the ceiling

| # | Question | Answer (DINO v1, task 13) | With DINOv3 (task 14) |
|---|---|---|---|
| C1 | Do the zero-shot VLM and the MLP fail on the same pairs? | Partly. Qwen `_fb` and the VLM are both wrong on 5,406 of 33,268 test pairs, 0.468 of the pairs where either is wrong. The MLPs are right more often on positives, the VLM on negatives. A combiner fitted on val reaches 0.767, +0.020 [+0.016, +0.025] over the best single model; most of it comes from combining the two MLPs, the VLM adds +0.003. | VLM 4B + Qwen `_fb` + DINOv3+CLIP `_fb`: 0.781, +0.014 [+0.010, +0.017] over DINOv3+CLIP `_fb`; 0.791 on three keyframes. |
| C2 | Is the plateau label noise? | Partly. On the 54 human-check items both annotators got right, the models are right on 0.889 to 0.926; on the 12 items where both annotators contradict the label (9 labeled same scene), all three models agree with the label on only 2. The models side with the people. Tiny cells, descriptive only. | DINOv3+CLIP `_fb`: 50/54 and 1/12. |
| C3 | Does CLIP's center crop hurt? | Yes for CLIP alone: the full frame adds +0.018 to +0.027 (task 11). | Not inside DINOv3+CLIP (A4). |
| C4 | Would more training movies help? | Yes: +0.005 to +0.010 AUC per doubling of train movies, not flattened (task 11). More shots of the same movies add only +0.002 to +0.003 AUC. | +0.005 to +0.007 per doubling for the DINOv3 families. |

### D. Blackout follow-ups

| # | Question | Answer (DINO v1, task 13) | With DINOv3 (task 14) |
|---|---|---|---|
| D1 | Is the background signal just color? | No. On the 25,036 test pairs with people in both shots, the background-only histogram reaches 0.666 against 0.694 for the whole frame and 0.678 for people only, far below the learned models (0.746 to 0.751). Brightness alone 0.609. Costume and lighting separate errors only weakly inside color bins. | Not rerun. |
| D2 | Does the background carry the movie's look or the place? | People carry movie identity, the rest of the frame the scene. For CLIP full frame, Qwen and DINO+CLIP, blacking out people lowers the movie AUC (far against other-movie negatives) more than the moved mask (-0.016 to -0.026); after retraining it costs the scene AUC less. DINO is the exception (smallest movie share, A3). | Same for CLIP, Qwen and DINOv3+CLIP (-0.010 to -0.026), not for DINOv3 alone. |
| D3 | Which regions carry the signal? | SegFormer-B2 (ADE20K classes in four groups) masks for DINO `_fb`, each against the same mask moved: after retraining no group holds more than an equal area (structure +0.005 AUC, nature -0.001, objects -0.001), and people hold less (+0.010 AUC). Absolute losses follow area. | Changes: structure now holds more than an equal area (retrained -0.010 balanced accuracy and AUC) and the people effect is gone (-0.004). DINOv3+CLIP the same (structure -0.006). CLIP full frame keeps the DINO v1 pattern (people +0.017). |

**The 8B (task 16).** The items A1, A2, B1, B3, C2 and the color lure were rerun with the 8B in place of the 2B (`results/qwen8b/task13/`, `false_same_color_8b.md`, the table in
[Task 16](#task-16-the-8b-through-the-2b-analyses)) and read the same way: the MLP beats a cosine + color regression (+0.039), the product channel carries it, there is no cross-movie
scale problem, a shared place tag or shared cast raises false-same errors, and the models side with the annotators where both contradict the label. A3, A4, B2, D1 and D2 were run for the 8B as well
(same files, table in Task 16): the 8B has less movie identity than the 2B (movie share 0.113 against 0.163) and the people carry it (D2 -0.013 [-0.024, -0.002]). D3 (region masks) was not rerun for the 8B.

**Color lure** (`results/false_same_color.md`, 17 models): every model's false-same errors are more color-similar than its correct negatives (neighbor AUC 0.623 to 0.717),
but that ordering follows how strongly each model's score correlates with color. Informative are the VLM (DINO-level AUC at low correlation) and the histogram baseline,
which is right on 0.41 to 0.66 of each model's errors.

---

## 7. Glossary of names used in files

| Name | Meaning |
|---|---|
| plain | the frozen task 6 setting: 20 epochs, fixed train pairs |
| `_fb` | fallback setting: 100 epochs, fresh train pairs each epoch, feature noise 0.5. The final models. |
| `_fbc` | `_fb` plus per-movie feature centering. Transductive (uses unlabeled test-movie shots), ablation only. |
| `dino` | DINO ViT-B/16 (v1), the DINO family until task 14 |
| `dinov3` | DINOv3 ViT-B/16, the DINO family from task 14 on |
| `dino_clip`, `dinov3_clip` | the concat models: DINO (or DINOv3) and CLIP features together |
| `clip_full` | CLIP on the full frame instead of its center crop |
| `qwen` | Qwen3-VL-Embedding-2B image features (2048-d) |
| `qwen8b` | Qwen3-VL-Embedding-8B image features (4096-d), own int8 weights |
| `place` | the provided MovieNet place features (2048-d), 98 movies |
| `vlm`, `vlm4b` | zero-shot Qwen3-VL-2B-Instruct and Qwen3-VL-4B-Instruct |
| `_kf3` | the three keyframes of each shot (features or VLM scores averaged) instead of `img_1` |
| `ens3` | logistic-regression ensemble of the VLM, DINOv3+CLIP `_fb` and Qwen `_fb`, fitted on val |
| tier | the negative type: `neighbor`, `far`, `other_movie` |
| main | the balanced main pair set (`main=1` in `pairs.csv`), excludes `other_movie` |
| pretrained (`pre_*`) | a model trained on original frames, scored on altered (blacked-out) frames |
| retrained (`re_*`) | a model trained and scored on altered frames |
| `person`, `largest`, `keep` | blackout modes: all people black, only the largest person black, only people kept |
| `*_shift`, `random` | blackout controls: the same mask moved by a random offset (exact area), or random boxes of the same sizes (a little less area) |
| `t8`, `t8b`, `t8q` | run tags of the blackout experiments (task 8, 8b DINO and CLIP, 8b Qwen) |
| seed ensemble | the mean logit over 5 seeds, the unit every result table reports |
