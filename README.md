# Same-scene detection on MovieNet keyframes

CS670 course project (UMass Amherst). Given two shots from one movie, decide whether they belong to the same scene.
Each shot is its middle keyframe, turned into a frozen DINO, CLIP or Qwen3-VL-Embedding feature, and a small MLP on
order-free pair features predicts P(same scene). The analysis is the main deliverable: what makes it work, and what stops it.

**Where things stand:** tasks 0 to 12 are done: pipeline, baselines, learned models, sliced evaluation, person blackout, retrieval,
human check, error analysis, the task 11 follow-ups and a base report (`report/report.md`). Best learned model (Qwen embeddings, test):
0.751 balanced accuracy, 0.828 ROC-AUC, above the zero-shot Qwen3-VL-2B baseline (0.739 / 0.816) and far above random (0.50); with
three keyframes per shot it reaches 0.762. Missing: task 13 (further analysis, section 6) and folding tasks 11 and 13 into the report.

**Read first:** [section 2](#2-current-progress) for results, `results/eval.md` for the full sliced tables, `results/NOTES.md`
for decisions and surprises, `tasks.md` for the task-by-task log.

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
pairs only. Sources: `results/eval.md` (assembled), `results/eval_before.md`, `results/eval_after.md`.

### Results

| Model | Bal. acc. | AUC | Note |
|---|---|---|---|
| Random | 0.499 | 0.499 | sanity |
| Cosine similarity, DINO | 0.673 | 0.733 | cutoff tuned on val |
| Cosine similarity, CLIP | 0.645 | 0.698 | |
| Color histogram (HSV) | 0.680 | 0.742 | beats untrained DINO cosine |
| Zero-shot Qwen3-VL-2B-Instruct | 0.739 | 0.816 | score = logit yes minus logit no, both frame orders |
| MLP on DINO (plain) | 0.727 | 0.803 | |
| MLP on CLIP (plain) | 0.685 | 0.758 | |
| MLP on DINO+CLIP (plain) | 0.735 | 0.813 | |
| MLP on Qwen embeddings (plain) | 0.734 | 0.812 | |
| MLP on place features (plain) | 0.703 | 0.775 | only 98 movies, own pairs |
| MLP DINO, `_fb` | 0.737 | 0.815 | fresh train pairs + noise 0.5 |
| MLP CLIP, `_fb` | 0.700 | 0.773 | |
| MLP DINO+CLIP, `_fb` | 0.746 | 0.826 | |
| **MLP Qwen embeddings, `_fb`** | **0.751** | **0.828** | best so far |

Against the zero-shot VLM (paired on identical pairs, balanced accuracy): Qwen `_fb` +0.013 [+0.007, +0.019], DINO+CLIP `_fb`
+0.007 [+0.000, +0.015], DINO `_fb` -0.002 (a tie). So the learned models now pass the VLM, narrowly. Before the fallbacks they only tied it.
`_fbc` (per-movie centering, transductive ablation) adds +0.002 to +0.016, on far negatives only.

### What we found

- **Neighbor-scene negatives are the hardest tier.** Adjacent scenes often share a location and lighting.
- **Recall falls with distance inside a scene:** about 0.2 across the gap bins, and by 0.09 to 0.13 with scene length.
- **Color change is the biggest failure:** when the two frames differ strongly in color (histogram similarity below 0.3), recall is 0.538 for Qwen and 0.392 for DINO.
- **Near-identical different-scene pairs explain little:** dropping them gains at most 0.01 at any cutoff of the sweep.
- **Shot scale:** wide-against-close-up is the lowest cell for every model (with detector boxes, 79% of test pairs). Pairs with many people on both shots are easiest for Qwen and the VLM.
- **Person blackout (task 8, 8b):** blacking out people costs a pretrained model 0.089 to 0.126 balanced accuracy and a retrained one 0.035 to 0.055.
  With an exact area-matched control (the same mask moved elsewhere), retrained DINO, DINO+CLIP and Qwen lose *less* when people are removed than
  when the moved mask is removed (AUC difference +0.011 to +0.025), CLIP shows no difference. So the background carries more same-scene
  signal than the people region. This revised an earlier "no person-specific cost" reading, see `results/blackout_b.md`.
- **The MLP overfits to movie style:** train AUC reaches 0.91 to 1.00 while val and test stay near 0.75 to 0.81. Fallbacks help a little, none fixes a specific failure mode.
- **Retrieval (task 9, `results/retrieval.md`):** whole-movie pool, 6,400 anchors. DINO+CLIP `_fb` mAP 0.338 / hit@1 0.748, Qwen `_fb` 0.311 / 0.690,
  random 0.039 / 0.037, temporal reference 0.836 / 0.940. A person called 19 of 40 retrieval failures the same scene.
- **Human check (task 10, `results/human_check/scores.md`):** two annotators on 100 test pairs, kappa 0.757. On the same 75 items: annotators 0.747 and 0.813,
  Qwen `_fb` 0.760, DINO+CLIP `_fb` 0.747, VLM 0.707, a tie at that sample size. Blind recheck of 50 errors: the rater's scene answer is opposite to the label on 16 of 40 errors against 2 of 23 controls.
- **Follow-ups (task 11, `results/task11.md`):** CLIP on the full frame gains +0.018 to +0.027 (its center crop caused most of the DINO-CLIP gap); same-story neighbor negatives cost the
  learned models and the VLM 0.051 to 0.072; each doubling of train movies adds +0.005 to +0.010 AUC (not flattened); three keyframes per shot add +0.008 to +0.014 for every scorer;
  50% resolution changes nothing; fresh pairs from all train shots add only +0.002 to +0.003 AUC.

### Done and missing

| Task | Status | Main files |
|---|---|---|
| 0 to 3b: setup, data audit, example grid, pairs, pilot | done | `results/data_audit.md`, `data/pairs.csv` |
| 4: feature extraction (DINO, CLIP, Qwen, place) | done | `features/` (not in git), `scripts/extract_features.py` |
| 5, 5b: untrained and zero-shot VLM baselines | done | `results/baselines.csv`, `results/vlm_baseline.csv` |
| 6: learned models, tuning, fallbacks | done | `results/task6_*summary.csv`, `results/NOTES.md` |
| 7a, 7b: evaluation, slices, before and after | done | `results/eval.md`, `results/eval_det_slices.md` |
| 8, 8b: person blackout, area-matched controls, Qwen blackout | done | `results/blackout*.md` |
| 9: retrieval version (recall@k, mAP), failure analysis | done | `results/retrieval.md`, `retrieval_scene.md`, `retrieval_failures/` |
| 10: human check (2 annotators, 100 pairs) | done | `results/human_check/scores.md` |
| 10: error analysis, blind recheck, color lure | done | `results/error_analysis.md`, `error_analysis/recheck/scores.md`, `false_same_color.md` |
| 11: follow-ups (CLIP full frame, story, learning curve, 3 keyframes, lower resolution, all train shots) | done (Colab fallback optional, not built) | `results/task11.md`, `learning_curve.csv` |
| 12: final figures, numbers for the proposal, base report | done | `report/report.md`, `report/figures/`, `results/proposal_numbers.md` |
| 13: further analysis (section 6) | not started | `tasks.md` |

### Next steps

1. **Further analysis (task 13)** of why it works and where it fails (section 6).
2. **Report:** fold tasks 11 and 13 into `report/report.md` (its CLIP statements change: the crop caused most of the gap), then run
   `scripts/check_task12.py --root . --report report/report.md`.
3. **Proposal doc:** record the plan changes (5 seeds instead of 3, VLM and Qwen baselines, fallbacks, boxes on all 3 keyframes).

### Open questions

- Which model is the headline? Rule: highest val AUC, a gap under 0.005 is a tie that goes to the cheaper model. On three keyframes Qwen `_fb` 0.8432 against
  DINO+CLIP `_fb` 0.8408 is a tie, so the rule points to DINO+CLIP; the write-up still names Qwen `_fb` until the owner decides.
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
- *Frozen features, small MLP.* This isolates what the features already encode and keeps training to seconds per run. Features: DINO ViT-B/16, CLIP ViT-B/16, Qwen3-VL-Embedding-2B (instructor request), and the provided place features (optional, 98 movies).
- *Cosine and color-histogram baselines.* The histogram baseline (0.680) matches untrained DINO, so a learned model has to clearly beat it to show it adds anything beyond color.
- *Zero-shot Qwen3-VL-2B baseline (instructor request).* The strongest non-trained comparison. Both frame orders averaged because order changes the score (the two orders correlate at 0.842).
- *Near-identical different-scene pairs flagged with color histograms, as a sweep (0.60 to 0.95).* Color is not the feature under test, and one cutoff chosen on test would be cherry-picking.

**Learned models**
- *Order-free pair features `[f(a)*f(b), |f(a)-f(b)|]`, standardized with train statistics.* Symmetric by construction (checked exactly). Without standardization the net stalls.
- *Hyperparameters tuned on validation only, then frozen* (hidden 256, dropout 0.5, lr 1e-4, wd 0.1, 20 epochs). The grid is flat (val AUC spread 0.0009), so the choice barely matters. Test was never used for any choice.
- *5 seeds instead of the proposal's 3,* chosen with the user because early stopping makes single runs seed dependent. Reported as a 5-seed ensemble, CIs by resampling movies (1,000 resamples).
- *Fallbacks for overfitting (`_fb`, `_fbc`):* the MLP memorizes train movies, so we tried feature noise, fresh train pairs each epoch, and per-movie centering, screened on DINO by validation AUC. `_fb` (fresh pairs + noise) is the final setting. `_fbc` also centers per movie using unlabeled test-movie shots, so it is transductive and reported only as an ablation.

**Evaluation**
- *Sliced evaluation:* tier, gap inside the scene, scene length, color similarity, near-identical negatives, shot scale, people count. The aim is to show *where* it fails, not only the overall number.
- *Shot scale from person boxes (largest box share of the frame, cut at train terciles).* MovieNet boxes cover only 27% of pairs, so we ran a Faster R-CNN detector on every shot to cover 79%. Two earlier readings changed because of it.
- *Paired contrasts with movie-level bootstrap* between slice cells, because separate CIs of cells that hold different pairs say nothing about the gap.

**Person blackout ablation**
- *Do people carry the signal?* Remove people from every frame, re-extract, and compare a pretrained and a retrained model, each against a control that removes a region of the same area.
- *First control was too weak* (5 points less area), so we added exact area-matched controls (the same mask moved), a largest-person-only mode, and a keep-only-people mode. That changed the conclusion for DINO-based models and Qwen.

**Engineering choices forced by the hardware** (details in `CLAUDE.md` and `results/NOTES.md`): the movienet interpreter only, a 50% GPU memory cap, Qwen's Conv3d patch embedding run as a linear layer, `MIOPEN_FIND_MODE=FAST` for the detector.

---

## 4. Directory guide

```
README.md          this file
CLAUDE.md          instructions for the Claude Code assistant used on this project (rules, lessons); useful background, not required reading
tasks.md           the task list, ticked as done, with results under each item
list.v1.txt        the 1,100 movie ids (bare imdb ids)
scripts/           all code, every script takes its paths as arguments (docstrings have the usage)
data/              pairs.csv and the per-pair tables (histogram similarity, slice facts), audit table, pilot data
results/           tables, figures and notes
archives/          MANIFEST.txt (hashes of the prediction tarballs, which live in a GitHub release)
```

Not in git (ignored, see `.gitignore`): `frames/`, `annotation.v1/`, `place_feature/`, the MovieNet zips and JSON files, `features*/`,
`data/boxes/`, logs, the raw prediction CSVs, and `results/human_check/key.csv`.

### `scripts/` by stage

| Stage | Scripts |
|---|---|
| Data and pairs | `build_pairs.py`, `check_pairs.py`, `audit.py`, `pair_hist.py`, `pair_grid.py`, `example_grid.py`, `build_slices.py`, `extract_place_features.py`, `count_annotations.py` |
| Features | `extract_features.py` (dino, clip, qwen, with optional blackout masks), `check_features.py`, `run_task4.sh` |
| Baselines | `baselines.py`, `vlm_baseline.py` (+ `run_task5b.sh`), `make_baseline_preds.py` |
| Learned models | `train_pair_mlp.py`, `tune_pair_mlp.py`, `tune_fallbacks.py`, `check_task6.py` |
| Evaluation | `evaluate.py`, `eval_report.py`, `eval_compare.py`, `eval_slice_contrast.py`, `eval_det_slices.py` |
| Person blackout | `detect_people.py`, `compare_boxes.py`, `blackout.py`, `eval_blackout.py`, `blackout_report.py`, `run_task8.sh`, `run_task8b.sh` |
| Retrieval | `build_retrieval_pool.py`, `run_task9.sh`, `retrieval.py`, `retrieval_failures.py`, `failures_dup_check.py` |
| Human check and errors | `make_human_sheet.py`, `score_human_check.py`, `error_sample.py`, `error_report.py`, `make_recheck_sheet.py`, `score_recheck.py`, `false_same_color.py` |
| Follow-ups (task 11) | `run_task11.sh`, `story_slices.py`, `learning_curve.py`, `mean_keyframes.py`, `task11_report.py`, `clip_crop_area.py` |
| Write-up | `make_figures.py`, `proposal_numbers.py`, `check_task12.py` (every number in the report traces to a results file) |
| Housekeeping | `pack_preds.sh` (pack and upload prediction CSVs, see below), `selfcheck.py` (sampler rules, headline cells, trainer checks), `test_qwen_embed.py`, `test_qwen_instruct.py` (smoke tests) |

### `results/` by purpose

| Looking for | Open |
|---|---|
| Final sliced results, with a reading under every table | `eval.md` (built from `eval_before.md`, `eval_after.md`, `eval_before_after.md`, `eval_centering.md`) |
| Slices with detector boxes and paired contrasts | `eval_det_slices.md`, `slice_contrast.csv` |
| Person blackout | `blackout.md` (task 8), `blackout_b.md` (area-matched, largest, keep), `blackout_q.md` (Qwen), each with `*_readings.md` |
| Baselines and tuning | `baselines.csv`, `vlm_baseline.csv`, `tuning_dino.csv`, `tuning_fallbacks_dino*.csv`, `task6_*summary.csv` |
| Decisions, timings, surprises | `NOTES.md` |
| Data audit and example images | `data_audit.md`, `example_grid.png`, `pairs_grid_*.png` |
| Human labeling sheets and scores | `human_check/sheet_a.html`, `sheet_b.html`, `human_check/scores.md` |
| Retrieval | `retrieval.md`, `retrieval_scene.md`, `retrieval_failures/` |
| Error analysis | `error_analysis.md`, `error_analysis/recheck/scores.md`, `false_same_color.md` |
| Task 11 follow-ups | `task11.md` (tables with readings), `learning_curve.csv`, `task11/eval_*.csv` |
| Report and its numbers | `../report/report.md`, `proposal_numbers.md` |
| Raw per-pair predictions | not in git: `preds_*.csv`, `task8*/`, `task9/`, `task11/` preds and curves (restore with `scripts/pack_preds.sh unpack`) |


### Prediction files

The raw prediction CSVs (about 1.8 GB) are gitignored. They live as zstd tarballs in the private GitHub release `preds-archive`.
`scripts/pack_preds.sh` rebuilds and uploads only the groups whose content changed (`status` shows which). On a fresh clone run
`scripts/pack_preds.sh unpack` (needs the `gh` CLI logged in with access to the repo).

---

## 5. Google Colab

Google Colab is not plausible for running everything here because of the size of the dataset: the keyframes alone are a 174 GB archive (`frames/`), and the cached features add about 2.8 GB. Feature extraction, the VLM baseline and the blackout re-extraction all read those frames.

---

## 6. Further analysis: why it works and where it fails

Nothing in this section is done yet. The current results say *what* is hard (`results/eval.md`: negative tier, shot gap, scene length,
color similarity, shot scale, people count, near-identical negatives, before and after the fallbacks, centering, blackout). These analyses
ask *why*. Items marked **CPU** use only the existing predictions and cached features and take minutes. Items marked **GPU** need a re-extraction.
Choices must use validation, test numbers are descriptive only, and we should say which analyses were planned in advance because many contrasts are read without correction.

**Already known, so not repeated:** the MLP is close to linear in the pair features (logistic regression floor 0.7995 against 0.8031 val AUC for DINO,
`results/tuning_dino.csv`); centering lowers the shot-to-movie-mean cosine from 0.58 to 0.03; scenes over 200 shots hold only 0.3% of positives (244), so
they are not a major label-noise source.

### A. What the MLP learns

| # | Question | Analysis | Cost | What the outcome would mean |
|---|---|---|---|---|
| A1 | Does the MLP add anything beyond cosine and color? | Logistic regression on only the per-pair numbers available at prediction time (cosine of each family, histogram similarity) against the MLP, same pairs | CPU | If the MLP clearly wins, it uses information beyond similarity and color. If it ties, most of the learned gain over cosine (DINO 0.727 against 0.673) is a reweighting of similarity. |
| A2 | Which input channel does it use? | Train with only the product `f(a)*f(b)` and only `abs(f(a)-f(b))` | CPU | Product alone suggests "both shots share this feature", difference alone suggests "they differ in this feature". |
| A3 | How much of each feature family is the movie, the scene, the shot? | Variance decomposition of the features into movie, scene within movie, and shot | CPU | A large movie share explains the overfitting to movie style, why fresh pairs and centering help, and may explain why families differ. |
| A4 | Why is CLIP weaker than DINO even untrained (0.645 against 0.673)? | Within-scene against between-scene cosine distributions per tier, with an effect size (d-prime) per family | CPU | Shows whether the gap is separation quality or something else such as the crop (see C3). |

### B. Why pairs fail

| # | Question | Analysis | Cost | What the outcome would mean |
|---|---|---|---|---|
| B1 | Is part of the error a cross-movie scale problem? | Pooled AUC against the mean AUC within each movie, plus the spread of per-movie accuracy | CPU | Within-movie AUC much higher than pooled means the single global cutoff and score scale loses accuracy, which is what centering partly fixes. |
| B2 | Which kinds of movies are hard? | Per-movie accuracy against movie properties: color variance, black-and-white, scene count, mean scene length, people share, fraction of dark shots (`data/audit_movies.csv`, `data/pair_slices*.csv`), and the MovieNet metadata in `meta.v1.zip` (`meta/<imdb_id>.json`: genres, country, IMDb rating, runtime, director, and the release year in the title) | CPU | Names the movie types the model fails on. The metadata covers all 318 labeled movies (genres 318, runtime 318, rating 312, year parsed from the title for 311, range 1954 to 2014, mostly 1990 to 2009). Genres overlap (Drama 193 movies, Thriller 119, Action 90, down to Horror 20) and the test set has only 64 movies, so per-genre cells are small and need movie-level CIs. |
| B3 | How much of the hard-negative problem is "same place, different scene"? | On the 25 test movies with `place_tag`, split negatives into same-tag and different-tag and report accuracy on each, and positives with different tags | CPU | Quantifies the scene-versus-place mismatch directly. Caveat: only 25 test movies and the tags are coarse (one tag can cover different physical places). |
| B4 | Are the features color-bound? Recall drops to 0.392 (DINO) and 0.538 (Qwen) when color similarity is below 0.3 | Re-extract DINO and CLIP on grayscale or histogram-equalized frames, recompute recall by color-similarity bin | GPU, about 10 min per family | If recall in the low-color bin rises, the failure is lighting and grading, not the scene. If not, color is not the cause. |

### C. Models and the ceiling

| # | Question | Analysis | Cost | What the outcome would mean |
|---|---|---|---|---|
| C1 | Do the zero-shot VLM and the MLP fail on the same pairs? | Error overlap and McNemar on identical pairs, then a small combiner fitted on validation and applied to test | CPU | Different errors mean an ensemble should help. Overlapping errors point to label ambiguity. |
| C2 | What is the human ceiling? | When both label files are back: each annotator against the key, Cohen's kappa, can't-tell rate, model accuracy on pairs where the annotators agree against pairs where they do not, and the models on the same 100 pairs | needs the labels | Tells us whether the plateau near 0.75 is label noise. |
| C3 | Does CLIP's center crop hurt? | Rerun CLIP on the full frame (CLIP crops about 40% of a wide frame's width, DINO squashes the full frame) | GPU, about 10 min | Separates CLIP's semantics from the crop. Already listed in `tasks.md` item 11. |
| C4 | Would more training movies help? | Learning curve: train on 25%, 50%, 100% of the train movies, plus an extraction of all train shots for the fresh-pair fallback | CPU for the curve (features exist), GPU for all shots | A flat curve means a ceiling, a rising one means data is the limit. Both are in `tasks.md` item 11. |

### D. Blackout follow-ups

| # | Question | Analysis | Cost | What the outcome would mean |
|---|---|---|---|---|
| D1 | Is the background signal just color? | The color-histogram baseline on background-only against people-only frames (detector boxes exist in `data/boxes/`) | CPU, reads the frames | If the background histogram alone recovers most of the accuracy, the signal is background color and place, not semantics. |
| D2 | Does the background carry the movie's look or the place? | Same-movie against other-movie scores on the masked features (the `other_movie` tier is already in `pairs.csv`) | CPU | Separates movie style from place. |
| D3 | Which regions carry the signal, beyond "people"? | Mask by region type (sky, floor, walls) with a segmentation model | GPU, heavy, optional | Names what the background is made of. Only worth it if D1 and D2 are inconclusive. |

### Suggested order

1. **A1, B1 and C1 first.** All CPU, minutes each, and together they say whether the next effort should go into calibration, features, or accepting a label-noise ceiling.
2. **B3, A3, B2, D1** next, still CPU.
3. **B4, C3** (about 10 minutes of GPU each) and the learning curve (C4).
4. **C2** as soon as the two label files come back.

---

## 7. Glossary of names used in files

| Name | Meaning |
|---|---|
| plain | the frozen task 6 setting: 20 epochs, fixed train pairs |
| `_fb` | fallback setting: 100 epochs, fresh train pairs each epoch, feature noise 0.5. The final models. |
| `_fbc` | `_fb` plus per-movie feature centering. Transductive (uses unlabeled test-movie shots), ablation only. |
| `dino_clip` | the concat model: DINO and CLIP features together |
| `qwen` | Qwen3-VL-Embedding-2B image features (2048-d) |
| `place` | the provided MovieNet place features (2048-d), 98 movies |
| tier | the negative type: `neighbor`, `far`, `other_movie` |
| main | the balanced main pair set (`main=1` in `pairs.csv`), excludes `other_movie` |
| pretrained (`pre_*`) | a model trained on original frames, scored on altered (blacked-out) frames |
| retrained (`re_*`) | a model trained and scored on altered frames |
| `person`, `largest`, `keep` | blackout modes: all people black, only the largest person black, only people kept |
| `*_shift`, `random` | blackout controls: the same mask moved by a random offset (exact area), or random boxes of the same sizes (a little less area) |
| `t8`, `t8b`, `t8q` | run tags of the blackout experiments (task 8, 8b DINO and CLIP, 8b Qwen) |
| seed ensemble | the mean logit over 5 seeds, the unit every result table reports |
