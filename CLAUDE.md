# CLAUDE.md

Project: CS670 course project (UMass Amherst), owner Khang. Same-scene detection on MovieNet keyframes.
Work through `tasks.md` top to bottom. Tick items as they finish and note results under each item.

**Fresh session? Read these three things first:** (1) "Environment" below, above all the interpreter rule (bare `python3` froze
this PC); (2) "Status and plan" for where the work stands; (3) "Lessons" so a fixed bug is not hit again. Then `tasks.md`.

## The task in one paragraph

Given two shots from one movie, decide whether they belong to the same scene. Order and time gap do not matter.
Each shot is its middle keyframe, turned into a frozen DINO or CLIP feature. A small MLP on order-free pair
features predicts P(same scene). The analysis is the main deliverable: if it works, show what makes it work;
if it fails, show what stops it. Larger use case: matching photos or screenshots to the same place.

## Data layout (read-only, never modify or delete raw data)

Project root: `/home/jerry/Work/CS670/Project`. Everything below is relative to it.

- Annotations: `annotation.v1/annotation/<imdb_id>.json` (and `annotation.v1/movie_overview.csv`, one row per file)
- Movie list: `list.v1.txt`, one bare imdb id per line (1,100 lines, e.g. `tt0032138`, no index column)
- Official split: `movie1K.split.v1.json`. Keys `train` (660), `val` (220), `test` (220) and `full` (1,100)
  are lists of imdb ids.
- Keyframes: `frames/<imdb_id>/shot_XXXX_img_N.jpg`. 240P (about 397x240), N in 0..2, XXXX is the 0-based shot index.
  Use `img_1` (middle) as the shot image.
- Place features (optional third feature family): `place_feature/place_feat/<imdb_id>.pkl`, extracted from
  `movie1K.place_feature.v1.zip` (the zip is truncated: 261 pickles, 260 loadable, `tt0109686` is cut off, only 98 of the
  318 scene-labeled movies are covered; loadable ids in `data/place_feature_movies.txt`). One pickle per movie, a dict `{'0000': float32[2048], ...}`
  keyed by 4-digit shot index (non-negative values, probably a ResNet-50 pooled place feature). Pickles can run code:
  load them only with a restricted unpickler that allows numpy `_reconstruct`, `ndarray`, `dtype` and nothing else,
  and run Python with `-I`.
- Other files you can ignore: `Backup Data/` (original OpenDataLab download without keyframes), the `*.zip` archives
  (`frames.zip` is the 174 GB backup of `frames/`), audio features, scripts, subtitles, posters, trailers.
- Never run recursive `grep`, `find` or `du` over the project root or `frames/` (hundreds of GB, millions of files).
  Name the movie folder you want.
- Do not download full movies. They are restricted and not needed.
- Cached features exist only for shots that appear in `data/pairs.csv` (183,305 vectors per family, 318 movies; place: 98 movies).
  Anything that resamples pairs (task 6 fallback b) can only recombine those shots. More shots need a new extraction.

Annotation JSON keys: `imdb_id`, `cast`, `scene`, `story`, `cinematic_style`.

- `scene`: list of `{id, shot: [start, end), frame: [f0, f1], place_tag, action_tag}`. The shot range is half-open and
  0-based, ranges are contiguous, and each labeled shot is in exactly one scene (the last shot of tt0047396 has no scene). `place_tag` and `action_tag` were null in the
  sample movie.
- `cast`: list of `{id, shot_idx, img_idx, resolution: [w, h], body: {bbox: [x1,y1,x2,y2]}, pid, ...}`. `shot_idx` is 0-based
  like the frames (verified, task 0). The last shot of a movie can have no scene label.
  CORRECTED (task 7, 2026-11-28): each box carries its own `resolution` (992x720 in some movies, 1329x720 in others), so the
  share of the frame is `box area / (w * h)` of THAT resolution, no rescaling to 240P needed. Boxes exist on ALL THREE keyframes of a
  shot (`img_idx` 0, 1, 2), not on one, so use `img_idx == 1` to describe exactly the frame the models see. A shot without an
  `img_1` box means unknown, not "no person". Only 27% of main pairs (test 9,151) have `img_1` boxes on both shots. Person boxes
  are large (median share 0.39 to 0.42), so shot scale is cut at terciles of the TRAIN pair rows (0.291, 0.490; pair-weighted, an anchor counts twice,
  unique-shot terciles 0.299, 0.496), not at fixed values.
- `story`: coarser segments with descriptions. Optional, not used by default.
- `cinematic_style`: shot-scale labels, almost never present for scene-labeled movies (14 of 318).

Known counts (1,100-movie list): 318 movies with scene labels, 247 of them with boxes, 14 with shot-scale labels.
Sample movie tt0047396: 123 scenes, 792 shots, 54 single-shot scenes, median 2 shots per scene, max 60.
Shot 0 is often black.

## Environment

- Omarchy (Arch Linux), AMD RX 9070 XT (RDNA4, gfx1201, 16 GB) with ROCm. Conda env `movienet`, Python 3.12.
  PyTorch comes from AMD's pip index `https://repo.amd.com/rocm/whl/gfx120X-all/` (bundles ROCm, so the system ROCm
  version does not matter). Install torch with pip inside the env, never with `conda install` (conda pulls a CUDA build).
- PyTorch is the ROCm build. Devices still show up as `cuda` (`torch.cuda.is_available()` is True, `torch.version.hip` is set).
  Never `pip install torch` from the default index (that pulls a CUDA build and breaks the env).
- **ALWAYS run Python as `/home/jerry/miniconda3/envs/movienet/bin/python -I ...` (full path), never bare `python3`.** Bare
  `python3` is `/usr/bin/python3` (Python 3.14, Arch `python-pytorch-rocm` 2.14.1 on system ROCm 7.2.4 under `/opt/rocm`). On
  2026-11-28 it segfaulted in `/opt/rocm/lib/libhsa-runtime64.so.1.18.0` and then froze the whole PC (grey screen; the journal just
  stops, no amdgpu error) while starting the task 6 tuning grid. The system stack is the likely cause, not proven. The movienet
  interpreter (torch `2.11.0+rocm7.13.0`, ROCm as pip packages `rocm_sdk_core` in its site-packages, `LD_LIBRARY_PATH` empty, its
  own `libhsa` found in `_rocm_sdk_core/lib`) ran hours of extraction, grids and training with no freeze. Sanity check before any
  GPU job: `/home/jerry/miniconda3/envs/movienet/bin/python -I -c "import torch;print(torch.__version__)"` prints `2.11.0+rocm7.13.0`.
  (The user also updated `linux-omarchy` 7.2.15-1 to 7.2.15-4 the same day. `conda activate` is not needed with the full path.)
- GPU memory: UPDATED 2026-12-05 for task 16 (8B parity runs): the cap may be lifted, target 14.0 to 14.5 GB TOTAL per rocm-smi, never above, set in a pilot.
  UPDATED 2026-12-03, the user allows raising the 50% cap when a job needs it, as long as TOTAL VRAM (`rocm-smi --showmeminfo vram`, desktop
  included) stays well below 16 GB; check it during the pilot, and run no second GPU job next to a raised-cap one (Qwen3-VL-4B at 0.75: 13.0 GB total; Embedding-8B int8 at 0.7: 13.5 GB total).
  Earlier rule, still the default: the user's limit is 10 to 12 GB of the 16 GB (a full card crashed the GPU twice before this). `prepare()` in
  `scripts/models/train_pair_mlp.py` caps PyTorch at 50% (`torch.cuda.set_per_process_memory_fraction(0.5)`, about 8 GiB). MLP training
  peaks at 2.2 GiB. Any NEW GPU script (task 8 blackout re-extraction, detector) must set the same cap and be tried on a few
  batches first. Fallbacks if the GPU hangs again: Google Colab (features about 2.8 GB: dino 540 MB, clip 361 MB, qwen 1.5 GB,
  place 399 MB, plus `data/pairs.csv` and the training scripts; check the MovieNet license before uploading derived features)
  or CPU (estimated 2 to 5 s per epoch for the MLP, never measured). The Colab tars were never built.
- Background jobs: never put `&` or `nohup` inside a command passed to Bash with `run_in_background` (the wrapper returns at once
  and the harness reports it finished). Run the real command in the foreground of a background Bash call and wait for its
  notification. A job started in a session dies with the session, so every long script must be resumable.
- Use transformers for everything: DINO (`facebook/dino-vitb16`), CLIP (`openai/clip-vit-base-patch16`),
  Qwen3-VL-2B-Instruct, Qwen3-VL-Embedding-2B. Use `attn_implementation="sdpa"`. Do not install flash-attn,
  bitsandbytes or vllm (poor or fiddly ROCm support). Use the torchvision Faster R-CNN for person detection.
- Qwen models are already downloaded: `/home/jerry/models/Qwen3-VL-2B-Instruct` and
  `/home/jerry/models/Qwen3-VL-Embedding-2B`. Load them from those paths with `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1`
  and never download. Both run in bf16 with sdpa on the GPU (about 4.1 GiB peak, tested with `scripts/test_qwen_*.py`).
  The embedding model is used through its bundled `scripts/qwen3_vl_embedding.py` (`Qwen3VLEmbedder`, last-token pooling,
  2048-d, load with `dtype=torch.bfloat16`). It normalizes in bf16, so re-normalize in fp32 at use time. The first GPU
  call is slow (about 25 s kernel warmup), so warm up once before timing.
- Extra packages: transformers>=4.57, qwen-vl-utils>=0.0.14, accelerate, safetensors, huggingface_hub, numpy, scipy,
  pandas, scikit-learn, matplotlib, pillow, tqdm. HSV histograms with Pillow and numpy (no OpenCV needed).

## Experiment rules (these come from the proposal, do not drift)

- Positive pair: two different shots of one scene. Scenes need at least 2 shots.
- Negative pair: same anchor plus a shot from another scene. Tiers: `neighbor` (scene i-1 or i+1), `far`
  (same movie, non-adjacent), `other_movie` (reference only, `main=0`, never in training or the main score).
- Balanced 1:1, chance is 50%. Cap pairs per scene (default 4) and per movie (default 300 groups).
- Split by whole movie, never by pair or scene. Use the official split (`--split-json movie1K.split.v1.json`): of the 318
  scene-labeled movies, 190 are train, 64 val, 64 test (boxes: 146, 51, 50).
- Features are frozen. DINO ViT-B/16 and CLIP ViT-B/16 by default. Record any change in `results/NOTES.md`.
- Model: `sigmoid(MLP([f(a) * f(b), |f(a) - f(b)|]))`. Same MLP size and hyperparameters for DINO, CLIP and
  concatenation. Tune on validation movies only. Never tune on test. The pair features are standardized with train-pair
  statistics (without that the net stalls). Frozen setting after the task 6 grid (flat, spread 0.0009 AUC): hidden 256,
  dropout 0.5, lr 1e-4, wd 0.1, batch 256, 20 epochs, epoch chosen by val AUC. Task 6 fallbacks (a) feature noise/dropout,
  (b) fresh train pairs each epoch, (c) per-movie centering are selected on val AUC only, (c) is always a separate ablation.
- Extra baselines from the instructor: (1) zero-shot VLM, Qwen3-VL-2B-Instruct shown both frames and asked whether they come
  from the same scene (score = logit yes minus logit no, both frame orders, fixed test subsample); (2) Qwen3-VL-Embedding-2B
  features (2048-d) as another frozen feature family, if it runs. Skip either and say why if the GPU cannot run it.
- Cache features per movie so training never re-reads frames. Do a small pilot (10 movies) before full runs.
- Optional third family: the provided place features (2048-d), same pair MLP and cosine rule, as a check on whether features built for places beat generic ones. Report movie coverage if the zip is incomplete.
- Baselines: random, thresholded cosine similarity (DINO, CLIP, cutoff tuned on val), color histogram with the same
  rule, learned MLP on DINO, CLIP, concat.
- Report: balanced accuracy and ROC-AUC, bootstrap CIs by resampling movies, 5 seeds (the proposal says 3, the user chose 5), paired differences on identical
  pairs. Always give the breakdown, not just the overall number. `scripts/evaluation/evaluate.py` scores each family as the mean logit of its
  5 seeds (labelled as a seed ensemble, seed sd is only 0.0003 to 0.0006 AUC), cutoff = max balanced accuracy on VAL pairs, applied
  to test. Never pick a model, cutoff, bin or fallback by test numbers. Val-split diagnostics (`--split val --boot 0`) are what
  guide choices. Readings under tables must quote the cells of the generated table (see Lessons).
- Flag near-identical different-scene pairs with a feature that is not under test (color histograms). The cutoff is a
  sweep (0.60 to 0.95, step 0.05, columns `ni_<cutoff>` in `data/pair_hist.csv`), not one tuned number. Report with and
  without them at every cutoff, and never pick a cutoff by looking at test accuracy.
- Shot scale: use the share of the frame covered by the largest person box (large share means close-up). The official
  labels barely overlap with scene labels.
- Person blackout ablation: run an off-the-shelf person detector on `img_1` of every shot, use MovieNet boxes as a
  check. Add a control that blacks out a random region of the same size.

## Layout of what you create

```
scripts/        code in stage folders: data/ features/ models/ evaluation/ blackout/ analysis/ reporting/ pipelines/ (scripts/README.md);
                modules import each other by bare name and every script puts all stage folders on sys.path, so keep file names unique
docs/           detailed_results.md, the long-form write-up (the front page is README.md)
data/           pairs.csv, pair_hist.csv (histogram sim + ni_ flags), pair_slices.csv (gap, scene length, box share, people), audit tables
features/       dino/<imdb_id>.npy, clip/<imdb_id>.npy plus an index of shot ids (cache per movie, skip if present)
results/        metrics tables, figures, NOTES.md (decisions, surprises, numbers worth quoting)
```

Scripts take paths as arguments (no hard-coded paths), print a short summary, and are rerunnable. Run any Python
that reads untrusted data with `python3 -I`. Fixed seeds everywhere.

## Working style

- Start small: one movie, then 5 to 10 movies, then all. Run sanity checks before anything long.
- Check outputs before building on them (counts, a few images, a few pairs by eye).
- Do not report a number you have not computed. Keep arithmetic in code.
- Writing for the report or docs: concise, specific numbers, no em dashes (use commas or periods), no filler.
- Ask the user only for things that need them: the 100-pair human check, the instructor question, a decision that
  changes the task. Otherwise pick a sensible default, write it in `results/NOTES.md`, and continue.
- Long jobs (feature extraction): run in the background, log to a file, make them resumable.
- Never commit raw data, frames or feature files. Use a `.gitignore` for `frames/`, `features/`, `OpenDataLab___*`.
- Commit only when the user says so. `*.log` and `*.json` stay untracked. Prediction CSVs (`results/preds_*.csv`, `results/task8*/`, about 1.8 GB) are gitignored and live
  as zstd tarballs in the private GitHub release `preds-archive`: after writing new or changed ones run `scripts/pipelines/pack_preds.sh` (rebuilds and uploads only the groups whose
  content changed, `status` shows which), on a fresh clone run `scripts/pipelines/pack_preds.sh unpack`. New groups go in `GROUPS_` and `members()` in that script. Commit style `feat(scope): short message` (see `git log`), trailer line as in the last commits.
- The user steers by rejecting a tool call and writing a reason: treat that reason as the new instruction and answer it before
  doing anything else. They authorize larger plans in words ("do before and after, try every fallback and combination"), so
  the one-task-at-a-time rule is relaxed only when they say so. Otherwise do one task, tick it, stop, wait for verification.
- Do not guess about a crash or a result: read the journal (`journalctl -b -1`), the logs and the files first, then say what is
  known and what is not.

## Status and plan (updated 2026-12-06, task 16 run and written into report, poster, notes, README; uncommitted)

Audit 2026-12-02 (NOTES "Audit 2026-12-02", tasks H): code and headline numbers correct (`scripts/evaluation/selfcheck.py` passes). Report corrections: place ties DINO trained on the
same 60 movies (`eval_place_data_*_test.csv`); the fallback trigger was read on test but val gives the same decision (`eval_before_val_vs_vlm.csv`, disclosed in `eval.md`);
CLIP 8b blackout rows confounded by its center crop; color-lure AUCs follow rho. Committed (ddb7668).

Done and ticked in `tasks.md`: tasks 0 to 5b, 3b, 6 (all steps incl. fallbacks and verdict d), 7a, 7b (incl. the detector-box slice rerun), 8 and 8b (area-matched controls, largest/keep modes, Qwen blackout, paired slice contrasts). Tasks 0 to 14 (experiments) are committed (check `git log`); prediction archives are uploaded by `scripts/pipelines/pack_preds.sh`. Commit only when the user says so.

Test results, 64 test movies, 33,268 main pairs (balanced accuracy / ROC-AUC, 5-seed ensembles). Plain (before): DINO cosine 0.673 / 0.733, histogram 0.680 / 0.742,
zero-shot Qwen3-VL-2B 0.739 / 0.816, MLP DINO 0.727 / 0.803, CLIP 0.685 / 0.758, DINO+CLIP 0.735 / 0.813, Qwen emb. 0.734 / 0.812, place 0.703 / 0.775 (98 movies).
With the fallbacks (`_fb`, fresh pairs + noise 0.5): MLP Qwen 0.751, DINO+CLIP 0.746, DINO 0.737, CLIP 0.700, place 0.704 (own pairs). Paired against the VLM:
Qwen +0.013 [+0.007, +0.019], DINO+CLIP +0.007 [+0.000, +0.015] (AUC +0.010 clear), DINO -0.002 (tie). Verdict (d): the learned models now pass the VLM.
Centering (`_fbc`, transductive ablation): +0.002 to +0.016 over `_fb`, on far negatives only, other-movie accuracy -0.027 to -0.052.
Main findings (`results/eval.md`): neighbor-scene negatives are hardest; recall falls about 0.2 with shot gap and by 0.09 to 0.13 with scene length; very low when the two
frames differ in color (Qwen 0.538, DINO 0.392 below histogram similarity 0.3); near-identical negatives explain at most 0.01; wide against close-up is the lowest
shot-scale cell for every model (clear with detector boxes, see Task 8 below); fallbacks do not fix any of these specifically. Full files: `eval_before.md`, `eval_after.md`,
`eval_before_after.md`, `eval_centering.md`, `eval.md` (assembled).

Task 8 (`results/blackout.md`): Faster R-CNN v2 boxes for all 183,305 shots (`data/boxes/`, 79% of test pairs have a person on both shots, MovieNet boxes 27%). Blacking out people costs
a pretrained model 0.089 to 0.126 balanced accuracy and a retrained one 0.035 to 0.055 (DINO, CLIP, DINO+CLIP, plain and `_fb`), but a same-size random black-box control costs the same (person minus random AUC
-0.001 to -0.009 for DINO-based, +0.013 CLIP): the first random control covered 5 points less area, so it was too weak. Task 8b (`results/blackout_b.md`, `blackout_q.md`) uses an exact area-matched control (same mask moved): retrained DINO, DINO+CLIP and Qwen lose LESS when people are removed than when the moved mask is removed (AUC +0.011 to +0.025), CLIP shows no difference. Audit: CLIP's center crop makes its controls unequal (inside the crop person hides 0.683 vs shift 0.560), so CLIP's keep advantage is a crop artifact and its person rows are conservative (`results/clip_crop_area.csv`). The background carries more same-scene signal than the people region.
With detector boxes the earlier slice readings changed: wide+close is the lowest cell for every model, many-people pairs are easiest for Qwen and the VLM (`results/eval_det_slices.md`).

Plan changes decided with the user: 5 seeds instead of 3 (tell the user to update the proposal); order task 7 before, then all fallbacks alone and combined
(screened on DINO by val AUC), then task 7 after. Shot-scale and people slices in `eval.md` sections 1 to 3 use MovieNet `img_1` boxes (27% of pairs); `eval_det_slices.md` repeats them with detector boxes (79%).

Task 10 (done 2026-12-02): human check on 100 test pairs, two annotators, accuracy on answered items A 0.750, B 0.793, same 75 items as the models: A 0.747, B 0.813, Qwen `_fb` 0.760, DINO+CLIP `_fb` 0.747, VLM 0.707 (a tie at that sample size), kappa 0.757 (`results/human_check/scores.md`).
Error analysis of 50 random Qwen `_fb` errors, one rater: close-up or no place in view 23, unrelated content in one scene label 9, returning place 7, true miss 6, label in doubt 5 (`results/error_analysis.md`).
Blind recheck (2026-12-02, `results/error_analysis/recheck/scores.md`) supersedes that split: no-place frames are as common among correct controls (4/26 = 0.154) as among errors (9/50 = 0.180), rater scene answer opposite to the label 16/40 errors against 2/23 controls (missed-same errors 12/18), first-pass agreement 23/50 (kappa 0.331). Do not quote the first-pass category shares. Place against scene (recheck): scene answer follows place answer 46/54, place answer matches the label 47/63; errors sit where place and scene come apart. Color lure (`results/false_same_color.md`, all 17 models): every model's false-same errors are more color-similar than its correct negatives (neighbor AUC 0.623 to 0.717), but that and the DINO-highest order follow from score-color correlation (rho); informative are the VLM (DINO-level AUC at low rho) and the histogram baseline being right on 0.41 to 0.66 of the errors.
Headline model rule (2026-12-02): highest val AUC on pairs, tie within 0.005 goes to the simpler model: Qwen `_fb` with DINO+CLIP `_fb` tied (see NOTES).
Task 9 (done 2026-12-02, `results/retrieval.md`): whole-movie pool, 6,400 anchors on 64 test movies. DINO+CLIP `_fb` mAP 0.338 / hit@1 0.748, DINO 0.319 / 0.740, Qwen 0.311 / 0.690, CLIP 0.244 / 0.655, cosine DINO 0.275 / 0.734, random 0.039 / 0.037, temporal reference 0.836 / 0.940.
`_fb` weights now exist (`results/task9/model_*.pt`, gitignored), pool features in `features_pool/` (105,420 test shots, DINO, CLIP, Qwen).
Scene-weighted retrieval (`results/retrieval_scene.md`): DINO+CLIP `_fb` mAP 0.282 / hit@1 0.539, same model order, lower numbers than shot-weighted. Failure analysis in `results/retrieval_failures/`; human review of the 40 failures done: 19 same, 11 different, 10 unsure, so a large share of wrong top-1 shots reads as the same scene or place to a person (my by-eye label-in-doubt count of 8 was too low, one annotator).
Label target confirmed by the user 2026-12-02: same scene segment (not same physical place), no instructor question needed.

Task 12 done 2026-12-02 and committed with the base report (21ed8dd).
Task 11 done 2026-12-03 (`results/task11.md`, committed b43ed74; NOTES "Task 11"): CLIP full frame +0.018 to +0.027 for CLIP alone (the crop caused most of the DINO-CLIP gap, CLIP blackout caveat settled);
same-story neighbor negatives cost learned models and VLM 0.051 to 0.072; learning curve +0.005 to +0.010 AUC per doubling of train movies, not flattened; three keyframes +0.008 to +0.014 balanced
accuracy for every scorer incl. Qwen; resolution 50% no change, 25% -0.005; all train shots for fresh pairs AUC +0.002 to +0.003, balanced accuracy unchanged. Trainer `set_scale` now chunked (OOM fix).
Open for the user: (1) Colab fallback (optional). G2 DONE 2026-12-05 (`results/retrieval_review/scores.md`: same on failures 0.575, hits 0.950, far 0.050; corrected s 0.583). F1 boundary AP DROPPED by the user 2026-12-05. Decided: the C1 ensemble is a reported row (2026-12-03).
Task 13 done 2026-12-03 (`results/further_<id>.md`, NOTES "Task 13", `scripts/reporting/check_task13.py` passes). Findings (DINO v1):
MLP is not a reweighting of cosine + color (A1, +0.035 to +0.046) and reads mostly the product channel (A2); no cross-movie scale problem (B1); only scene length
predicts hard movies (B2); shared place tag and shared characters raise false-same inside color bins, CLIP and the VLM react most to cast (B3); people carry
movie identity, the rest of the frame the scene (D2); background color alone is far below the models (D1); grayscale costs every scorer (B4); VLM and MLP
errors overlap about half, ensembles help (C1); on the 12 human items where both annotators contradict the label the models side with the people (C2).
Task 14 experiments done 2026-12-04 (NOTES "Task 14", `results/task14/`, DINOv3 reruns in `results/task14/v3/`). DINOv3 ViT-B/16 won the pre-registered val rule (`_fb` val AUC
0.8395 vs DINO v1 0.8166) and the user chose the full rerun: everything DINO v1 went through now exists with DINOv3 (DINOv3+CLIP in place of DINO+CLIP), settings frozen.
**Decided 2026-12-04: headline model = DINOv3+CLIP `_fb`** (val AUC 0.8463; Qwen `_fb` 0.8292). img_1 test: DINOv3+CLIP `_fb` 0.7668 / 0.8450, +0.028 [+0.021, +0.034] over the VLM 2B;
DINOv3 `_fb` 0.7626 (+0.024); even plain DINOv3 beats the VLM (+0.011). Three keyframes for every headline scorer (`v3/eval/eval_kf3_test.csv`): VLM 4B 0.7563, DINOv3+CLIP `_fb` 0.7789
(+0.023 [+0.017, +0.029] over the 4B; with DINO v1 a tie, `results/task14/eval_kf3_test.csv`), Qwen `_fb` 0.7625 (+0.006), ensemble 0.7906. Changed readings with DINOv3: place
features lose to DINOv3 at equal data (+0.021 / +0.032); box blackout person minus moved mask halves (retrained AUC +0.007 to +0.012, v1 +0.018 to +0.025); D3 pixel masks: structure
holds more than an equal area (retrained -0.010) and the people effect is gone for DINOv3 and DINOv3+CLIP (DINO v1 and CLIP full keep it, +0.008 / +0.017); retrieval mAP +0.033 to
+0.045 (DINOv3+CLIP `_fb` 0.371 / hit@1 0.760). Unchanged: fallback gain, centering pattern, three-keyframe, resolution and all-train-shot results, task 13 A1 reading.
Poster decided 2026-12-04: LANDSCAPE 36 x 24 in, hero chart = all scorers on three keyframes, img_1 result as bullets.
Write-up DONE 2026-12-04 (tasks 0 to 14 complete): `results/task14/v3/task14.md` + `eval_{before,after}_v3.md` + `eval_det_slices_v3.md` (readings), `report/report.md` rewritten on DINOv3
(Table 2 img_1, Table 3 three keyframes, Table 4 retrieval), report figures with `make_figures.py --dino dinov3`, poster rebuilt landscape (three columns, exactly one 36 x 24 page, 529 words),
speaker notes rewritten. All checks pass (check_task12 on report, notes and poster text; check_task13). Open for the user: proposal doc and `proposal_numbers.py` still DINO v1; verify ref [15] (DINOv3).
Qwen3-VL-Embedding-8B DONE 2026-12-04 (task 14 item 4, `run_qwen8b.sh`, `results/qwen8b/qwen8b.md`, NOTES "Qwen3-VL-Embedding-8B full run"): own int8 g32 features (`features/qwen8b/`,
4096-d), val rule PASS (8B `_fb` 0.8440 vs 2B `_fb` 0.8292), test 8B `_fb` 0.762 / 0.842, +0.011 [+0.006, +0.015] over the 2B `_fb`. **Decided 2026-12-04: headline = TWO models,
DINOv3+CLIP `_fb` and Qwen 8B `_fb`** (val 0.8463 / 0.8440, a tie).
Task 15 DONE 2026-12-05 (NOTES "Task 15", tables at the end of `results/qwen8b/qwen8b.md`): 8B `_fb` minus VLM 2B +0.023, minus VLM 4B +0.015 [+0.009, +0.022]; DINOv3+CLIP minus 8B +0.005
[-0.000, +0.010] (tie). Three keyframes: 8B 0.775 / 0.855, +0.019 over the 4B, tie with DINOv3+CLIP (+0.004). User 2026-12-05: the reported ensemble uses the 8B (VLM 4B + Qwen 8B + DINOv3+CLIP):
img_1 0.783 / 0.862, three keyframes 0.793 / 0.872. Report, poster, speaker notes, README on two headline models (slices, blackouts, retrieval, task 13 carried the 2B until task 16, which added the 8B beside it). Committed and pushed (c57eea7..);
`qwen8b` archive group uploaded.
Task 16 DONE 2026-12-06 (NOTES "Task 16", `results/qwen8b/t16/`, `results/qwen8b/task13/`, `run_qwen8b_analyses.sh`, `run_qwen8b_analyses_gpu.sh`, `run_qwen8b_reports.sh`): the 8B went through slices, centering, channels, learning curve, story, color lure, task 13 (A1 to B3, C2, D1, D2), person blackout with the moved-mask control, all train shots, human check and retrieval. Same patterns as the 2B; retrained blackout person minus shift AUC +0.009 [+0.004, +0.015] (`_fb`); retrieval mAP 0.351 / hit@1 0.731, below DINOv3+CLIP (-0.020 / -0.030). 8B blind recheck rated 2026-12-06 (`results/error_analysis_8b/recheck/scores.md`: scene answer contradicts the label on 23/42 errors against 2/24 controls; place answer matches the label 40/69) and written into report 5.4; nothing else open for task 16.
Write-up 2026-12-06 (user): report and poster show the 2B and the 8B side by side where they fit (report Table 4, Figures 3 and 4; poster blackout chart and failure curves; human-check chart 8B only because the page was full). Figures: `make_figures.py` takes `--qwen8b-slices` and the 8B blackout csv, `make_poster_figures.py` reads the 8B files directly.
2026-12-05 (user): report, poster and speaker notes carry no DINO v1 rows or comparisons; only the tuning disclosure (settings tuned on DINO, DINOv3 by pre-set rule) stays (NOTES "Write-up without DINO v1"). DINO v1 results stay in `results/`.

## Scripts index (all take paths as arguments, run with the movienet interpreter and `-I`)

Reorganized 2026-12-17 (no logic changes): scripts moved into stage folders, `run_task*.sh` renamed (table in `scripts/README.md`), `report/` and `archives/` gitignored (local only),
old README moved to `docs/detailed_results.md`. Index entries below give the file name only; the folder is in `scripts/README.md`. `results/` was left as the scripts write it (`results/README.md` is its index).

- Data: `build_pairs.py` (pairs.csv), `check_pairs.py`, `audit.py`, `pair_hist.py` (histograms + near-identical sweep), `pair_grid.py`,
  `example_grid.py`, `build_slices.py` (per-pair gap, scene length, box share, people count), `extract_place_features.py`.
- Features: `extract_features.py` (dino, clip, qwen), `check_features.py`, `run_extract_features.sh`.
- Baselines: `baselines.py` (random, cosine, histogram), `vlm_baseline.py` (+ `run_vlm_baseline.sh`), `make_baseline_preds.py` (baselines as
  `pair_id,score` files `results/preds_base_*.csv`).
- Learned models: `train_pair_mlp.py` (trainer, flags `--noise --in-drop --fresh-pairs --center` for the fallbacks), `tune_pair_mlp.py`
  (step 1 grid), `tune_fallbacks.py` (fallback screening), `check_task6.py` (verifies preds against curves, summary table, overfitting figure).
- Task 8: `detect_people.py` (Faster R-CNN to `data/boxes/*.npz`), `compare_boxes.py` (detector vs MovieNet), `blackout.py` (masker used by `extract_features.py --mask-boxes`),
  `run_person_blackout.sh` (masked extraction + pretrained/retrained MLPs), `eval_blackout.py` + `blackout_report.py` (drops, person minus random), `eval_det_slices.py` (7b slices with detector boxes).
- Task 9 and 10: `build_retrieval_pool.py`, `run_retrieval.sh` (pool features, `_fb` retrain with weights, retrieval), `retrieval.py`, `retrieval_failures.py` (what outranks the scene mates, contact sheets), `failures_dup_check.py` (color near-duplicates among failures); `retrieval.py --anchor-sampling scene` = scene-weighted table; `score_human_check.py`, `error_sample.py`, `error_report.py`. `make_recheck_sheet.py`, `score_recheck.py` (blind recheck), `false_same_color.py` (color lure of the errors).
- Task 12: `make_figures.py` (report figures to `report/figures/`), `proposal_numbers.py` (`results/proposal_numbers.md`, generated, rerun after result changes), `check_task12.py --root . --report report/report.md` (run after editing the report: every number must trace to a results file). The report is `report/report.md`.
- Task 14 write-up: `run_dinov3_rerun.sh reports` (story eval, det contrast, eval_report before/after, eval_det_slices `--models`, task14_report); `task14_report.py --root . --readings results/task14/v3/task14_readings.md --out results/task14/v3/task14.md`;
  `make_figures.py --eval-dir results/task14/v3/eval --blackout results/task14/v3/blackout_v3.csv --dino dinov3` (report figures on DINOv3); `eval_det_slices.py --models name=Label ...`.
- Task 14: `run_dinov3_keyframes.sh kf3x | vlm0 | vlm2 | kf3eval | dinov3` (three keyframes for the headline scorers, DINOv3 family). New flags: `pair_hist.py --keyframes`, `vlm_baseline.py --keyframe`, `make_baseline_preds.py --vlm f1 f2 f3` (averaged), `further_c1.py --suffix _kf3`; kf3 names in `EXTRA_SPECS`. D3 for more families: `run_dinov3_keyframes.sh d3clip | d3clip_train | d3v3 | d3v3_train` (`further_d3.py --preds --label`). DINOv3 reruns: `run_dinov3_rerun.sh main | bx | bt_fb | bt_plain | x | t | all | lc | d3v3clip_train | evals | t13 | kf3eval` (outputs `results/task14/v3/`); `v3_shadow.py` (symlink root where DINO v1 inputs are the DINOv3 files, so `further_*.py --root` rerun unchanged; there `dino` = DINOv3); `retrieval.py --dino dinov3 --models-dir A B`; `retrieval_compare.py` (paired difference of two retrieval runs on identical anchors). Mask check: `check_regions.py` -> `results/region_check.md` + by-eye sheet.
- Poster: `make_poster_figures.py --root . --out poster/figures` (print-size figures from result CSVs), `build_poster.py --poster poster` (panels/*.md -> one-page PDF (landscape 36x24 from 2026-12-04) via headless chromium, prints block heights in inches and fails on overflow). Edit text in `poster/panels/`, notes in `poster/speaker_notes.md`.
- Task 11: `run_followups.sh` (steps clip, clip_blackout, clip_eval, lcurve, kf, lowres, alltrain, alltrain_qwen; one GPU step per background call, each under 2 h), `story_slices.py`
  (story ids -> `data/pair_slices_story.csv`, evaluate.py adds `story_*` slices when the columns exist), `learning_curve.py`, `mean_keyframes.py`, `task11_report.py` (tables + `results/task11_readings.md`
  -> `results/task11.md`). New flags: `extract_features.py --model clip_full --keyframe --downscale`, `train_pair_mlp.py --train-frac --subset-seed --pool-shots`, `build_retrieval_pool.py --drop-dark`,
  `make_baseline_preds.py --cos-families`, `eval_slice_contrast.py --set story`.
- Task 13: `further_common.py` (model list incl. the 17 color-lure models, val cutoffs, paired `compare`, `movie_resamples`, readings insert), one script per item
  `further_a1.py` (LR on cosine + histogram), `further_a2.py` (channel ablation report), `further_a3.py` (variance shares), `further_a4.py` (d', AUC per family and tier),
  `further_b1.py` (pooled vs per-movie), `further_b2.py` (movie properties, `meta.v1.zip` read as JSON), `further_b3.py` (place tag and cast cues), `further_b4.py` (gray vs color),
  `further_c1.py` (VLM vs MLP errors, combiner), `further_c2.py` (annotator agreement), `further_d1_frames.py` (per-shot full/background/person histograms and V stats ->
  `data/shot_stats/`, 21 s), `further_d1.py`, `further_d2.py` (movie identity under blackout); GPU steps `run_further_analysis.sh a2|gray|b4`; `check_task13.py --root .` (every number
  in readings, NOTES and tasks.md task 13 sections is in a generated table). New flags: `train_pair_mlp.py --channels product|diff|both`, `extract_features.py --gray`.
- Qwen3-VL-Embedding-8B pilot: `qwen8b_pilot.py ref|int8|gguf|compare` (exact bf16 reference with RAM offload, own W8A16 int8 with `--group-sizes`, llama.cpp client,
  table `results/qwen8b_pilot/compare.md`); `install_llamacpp.sh build|download|serve` (Vulkan llama.cpp b12457 in `~/opt/llama.cpp`, built without the chat UI, + Q8_0 GGUF in `~/models/`; GGUF lost to own int8 g32, NOTES).
- Qwen3-VL-Embedding-8B run: `int8_qwen.py` (shared int8 module: `Int8Linear`, `RamEmbedding`, `build`), `extract_features.py --int8-group 32 --splits train|val|test`, `run_qwen8b.sh
  xtrain | xval | train | decide | xtest | score | testeval | report` (test steps refuse to run unless `results/qwen8b/decision.txt` says PASS), `train_pair_mlp.py --eval-splits train val`
  (test never scored) and `--score-saved` (rescore all pairs with the saved val-chosen weights). `run_qwen8b.sh refeval` (task 15: 8B `_fb` as reference, test and val).
- Task 15: `run_qwen8b_keyframes.sh x0train|x0val|x0test|x2train|x2val|x2test | mean | train | eval | ens` (8B keyframes 0/2 to `features_kf{0,2}/qwen8b`, mean to `features_kf3/qwen8b`, `_fb`
  on three keyframes, kf3 table with the 8B, ensemble with the 8B via `further_c1.py` on the symlink root `results/qwen8b/root`); `make_figures.py --qwen8b <eval csv>` adds the 8B to Figure 2.
- Task 16: `run_qwen8b_analyses.sh center|a2|t13|t13b|slices|lcurve` (8B CPU and training steps), `run_qwen8b_analyses_gpu.sh` (extraction, retrieval, blackout and all-train training), `run_qwen8b_reports.sh eval|d2|alltrain` (blackout report, D2, all-train eval; `READINGS=<file>` adds readings); 8B figures: `make_figures.py --qwen8b-slices MB DET --blackout ... results/qwen8b/blackout_8b.csv`.
- Checks: `selfcheck.py` (fresh-pair sampler rules, headline cells recomputed with sklearn, learning-curve subsets, with `--train-shots data/train_shots.csv` the all-train-shot pool; run after
  touching the trainer or evaluator), `clip_crop_area.py` (blackout area inside CLIP's crop).
- Evaluation: `evaluate.py` (home of the shared `val_cutoff` rule and `md` table helper: import them, never copy) (`--split val|test`, `--models name=glob`, slices, bootstrap by movie, paired differences),
  `eval_report.py` (tables + readings file -> markdown).

## Lessons (bugs and mistakes already hit, do not repeat)

- Wrong interpreter: see Environment. It cost two machine freezes. Use the full movienet path, verify the torch version string.
- A leftover 0-byte results CSV makes append-style scripts skip the header (`tune_pair_mlp.py` still checks `exists`, `tune_fallbacks.py`
  checks the size). Delete the empty file before a rerun.
- `python -I` drops the script directory from `sys.path`: scripts that import siblings insert it themselves (`sys.path.insert`).
- Qwen3-VL's Conv3d patch embedding crashes MIOpen at batch 32 and re-tunes per image size: it runs as an equivalent linear layer
  (details in NOTES, task 4). Qwen embeddings are bf16, re-normalize in fp32.
- Annotation assumptions that were wrong: boxes are on all 3 keyframes (use `img_idx == 1`), each box has its own `resolution`, list
  index equals `scene_a` in pairs.csv, `list.v1.txt` has bare ids.
- `results/vlm_scores.csv` has 37,711 rows: all 33,268 test pairs and only 4,443 val pairs (the 4,000-pair val subsample plus 443 left from the
  first 2k run), NOT all val pairs; `evaluate.py` fits the VLM cutoff on the 4,443 (same -3.5625 as on the 4,000). It was never
  scored on `other_movie` pairs (those cells are empty).
- Numbers quoted in prose must come from the generated table cell, not from a rounded pivot: pandas `round(3)` and `:.3f` disagree on
  x.xxx5 values (0.7265 printed as 0.726 and 0.727), and I mis-quoted several that way. Check readings against the final table, and
  do not state a claim (a ranking, "every tier", "all columns") without looking at every cell it covers.
- Ties inside a CI are not differences: with 1,000 to 2,000 pairs per slice cell the half-width is about 0.025, say "inside the noise".
- MIOpen kernel search: any new conv model on this ROCm build stalls minutes per new input shape (Faster R-CNN: 153 s for batch 16, 1 img/s overall). Set `MIOPEN_FIND_MODE=FAST` before
  importing torch (done in `detect_people.py`) and time a few batches before a long job.
- `pkill -f <script name>` inside a Bash call kills that Bash call itself (its command line contains the name). Use `pgrep -f "[s]cript"` patterns or stop by task id.
- A control can be weaker than the intervention: the random-box control covers 51.0% of the frame against 55.9% for people (overlapping boxes), so state the area of both conditions with the result.
- Qwen bf16 embeddings are not bit-identical across runs of the same image (batch composition): the unaltered-pair assert in `eval_blackout.py` needs `--tol 0.5` for Qwen.
- Never choose from test. The "before" test slices must not decide the fallbacks, val diagnostics do.
- Bootstrap: make ONE `np.random.default_rng(seed)` before the resample loop. Creating it inside the loop repeats the same resample 1,000 times (`learning_curve.py` first printed
  CIs with lo == hi and a point outside its CI). Treat a zero-width CI, or a point estimate outside its CI, as a bug; the script now asserts that two resamples differ.
- GPU memory grows with the feature matrix (shots x dim, kept on the GPU): Qwen on all train shots (360,738 x 2048, 2.95 GB) hit the 50% cap at seed 1 because `set_scale` built the
  full train pair-feature matrix (1.5 GiB temporaries). `set_scale` now works in chunks (float64 sums, same values, selfcheck 6). Shrink the temporaries before raising the cap (raising needs the total-VRAM check above).
- `pd.DataFrame({...Series...}, index=labels)` aligns each Series on its own index and fills NaN (B2 genre table printed nan cells): set the index after
  building the frame, or pass `.to_numpy()`.
- `check_task13.py` only proves a quoted number exists in some table, not that it is the right cell: ranges in readings still need a pass over every row they
  cover (the `_fbc` and place rows broke three task 13 ranges before review).
- A shell loop that runs one Python process per pass (`run_further_analysis.sh d3x`: 8 extractions) re-reads the Python file at every pass, so editing a script it calls (extract_features.py, blackout.py) changes the passes still to come: wait for the loop, or put new code in a new file.
- Never edit a shell script while a background job runs it: bash reads the file by byte offset as it goes, so an insertion above the
  current position makes it resume mid-line. Appending at the end is safe; otherwise wait for the job (Python scripts are read once at start).

- `check_task12.py` only proves a number exists somewhere: the report once quoted the two-way ensemble row (+0.013) for the three-way ensemble (+0.014). For every
  "value [lo, hi]" in prose, list the table rows that hold the triple and read the row label (scratch audit script, done 2026-12-04 for report and notes).
- Section-scoped checks follow heading levels: task 14 written as `###` inside `## 13.` of tasks.md made `check_task13.py` scan it. Give each task its own `##` heading.
- `.gitignore` with a directory pattern (`/results/task14/*/`) hides the result TABLES too, not only the bulky predictions: ignore by file pattern
  (`**/preds_*`, `**/curves_*`, `**/model_*`) so tables the report cites stay tracked.
- A symlink tree is the safe way to rerun scripts on swapped inputs (`v3_shadow.py`): leave out every file a script writes (else the write follows the link into the
  real results) and every stale v1 file (so a missing input fails loudly). A rebuild that skips existing links must still count them (the first summary printed 0).

- accelerate wraps `.to` on each offloaded model INSTANCE and raises, so a class-level `.to` patch is shadowed: `extract_features.py --gpu-gib` crashed for Qwen until
  the patch moved onto the loaded instance (2026-12-04). Try an untested code path on a tiny input before a long run.
- Quantized checkpoints on Hugging Face (compressed-tensors FP8, W8A16, W8A8) expand to bf16 in transformers on ROCm and save no VRAM; quantize in-house
  (`int8_qwen.py`, `Int8Linear`) and keep the weights int8 in memory. Switching quantization variants in one process fragments the allocator (OOM at the cap): one variant per process.

## Source of truth

The proposal doc (Claude Docs, "Project Proposal: Shared Settings in Movie Shots (MovieNet)") holds the plan.
If results change the plan, tell the user so the doc can be updated.

## Overrides for this project (they take precedence over the global ~/.claude/CLAUDE.md)

- Do not run /graphify and do not use superpowers skills here. This is a small scripts and data project, so a code
  graph adds tokens without helping. Superpowers and graphify are intentionally off.
- Planning: use the `plan` skill (everything-claude-code) for each stage of `tasks.md`, or a short plan in chat for
  small tasks. Wait for the user's confirmation only for a decision that changes the task, the splits, the pair
  definition or the models. Otherwise state the plan in 3 or 4 lines and proceed.
- Keep replies short. Prefer the task list in `tasks.md` over long summaries.