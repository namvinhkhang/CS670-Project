# tasks.md

Work in order. After each task, tick it and add 1 to 3 lines of results (numbers, file paths, surprises).
Read `CLAUDE.md` first.

## 0. Setup and checks

- [x] Create `scripts/ data/ features/ results/` and `results/NOTES.md`; add `.gitignore` (frames, features, raw data).
      Done. `.gitignore` already existed (covers frames, annotation, place_feature, zips, json, features). `results/NOTES.md` written.
- [x] Python env (done by the user): conda `movienet`, Python 3.12, torch 2.11.0+rocm7.13.0 from the AMD pip index,
      `torch.cuda.is_available()` is True on the RX 9070 XT. Do not reinstall torch or use conda for it.
- [x] Check the remaining packages: torchvision, transformers>=4.57, qwen-vl-utils>=0.0.14, accelerate, Pillow, numpy,
      pandas, scikit-learn, matplotlib, tqdm. `pip install` what is missing (never touch torch).
      Run a GPU smoke test (fp16 matmul on `cuda`) and note device and memory in `results/NOTES.md`.
      All present and above the minimums (transformers 5.24.1, qwen-vl-utils 0.0.14), nothing installed. Smoke test: fp16 matmul OK, rel err 0.0004 vs CPU, about 15.5 TFLOPS.
- [x] Note GPU memory with `torch.cuda.mem_get_info()` (AMD, so no `nvidia-smi`; `rocm-smi` also works). The card has
      16 GB, Qwen3-VL-2B weights are about 4.3 GB, so fp16 fits. Avoid bitsandbytes, flash-attn and vllm.
      If the Qwen3-VL-Embedding model fails on the newer torch, record the traceback in `results/NOTES.md` and skip it.
      15.9 GiB total, 15.8 GiB free. Both Qwen models (in `/home/jerry/models`, offline) load and run on torch 2.11 ROCm in bf16, about 4.1 GiB peak each.
      Embedding: 2048-d, same image twice cos 1.0. Instruct: yes-minus-no score works in both frame orders. Tests: `scripts/test_qwen_embed.py`, `scripts/test_qwen_instruct.py`.
- [x] Verify frames for `tt0047396`: expect 3 x 793 = 2379 images (the place features have 793 shots, scenes cover 792),
      size is 240P, names match `shot_XXXX_img_N.jpg`.
      2379 images = 793 shots x 3, ids 0..792 contiguous, names OK, size 397x240.
- [x] Verify the `cast.shot_idx` offset (probably 0-based) against the frames and the shot count, and record it.
      0-based (range 4..792, all have frames; 1-based would need shot 793). Shot 792 has no scene label. Recorded in NOTES.
- [x] Check `movie1K.split.v1.json`: train/val/test/full lists, `full` equals the movie list, no overlap. Record how many
      scene-labeled movies fall in each split (expected 190 / 64 / 64).
      1100 = 660/220/220, `full` = list = union, no overlap. 318 scene-labeled movies in list (30 more labeled files are outside it): 190 / 64 / 64.
      Surprise: `list.v1.txt` is bare ids, not `idx<TAB>id`.
- [x] Salvage the truncated place-feature zip (`bsdtar -xf ... -C place_feature`) and list which movies are present.
      261 pickles (`place_feature/place_feat/`), re-extract adds nothing. 260 load safely, `tt0109686` truncated. Among the 318: 98 movies (60/20/18 train/val/test). List of the 260 loadable: `data/place_feature_movies.txt`.

## 1. Data audit over all scene-labeled movies

- [x] Run `scripts/count_annotations.py` on the annotation folder if `movie_overview.csv` is not present.
      Skipped, `annotation.v1/movie_overview.csv` already exists (8,918 rows).
- [x] Write `scripts/audit.py`: for the 318 scene-labeled movies, report movies with keyframes on disk, scenes per
      movie, shots per scene (median, mean, max), single-shot scenes, scenes with 2+ shots, near-black middle
      keyframes, movies with boxes. Save `data/audit_movies.csv` and `results/data_audit.md`.
      `scripts/audit.py` (reuses `build_pairs`), 67 s. Outputs `data/audit_movies.csv`, `results/data_audit.md`. All 318 have keyframes, 247 have boxes (146/51/50).
      Scenes: 42,281, median 4 shots, 28.5% single-shot. Near-black middle keyframes 3.77% (148 movies start on a black shot 0). Surprise: 52 movies have a scene over 200 shots (max 783 in tt0116367).
- [x] Count how many movies have non-null `place_tag`. If almost none, note that the returning-place check via place
      tags is dropped.
      111 of 318 movies (train 67, val 19, test 25), 13,700 scenes (about 90% of scenes inside those movies). Not "almost none", so the returning-place check via place tags stays. Tags are lists of coarse categories ("desert", "living room"), so one tag can cover different physical places.
- [x] Report the final usable movie count and the number of usable positive pairs. This is the real dataset size.
      318 usable movies (190/64/64). Positive groups with the default caps: 82,339 (train 48,979, val 16,726, test 16,634), so about 164,678 main pairs. Uncapped there are 12.3M within-scene pairs, dominated by very long scenes.

## 2. Example grid

- [x] Make `results/example_grid.png` from 3 to 4 scenes: an easy scene (shots look alike), a close-up and wide shot
      of the same room, a place that returns in a later scene, and a scene with visually unrelated shots
      (for example the opening scene of tt0047396, shots 1 to 3). Show the middle keyframes with shot ids.
      `results/example_grid.png` (script `scripts/example_grid.py`, picks asserted against the annotations). Rows: easy tt0078788 scene 13 (shots 192-195),
      close-up and wide tt0088944 scene 7 (89-92), returning place tt0088247 scenes 14 and 34 (tag police station, 19 scenes apart, label 0), unrelated tt0047396 scene 1 (shots 1-3).
      Surprises: place tags are noisy (some "bedroom" scenes are not bedrooms), and the opening scene of tt0047396 is scene 1 (shots 1-3), scene 0 is the black shot 0 alone.

## 3. Build pairs

- [x] Run `scripts/build_pairs.py` with `--drop-dark --split-json movie1K.split.v1.json` on all usable movies, seed 0.
      Save `data/pairs.csv`.
      `data/pairs.csv`: 180,578 rows (main 164,678 = 82,339 positives + 82,339 negatives, plus 15,900 other_movie), 318 movies, 5 min 21 s. Positive count equals the task 1 audit exactly.
- [x] Sanity checks in code: positives share a scene, negatives do not, `neighbor` means scene gap 1, `far` means
      gap above 1, no movie crosses splits, main set is balanced 1:1, other_movie pairs are `main=0`.
      `scripts/check_pairs.py`: ALL CHECKS PASSED (also per-movie counts equal the audit, anchors shared, shots inside scene ranges, no near-black frames in a 3,000-frame sample).
      Found: 0 duplicate positives, 582 duplicate negatives (0.7%, same movie so same split). Positives from scenes over 200 shots: 244 (0.3%), so the cap keeps long scenes in check.
- [x] Print pair counts per split and tier. Eyeball 20 random pairs per tier as an image grid.
      Test: same_scene 16,634, neighbor 8,308, far 8,326, other_movie 3,200 (train 48,979/24,501/24,478/9,500, val 16,726/8,307/8,419/3,200). Grids: `results/pairs_grid_<tier>.png`, 20 pairs each, all look as labeled (positives include hard ones, e.g. logo card vs interior).
- [x] Compute color-histogram similarity for every pair (HSV histogram, fixed bins) and save to `data/pair_hist.csv`.
      Flag different-scene pairs above a cutoff as `near_identical`. Pick the cutoff by viewing examples near the
      cutoff, then record it in `results/NOTES.md`.
      `data/pair_hist.csv` (8x4x4 HSV intersection, 42 s). Median sim: same 0.50, neighbor 0.35, far 0.30, other_movie 0.21. The cutoff is a sweep, not one number (decided with the user): `ni_0.60` to `ni_0.95` flag columns, step 0.05, counts in `results/near_identical_sweep.csv`.
      Flagged test pairs go from 880 (5.3% of test negatives) at 0.60 to 199 at 0.70, 27 at 0.80, 9 at 0.85, 0 at 0.95. Rerun: `scripts/pair_hist.py --reuse` (seconds).

## 3b. Pilot first (find training problems early)

- [x] Rebuild a small pairs file for 10 movies (`--max-movie 60`) and run tasks 4 to 7 end to end on it with DINO only.
      Fix any pipeline or training problems here, before the full runs. Note timings in `results/NOTES.md`.
      10 movies (6 train, 2 val, 2 test, seed 0, `data/pilot/list.txt`), 1,700 pairs (1,200 main: 720 train, 240 val, 240 test). Whole chain ran: pairs, histogram, DINO features, baselines, MLP training, evaluation with bootstrap and near-identical sweep, about 1 minute in total. Needed one fix: the MLP stalled until the product and |difference| inputs were standardized (see NOTES). New first versions of `scripts/train_pair_mlp.py` and `scripts/evaluate.py` (tasks 6 and 7 are not ticked, they still need tuning, 3 seeds, all models and the slices). Pilot numbers mean nothing (6 train movies, 2 test movies).

## 4. Feature extraction (frozen)

- [x] Write `scripts/extract_features.py` for DINO ViT-B/16 and CLIP ViT-B/16, one `.npy` per movie plus an index of
      shot ids. Resumable, batched, L2-normalize at use time, not at save time. Log timing.
      `scripts/extract_features.py` (dino, clip, qwen), `scripts/check_features.py`. DINO 313 movies in 581 s (313 img/s), CLIP 571 s (318 img/s), saved raw, shot index per movie.
- [x] Also extract Qwen3-VL-Embedding-2B image embeddings (2048-d; needs transformers 4.57 or newer and qwen-vl-utils,
      model id `Qwen/Qwen3-VL-Embedding-2B`). If it fails to run after a reasonable try, note why and skip it.
      Runs (offline from `/home/jerry/models`, 2048-d), about 40 to 64 img/s. Full run done: 313 movies in 3,446 s (52.6 img/s), 318 movies and 183,305 vectors verified.
      Needed a fix: Qwen's Conv3d patch embed crashed MIOpen at batch 32 and re-tuned per image size, so it runs as an equivalent linear layer (see NOTES).
- [x] Run on 5 movies first. Check shapes and that the same shot gives the same vector twice.
      All three models plus place: shapes OK, no NaN, same shot twice gives cos 1.000000 (dino, clip) and min 0.996 for qwen across batch sizes (bf16 noise, see NOTES).
- [x] Run on all usable movies in the background. Only extract shots that appear in `data/pairs.csv`.
      DINO and CLIP DONE and verified (318 movies, 183,305 vectors, every shot of pairs.csv present, `check_features.py --all`). Qwen DONE too. `scripts/run_task4.sh check` passes for dino, clip, qwen (all 318 movies) and place (98).

- [x] Place features (optional): load each movie's pickle with the restricted unpickler (numpy only), keep the vector for
      the shots in `data/pairs.csv`, and save it next to the DINO and CLIP features. Report how many movies have them.
      `scripts/extract_place_features.py` (restricted unpickler): 98 of 318 movies (train 60, val 20, test 18). Covers 4,269 of 16,634 test positive groups (26%), so place results rest on a quarter of the test data.

## 5. Untrained baselines

- [x] Random: confirm about 50% on the main set.
      Uniform random scores, seed 0: test balanced accuracy 0.499 (AUC 0.499) on 33,268 pairs, 0.500 and 0.497 on neighbor and far.
- [x] Thresholded cosine similarity in DINO space, CLIP space and (if available) place-feature space. Tune the cutoff on val movies only. Report
      accuracy and ROC-AUC on test, per tier.
      Test balanced accuracy / AUC, all pairs: DINO 0.673 / 0.733 (val cutoff 0.411), CLIP 0.645 / 0.698 (0.746), Qwen embedding 0.670 / 0.728 (0.553, extra). Per tier DINO: neighbor 0.659 / 0.716, far 0.687 / 0.750; CLIP neighbor 0.628, far 0.662. Neighbor negatives are the hardest tier for every score.
      Place features cover 18 test movies (4,269 positive groups): 0.643 / 0.700 against DINO 0.664 / 0.729, CLIP 0.638 / 0.692, Qwen 0.665 / 0.723 on the same pairs. Untrained, place features do not beat generic ones.
- [x] Color histogram baseline with the same rule.
      HSV histogram intersection, val cutoff 0.414: test 0.680 / 0.742, neighbor 0.657 / 0.715, far 0.703 / 0.770. It matches or beats frozen DINO cosine untrained, so a learned model has to clearly beat about 0.68 to show it adds anything beyond color.
- [x] Save `results/baselines.csv`.
      `scripts/baselines.py` (4 s): 80 rows, columns score, subset (all or place-covered movies), split, tier, n_pos, n_neg, val_cutoff, bal_acc, auc. Also has the `other_movie` reference tier (positives vs other-movie negatives, easier: DINO 0.739, hist 0.777, Qwen 0.789). Near-identical slices and bootstrap CIs come in task 7.

### 5b. VLM zero-shot baseline

- [x] Write `scripts/vlm_baseline.py` using `Qwen/Qwen3-VL-2B-Instruct`: show both `img_1` frames and ask whether they come
      from the same scene in a movie, answer yes or no. Score = logit(yes) minus logit(no). Run both frame orders and
      average the scores.
      `scripts/vlm_baseline.py score|eval`, local model, bf16, sdpa. Needed the same Conv3d-as-linear fix as task 4 (MIOpen crash). The two frame orders correlate at 0.842 (so order matters somewhat, hence the average).
- [x] Use a fixed balanced subsample of the test pairs (start with 2,000, seed 0, keep the tier mix) and a 500-pair
      validation subsample to choose the cutoff. Save per-pair scores. Report accuracy and ROC-AUC, and compare
      every other model on the same subsample.
      Started with 2,000 test + 500 val, then reran on ALL 33,268 test pairs and 4,000 val pairs (seed 0; 2,000 pairs gave SE of about 0.01 or more, too coarse for model gaps). `data/vlm_subsample.csv`, scores `results/vlm_scores.csv`, table `results/vlm_baseline.csv` (2k run kept as `*_2k`). Full test, balanced accuracy / AUC: VLM 0.739 / 0.816 (val cutoff -3.56), histogram 0.680 / 0.742, DINO 0.673 / 0.733, Qwen embedding 0.670 / 0.728, CLIP 0.645 / 0.698, random 0.497 / 0.501. Neighbor: VLM 0.710, DINO 0.659. Far: VLM 0.768, DINO 0.687. Learned models join by `pair_id` in task 7.
- [x] Log the prompt text and the pairs per second. If it is too slow, shrink the subsample and say so.
      Prompt: "Do these two movie frames come from the same scene? Answer Yes or No." 14.3 pairs/s (two forward passes each), 35,211 pairs in 2,467 s, peak 5.1 GiB. Logged in `results/vlm_scores.csv.timing.json` (gitignored), numbers in NOTES.

## 6. Learned models

- [x] Write `scripts/train_pair_mlp.py` with order-free pair features. Same MLP size and hyperparameters for DINO,
      CLIP and concat. Tune learning rate, weight decay and epochs on val only.
      `scripts/train_pair_mlp.py`, `scripts/tune_pair_mlp.py`, `scripts/check_task6.py`. Checked: score(a,b) equals score(b,a) exactly, tuning never scores test, the epoch is the val-AUC argmax. One config for all families: hidden 256, dropout 0.5, lr 1e-4, wd 0.1, 20 epochs (tuned in step 1).
      GPU runs are capped at 50% of VRAM (peak 2.2 GiB, about 8 GiB cap). Always run with the `movienet` interpreter, see NOTES "Task 6 results" for the crash.
- [x] Train DINO, CLIP, concat (and place and Qwen embedding features if available) with 5 seeds each (3 in the proposal, 5 decided with the user). Save predictions per pair (`results/preds_<model>_<seed>.csv`)
      so every analysis uses identical pairs.
      25 runs (dino, clip, dino_clip, qwen, place x seeds 0 to 4), `results/preds_*.csv` plus curves and json. Test AUC mean over seeds: dino 0.801, clip 0.754, dino_clip 0.811, qwen 0.811, place 0.772 (place only on 98 movies, 8,538 test pairs, compare it with the baselines on the same pairs). Seed sd 0.0003 to 0.0006.
      Against the baselines (test AUC): beats DINO cosine 0.733 and histogram 0.742 by about 0.07, but does NOT clearly beat the zero-shot VLM 0.816 (best learned 0.811). Table: `results/task6_summary.csv`, includes a seed-averaged ensemble column (+0.0015 to +0.0032 over the single-seed mean).
- [x] Check train/val/test curves for overfitting (movies are correlated, so watch the val gap).
      `results/curves_overfit.png`: train AUC climbs to 0.91 to 1.00 by epoch 20 while val and test stay flat at 0.75 to 0.81 and slowly fall, so the net still memorizes the train movies; the val-chosen epoch (mean 2 to 13) limits it. Train minus val AUC at the chosen epoch 0.05 to 0.10.
      Val and test AUC agree within 0.005 (dino, clip, dino_clip, qwen), 0.012 for place (small subset), so the val choice is not overfit to val. `check_task6.py` recomputes every run's AUC from the saved preds and matches the logged curves (all asserts pass).

Plan and fallbacks for task 6 (suggested after the full-size timing run, not yet decided; see NOTES "Task 6 plan").
Training is cheap (about 0.6 s per epoch, about 20 s per 30-epoch run), so tuning and seeds cost minutes.
The default setting (hidden 256, dropout 0.1, lr 1e-3, wd 0.01) overfits fast: DINO val AUC peaks at epoch 1 (0.80) and falls to 0.77 by epoch 5 while train AUC reaches 0.97.

- [x] Seeds: 5 instead of 3, decided by the user (about 4 extra minutes). Early stopping at epoch 1 or 2 makes results more seed dependent. CIs still come from the movie bootstrap. The proposal says 3, record the change in NOTES.
- [x] Step 1, tuning on DINO only, val AUC only, 2 seeds per config: 16 configs, lr {1e-4, 3e-4} x dropout {0.3, 0.5} x wd {0.01, 0.1} x hidden {64, 256}, 20 epochs. Add a logistic regression on the same pair features as the least-overfit floor. Freeze the winner for DINO, CLIP, concat, Qwen, place (same MLP for all).
      `results/tuning_dino.csv`, 40 runs (16 MLP configs + 4 logistic regression, 2 seeds). The grid is flat: MLP val AUC 0.8022 to 0.8031 (spread 0.0009, seed sd 0.0003), logistic floor 0.7995, so the MLP adds only +0.004. wd has no effect.
      Winner (frozen): hidden 256, dropout 0.5, lr 1e-4, wd 0.1, val AUC 0.8031 (wd 0.01 ties within 0.00005). Test was never scored in tuning.
- [x] Step 2: final runs, 5 seeds per feature set, save `results/preds_<model>_<seed>.csv`, plus an averaged-seeds ensemble row (reported as an ensemble, not a fix).
      Done for all five feature sets with the frozen config (numbers under the training item above). Ensemble test AUC: dino 0.803, clip 0.758, dino_clip 0.813, qwen 0.812, place 0.775, in `results/task6_summary.csv`.
- [ ] Fallbacks if step 1 still overfits or the MLP does not clearly beat the cosine baseline (0.673 DINO) and the VLM (0.739), in this order:
      (a) input noise or dropout on the pair features;
      (b) fresh training pairs each epoch from the train movies (the cap of 4 per scene limits variety; test pairs unchanged, record it as a change to the training data in NOTES);
      (c) per-movie feature centering as a SEPARATE ablation (removes the movie style the net can memorize, but uses unlabeled shots of the test movies, so it is not the default);
      (d) if nothing beats the baselines, report that as the finding and put the effort into the analysis (what stops it, per slice) as the proposal says.
      Record each fallback tried and the val result in `results/NOTES.md`. Never choose between them on test.

## 7. Evaluation and slices

- [ ] Overall: balanced accuracy and ROC-AUC on test, bootstrap CIs by resampling movies, paired differences between
      models on the same pairs.
- [ ] Slices: negative tier; positive pairs by gap within the scene and by feature similarity; scene length;
      near-identical different-scene pairs, with and without them, at every cutoff of the sweep in `data/pair_hist.csv`
      (columns `ni_<cutoff>`), shown as accuracy of the different-scene pairs against the cutoff, never one cutoff chosen on test accuracy.
- [ ] Shot-scale proxy: largest person-box share of the frame (use the detector from task 8, or MovieNet boxes where
      available). Bin into close-up, medium, wide. Report accuracy by shot-scale pair.
- [ ] Number of people in view (from boxes).
- [ ] Write `results/eval.md` with one table per slice and a 3-line reading under each.

## 8. Person blackout ablation

- [ ] Run an off-the-shelf person detector on `img_1` of every shot in the test pairs (and train if needed). Compare
      its boxes with MovieNet boxes on the movies that have them.
- [ ] Re-extract features with people blacked out, and with a random same-size region blacked out (control).
      Evaluate the pretrained MLP and a retrained MLP. Report the accuracy drop for each.

## 9. Retrieval version

- [ ] For each anchor on the test movies, rank a pool of shots from its scene and from other scenes in the movie.
      Report recall@k and mAP for DINO, CLIP, concat and the thresholded-similarity baseline.

## 10. Human check and error analysis

- [ ] Make a sheet of 100 test pairs with images for the user to label same or different, plus a "can't tell" option.
      Compute human accuracy and the ambiguity rate once the user returns it.
- [ ] Read 50 wrong predictions from the best model. Sort each one: close-up without background, returning place,
      unrelated shots in one scene label, scene label in doubt, true miss. Save `results/error_analysis.md` with
      the counts and 2 or 3 example images per category.

## 11. Follow-ups if time allows
- [ ] CLIP uses a center crop and drops about 40% of a wide frame's width (DINO squashes the full frame instead). Rerun CLIP on the full frame to see whether the cropped sides matter.

- [ ] Rerun at lower resolution to see whether resolution limits accuracy.
- [ ] Use all 3 keyframes per shot (mean of features) and compare with `img_1` only.
- [ ] Use the `story` segments as an extra, looser negative tier or as a looser definition of setting.

## 12. Write-up inputs

- [ ] Produce final figures: example grid, accuracy by tier, accuracy by slice, blackout drop, error categories.
- [ ] List the numbers that replace the placeholders in the proposal (movie counts, pair counts, accuracies) in
      `results/NOTES.md` so the proposal doc can be updated.

## Needs the user

- [ ] Ask the instructor: does "setting" mean the same scene segment or the same physical place? (current assumption: scene segment)
- [ ] The 100-pair human labeling (task 10).
- [x] Confirm 5 seeds instead of 3 for task 6: the user said use 5.
- [ ] Optional: name one headline near-identical cutoff for the write-up. Task 7 reports the whole sweep, so this is not blocking.