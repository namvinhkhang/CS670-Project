# tasks.md

Work in order. After each task, tick it and add 1 to 3 lines of results (numbers, file paths, surprises).
Read `CLAUDE.md` first (interpreter rule: `/home/jerry/miniconda3/envs/movienet/bin/python -I`, never bare `python3`).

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
      Embedding: 2048-d, same image twice cos 1.0. Instruct: yes-minus-no score works in both frame orders. Tests: `scripts/features/test_qwen_embed.py`, `scripts/features/test_qwen_instruct.py`.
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

- [x] Run `scripts/data/count_annotations.py` on the annotation folder if `movie_overview.csv` is not present.
      Skipped, `annotation.v1/movie_overview.csv` already exists (8,918 rows).
- [x] Write `scripts/data/audit.py`: for the 318 scene-labeled movies, report movies with keyframes on disk, scenes per
      movie, shots per scene (median, mean, max), single-shot scenes, scenes with 2+ shots, near-black middle
      keyframes, movies with boxes. Save `data/audit_movies.csv` and `results/data_audit.md`.
      `scripts/data/audit.py` (reuses `build_pairs`), 67 s. Outputs `data/audit_movies.csv`, `results/data_audit.md`. All 318 have keyframes, 247 have boxes (146/51/50).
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
      `results/example_grid.png` (script `scripts/data/example_grid.py`, picks asserted against the annotations). Rows: easy tt0078788 scene 13 (shots 192-195),
      close-up and wide tt0088944 scene 7 (89-92), returning place tt0088247 scenes 14 and 34 (tag police station, 19 scenes apart, label 0), unrelated tt0047396 scene 1 (shots 1-3).
      Surprises: place tags are noisy (some "bedroom" scenes are not bedrooms), and the opening scene of tt0047396 is scene 1 (shots 1-3), scene 0 is the black shot 0 alone.

## 3. Build pairs

- [x] Run `scripts/data/build_pairs.py` with `--drop-dark --split-json movie1K.split.v1.json` on all usable movies, seed 0.
      Save `data/pairs.csv`.
      `data/pairs.csv`: 180,578 rows (main 164,678 = 82,339 positives + 82,339 negatives, plus 15,900 other_movie), 318 movies, 5 min 21 s. Positive count equals the task 1 audit exactly.
- [x] Sanity checks in code: positives share a scene, negatives do not, `neighbor` means scene gap 1, `far` means
      gap above 1, no movie crosses splits, main set is balanced 1:1, other_movie pairs are `main=0`.
      `scripts/data/check_pairs.py`: ALL CHECKS PASSED (also per-movie counts equal the audit, anchors shared, shots inside scene ranges, no near-black frames in a 3,000-frame sample).
      Found: 0 duplicate positives, 582 duplicate negatives (0.7%, same movie so same split). Positives from scenes over 200 shots: 244 (0.3%), so the cap keeps long scenes in check.
- [x] Print pair counts per split and tier. Eyeball 20 random pairs per tier as an image grid.
      Test: same_scene 16,634, neighbor 8,308, far 8,326, other_movie 3,200 (train 48,979/24,501/24,478/9,500, val 16,726/8,307/8,419/3,200). Grids: `results/pairs_grid_<tier>.png`, 20 pairs each, all look as labeled (positives include hard ones, e.g. logo card vs interior).
- [x] Compute color-histogram similarity for every pair (HSV histogram, fixed bins) and save to `data/pair_hist.csv`.
      Flag different-scene pairs above a cutoff as `near_identical`. Pick the cutoff by viewing examples near the
      cutoff, then record it in `results/NOTES.md`.
      `data/pair_hist.csv` (8x4x4 HSV intersection, 42 s). Median sim: same 0.50, neighbor 0.35, far 0.30, other_movie 0.21. The cutoff is a sweep, not one number (decided with the user): `ni_0.60` to `ni_0.95` flag columns, step 0.05, counts in `results/near_identical_sweep.csv`.
      Flagged test pairs go from 880 (5.3% of test negatives) at 0.60 to 199 at 0.70, 27 at 0.80, 9 at 0.85, 0 at 0.95. Rerun: `scripts/data/pair_hist.py --reuse` (seconds).

## 3b. Pilot first (find training problems early)

- [x] Rebuild a small pairs file for 10 movies (`--max-movie 60`) and run tasks 4 to 7 end to end on it with DINO only.
      Fix any pipeline or training problems here, before the full runs. Note timings in `results/NOTES.md`.
      10 movies (6 train, 2 val, 2 test, seed 0, `data/pilot/list.txt`), 1,700 pairs (1,200 main: 720 train, 240 val, 240 test). Whole chain ran: pairs, histogram, DINO features, baselines, MLP training, evaluation with bootstrap and near-identical sweep, about 1 minute in total. Needed one fix: the MLP stalled until the product and |difference| inputs were standardized (see NOTES). New first versions of `scripts/models/train_pair_mlp.py` and `scripts/evaluation/evaluate.py` (tasks 6 and 7 are not ticked, they still need tuning, 3 seeds, all models and the slices). Pilot numbers mean nothing (6 train movies, 2 test movies).

## 4. Feature extraction (frozen)

- [x] Write `scripts/features/extract_features.py` for DINO ViT-B/16 and CLIP ViT-B/16, one `.npy` per movie plus an index of
      shot ids. Resumable, batched, L2-normalize at use time, not at save time. Log timing.
      `scripts/features/extract_features.py` (dino, clip, qwen), `scripts/features/check_features.py`. DINO 313 movies in 581 s (313 img/s), CLIP 571 s (318 img/s), saved raw, shot index per movie.
- [x] Also extract Qwen3-VL-Embedding-2B image embeddings (2048-d; needs transformers 4.57 or newer and qwen-vl-utils,
      model id `Qwen/Qwen3-VL-Embedding-2B`). If it fails to run after a reasonable try, note why and skip it.
      Runs (offline from `/home/jerry/models`, 2048-d), about 40 to 64 img/s. Full run done: 313 movies in 3,446 s (52.6 img/s), 318 movies and 183,305 vectors verified.
      Needed a fix: Qwen's Conv3d patch embed crashed MIOpen at batch 32 and re-tuned per image size, so it runs as an equivalent linear layer (see NOTES).
- [x] Run on 5 movies first. Check shapes and that the same shot gives the same vector twice.
      All three models plus place: shapes OK, no NaN, same shot twice gives cos 1.000000 (dino, clip) and min 0.996 for qwen across batch sizes (bf16 noise, see NOTES).
- [x] Run on all usable movies in the background. Only extract shots that appear in `data/pairs.csv`.
      DINO and CLIP DONE and verified (318 movies, 183,305 vectors, every shot of pairs.csv present, `check_features.py --all`). Qwen DONE too. `scripts/pipelines/run_extract_features.sh check` passes for dino, clip, qwen (all 318 movies) and place (98).

- [x] Place features (optional): load each movie's pickle with the restricted unpickler (numpy only), keep the vector for
      the shots in `data/pairs.csv`, and save it next to the DINO and CLIP features. Report how many movies have them.
      `scripts/data/extract_place_features.py` (restricted unpickler): 98 of 318 movies (train 60, val 20, test 18). Covers 4,269 of 16,634 test positive groups (26%), so place results rest on a quarter of the test data.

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
      `scripts/models/baselines.py` (4 s): 80 rows, columns score, subset (all or place-covered movies), split, tier, n_pos, n_neg, val_cutoff, bal_acc, auc. Also has the `other_movie` reference tier (positives vs other-movie negatives, easier: DINO 0.739, hist 0.777, Qwen 0.789). Near-identical slices and bootstrap CIs come in task 7.

### 5b. VLM zero-shot baseline

- [x] Write `scripts/models/vlm_baseline.py` using `Qwen/Qwen3-VL-2B-Instruct`: show both `img_1` frames and ask whether they come
      from the same scene in a movie, answer yes or no. Score = logit(yes) minus logit(no). Run both frame orders and
      average the scores.
      `scripts/models/vlm_baseline.py score|eval`, local model, bf16, sdpa. Needed the same Conv3d-as-linear fix as task 4 (MIOpen crash). The two frame orders correlate at 0.842 (so order matters somewhat, hence the average).
- [x] Use a fixed balanced subsample of the test pairs (start with 2,000, seed 0, keep the tier mix) and a 500-pair
      validation subsample to choose the cutoff. Save per-pair scores. Report accuracy and ROC-AUC, and compare
      every other model on the same subsample.
      Started with 2,000 test + 500 val, then reran on ALL 33,268 test pairs and 4,000 val pairs (seed 0; 2,000 pairs gave SE of about 0.01 or more, too coarse for model gaps). `data/vlm_subsample.csv`, scores `results/vlm_scores.csv`, table `results/vlm_baseline.csv` (2k run kept as `*_2k`). Full test, balanced accuracy / AUC: VLM 0.739 / 0.816 (val cutoff -3.56), histogram 0.680 / 0.742, DINO 0.673 / 0.733, Qwen embedding 0.670 / 0.728, CLIP 0.645 / 0.698, random 0.497 / 0.501. Neighbor: VLM 0.710, DINO 0.659. Far: VLM 0.768, DINO 0.687. Learned models join by `pair_id` in task 7.
- [x] Log the prompt text and the pairs per second. If it is too slow, shrink the subsample and say so.
      Prompt: "Do these two movie frames come from the same scene? Answer Yes or No." 14.3 pairs/s (two forward passes each), 35,211 pairs in 2,467 s, peak 5.1 GiB. Logged in `results/vlm_scores.csv.timing.json` (gitignored), numbers in NOTES.

## 6. Learned models

- [x] Write `scripts/models/train_pair_mlp.py` with order-free pair features. Same MLP size and hyperparameters for DINO,
      CLIP and concat. Tune learning rate, weight decay and epochs on val only.
      `scripts/models/train_pair_mlp.py`, `scripts/models/tune_pair_mlp.py`, `scripts/models/check_task6.py`. Checked: score(a,b) equals score(b,a) exactly, tuning never scores test, the epoch is the val-AUC argmax. One config for all families: hidden 256, dropout 0.5, lr 1e-4, wd 0.1, 20 epochs (tuned in step 1).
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
- [x] Fallbacks implemented in `scripts/models/train_pair_mlp.py`: (a) `--noise` / `--in-drop` on the standardized pair features (train only),
      (b) `--fresh-pairs` (new pairs every epoch, built like `build_pairs.py` but only from shots that have features, same size and caps),
      (c) `--center` (per-movie mean removed, uses unlabeled test-movie shots, so always a separate ablation). Checked: with all off the
      run reproduces the committed one (DINO seed 0, epoch 5, val AUC 0.8028); sampler gives 97,958 balanced pairs, cap of 300 groups per
      movie holds, only 9.5% overlap with the fixed pairs; corruption is off in eval; centering drops the shot-to-movie-mean cosine 0.58 to 0.03.
- [x] Screen every fallback and every combination on DINO, val AUC only, 2 seeds: `scripts/models/tune_fallbacks.py`, 24 configs
      (6 corruption options x fresh on/off x center on/off) -> `results/tuning_fallbacks_dino.csv` (40 epochs) and `results/tuning_fallbacks_dino_e100.csv` (100 epochs,
      because the 40-epoch cap bound for 14 of 24 configs; the 100-epoch grid is the one used). Decided with the user 2026-11-28: "try each of them and combinations".
      Val AUC: all off 0.8031, fresh pairs 0.8107, fresh + noise 0.5 0.8133 (default winner), centering alone 0.8158, fresh + noise + centering 0.8208 (ablation winner),
      best of 24 0.8216. Marginal: fresh +0.006, centering +0.010, corruption +0.002. Full table, rule and caveats in NOTES.
- [x] Freeze the winner among center=0 configs (the default) and the best center=1 config (ablation). Final runs, 5 seeds, all five families
      (dino, clip, dino_clip, qwen, place) with `--epochs 100`, names `<family>_fb` and `<family>_fbc`, then `check_task6.py` on them.
      Chosen: `_fb` = fresh pairs + noise 0.5, `_fbc` = the same + centering. Done: 5 seeds x 5 families for both, `check_task6.py` passed
      (`results/task6_fb_summary.csv`, `results/task6_fbc_summary.csv`, `results/curves_overfit_fb.png`, `_fbc.png`). CLIP `_fb` best epochs average 88.8 of 100, so the cap may bind for CLIP.
- [x] Decide (d) on val: if the winner still does not clearly pass the VLM, say so and put the effort into the analysis. Record the
      verdict and what changed (training data for b, transductive for c) in `results/NOTES.md`. Never choose between fallbacks on test.
      Selection rule written before looking: highest mean val AUC over seeds, ties within 0.001 go to the simpler config.
      Verdict (d): with the fallbacks the learned models pass the zero-shot VLM on test (balanced accuracy, paired): Qwen +0.013 [+0.007, +0.019],
      DINO+CLIP +0.007 [+0.000, +0.015] (borderline, AUC +0.010 clear), DINO -0.002 (tie). Fallback b is training-data recombination, c is transductive.

## 7. Evaluation and slices

Run twice, decided with the user 2026-11-28: 7a on the plain task 6 models (before the fallbacks), 7b on the fallback models, with a
before/after comparison. The fallback choice uses val diagnostics (`--split val`), never these test tables.

### 7a. Before the fallbacks (done)

- [x] Overall: balanced accuracy and ROC-AUC on test, bootstrap CIs by resampling movies (1,000 resamples), paired differences between
      models on the same pairs.
      `scripts/evaluation/evaluate.py` rewritten (`--split`, `--models name=glob` seed ensembles, slices, paired differences vs `--ref`). Reproduces the
      baseline files exactly (DINO cosine 0.673 / 0.733, VLM 0.739 / 0.816). Test balanced accuracy: MLP DINO 0.727, CLIP 0.685, DINO+CLIP 0.735,
      Qwen 0.734, place 0.703 (own pairs). DINO+CLIP and Qwen are tied with the VLM (CI includes 0), DINO is 0.012 below it. Files: `results/eval_before_test.csv`,
      `eval_before_test_vs_vlm.csv` (differences against the VLM), `eval_before_val.csv` (val, no CIs, for diagnostics).
- [x] Slices: negative tier; positive pairs by gap within the scene and by feature similarity; scene length; near-identical different-scene
      pairs at every cutoff of the sweep, shown against the cutoff, never one cutoff chosen on test.
      Neighbor negatives hardest (0.701 vs 0.752 far). Recall 0.742 at gap 1 to 2 falls to 0.571 at 21 or more, 0.732 to 0.636 by scene length,
      0.405 vs 0.964 by color similarity (below 0.3 vs above 0.7). Dropping near-identical negatives gains at most 0.01 (880 removed at 0.60).
      Per-pair facts in `data/pair_slices.csv` (`scripts/data/build_slices.py`).
- [x] Shot-scale proxy: largest person-box share of the frame, bin into wide, medium, close-up, accuracy by shot-scale pair.
      MovieNet `img_1` boxes only (27% of pairs, 9,151 test pairs), terciles of the train shots (0.291, 0.490). Wide against close-up is worst for DINO
      features (0.700 vs 0.751 same scale), not for Qwen or the VLM. Cells are 1,000 to 2,000 pairs, CI half-width about 0.025.
      Surprise: boxes are on all 3 keyframes per shot, not one (CLAUDE.md corrected), so `img_1` boxes are exact for the frame the models see.
- [x] Number of people in view (from boxes): 1, 2, 3 or more per shot, no consistent trend, cells of 420 to 3,300 pairs.
- [x] Report: `results/eval_before.md` (tables generated by `scripts/evaluation/eval_report.py` from the CSVs, 3-line readings in
      `results/eval_readings_before.md`, every quoted number checked against the table cells).

### 7b. After the fallbacks and final report

- [x] Rerun `evaluate.py` on the fallback models (`<family>_fb`, and `<family>_fbc` as the ablation) on test and on val, same slices and
      resamples, write `results/eval_after.md` plus a before/after table per slice (paired differences against the same family before).
      Files: `eval_after.md`, `eval_before_after.md`, `eval_centering.md` (`_fbc` minus `_fb`; gain +0.002 to +0.016, on far negatives, other-movie accuracy -0.027 to -0.052).
- [x] Write the final `results/eval.md`: one table per slice, a 3-line reading under each, built from the 7a and 7b files.
- [x] After task 8: rerun the shot-scale and people-count slices with detector boxes so they cover all pairs, not 27%.
      Detector boxes cover 79% of test pairs (26,280 with boxes on both shots, was 9,151). `data/pair_slices_det.csv`, `results/eval_after_det_test.csv`, `results/eval_det_slices.md`.
      Two corrections: wide+close is the lowest cell for every model (Qwen 0.736, VLM 0.730), and many-people pairs are easiest for Qwen and the VLM (3+3 0.775 against 1+1 0.730).

## 8. Person blackout ablation

- [x] Run an off-the-shelf person detector on `img_1` of every shot in the test pairs (and train if needed). Compare
      its boxes with MovieNet `img_1` boxes on the movies that have them (only 247 of 318 movies, 27% of pairs have boxes on both shots).
      It also fixes the coverage of the 7b shot-scale and people slices. New GPU code: movienet interpreter, memory cap 50%, try 2 batches first.
      Faster R-CNN v2 (COCO, `/home/jerry/models/fasterrcnn`), 480 px, all 183,305 shots of all 318 movies in 76 min (40 img/s, 3.9 GiB), boxes in `data/boxes/`. Against MovieNet boxes
      (247 movies): recall 0.922, largest-share correlation 0.848, 1.8x as many boxes (MovieNet marks only cast). `results/detector_vs_movienet.csv`. Needed `MIOPEN_FIND_MODE=FAST` (153 s kernel search per new shape otherwise).
- [x] Re-extract features with people blacked out, and with a random same-size region blacked out (control).
      Evaluate the pretrained MLP and a retrained MLP (use the frozen task 6 setting, plus the fallback winner if it differs).
      Report the accuracy drop for each. Re-extraction is hours of GPU work (DINO 313 img/s, CLIP 318, Qwen 52): cap memory, resumable, dino and clip first.
      DINO and CLIP done (about 10 min per condition), Qwen not run (about 1 h each). 3 families x plain and `_fb` x 5 seeds, `results/blackout.md`, `blackout.csv`, `results/task8/`.
      Test balanced accuracy drop, people blacked: pretrained -0.089 to -0.126, retrained -0.035 to -0.055. The same-size random control costs the same (pretrained -0.086 to -0.125, retrained -0.034 to -0.063):
      person minus random AUC is -0.001 to -0.009 for DINO-based models (CIs include 0 after retraining), +0.013 for CLIP. No person-specific cost at this coverage: the blackout covers a mean 55.9% of the frame (control 51.0%).

### 8b. Follow-ups after task 8 (done)

Asked for by the user: lighter blackouts with area-matched controls (`person_shift`, `largest`, `largest_shift`), background-only (`keep`, `keep_shift`), paired CIs for the 7b cells, then Qwen blackout.
- [x] Item 4, paired slice contrasts: `scripts/evaluation/eval_slice_contrast.py`, `results/slice_contrast.csv`, section added to `results/eval_det_slices.md`.
- [x] Items 1 and 2: DINO and CLIP features for the five new modes (`features_<mode>/`), all training done (`results/task8b/`, 3 families x plain/fb x 5 seeds, pretrained and retrained).
- [x] Evaluate DINO, CLIP, DINO+CLIP: `results/blackout_b.csv`, `results/blackout_b.md` (readings in `blackout_b_readings.md`), 1,000 movie resamples.
      Result: with the area-matched control (`*_shift`, exact same mask moved) a retrained DINO or DINO+CLIP model loses LESS when people are removed than
      when the moved mask is removed: person minus person_shift AUC +0.025 [+0.019, +0.030] DINO plain, +0.022 [+0.017, +0.027] DINO fb, +0.021 [+0.016, +0.026] and
      +0.018 [+0.013, +0.022] DINO+CLIP; largest only +0.014 [+0.011, +0.019] and +0.013 [+0.009, +0.017] for DINO. CLIP shows none (+0.006 [+0.000, +0.012], +0.005 [-0.000, +0.010]).
      This revises the task 8 reading "no person-specific cost" (the first control covered 5 points less area).
- [x] Item 3, Qwen `person` and `person_shift`: `results/blackout_q.csv`, `results/blackout_q.md`. Retrained person minus person_shift AUC +0.015 [+0.010, +0.019] plain,
      +0.011 [+0.006, +0.015] fb, same direction as DINO. Qwen bf16 embeddings are not bit-identical on unaltered shots (cosine mean 0.9993, min 0.9952), so the
      sanity assert in `eval_blackout.py` got `--tol` (0.5 for Qwen, default 1e-3).
- Fixed on the way: `--score-on` extra feature sets now stay on the CPU (OOM at dino+clip), the sanity line range in `blackout.md` no longer includes the minus rows.

## 9. Retrieval version

- [x] For each anchor on the test movies, rank a pool of shots from its scene and from other scenes in the movie.
      Report recall@k and mAP for DINO, CLIP, concat and the thresholded-similarity baseline. Use the frozen final models (7b), and
      note it needs scores for pools of shots that may lack features (features exist only for shots in pairs.csv): extract the pool shots first.
      Done 2026-12-02 (`scripts/pipelines/run_retrieval.sh`, `build_retrieval_pool.py`, `retrieval.py`, `results/retrieval.md`, per-anchor `results/retrieval.csv`). Pool = all 105,420 labeled shots of the 64 test movies (features extracted into `features_pool/`),
      anchors = up to 100 per movie from scenes with 2+ shots (6,400), pool per anchor = the rest of the movie (median 1,541 shots). The `_fb` models were retrained with `--save-model` (identical to the old preds, max logit difference 0.000).
      mAP / hit@1: DINO+CLIP `_fb` 0.338 / 0.748, DINO `_fb` 0.319 / 0.740, Qwen `_fb` 0.311 / 0.690, CLIP `_fb` 0.244 / 0.655; cosine DINO 0.275 / 0.734, CLIP 0.206 / 0.638, Qwen 0.254 / 0.695; random 0.039 / 0.037; temporal reference (not a model) 0.836 / 0.940.
      Qwen `_fb` is clearly below DINO+CLIP `_fb` here (mAP -0.027, hit@1 -0.058), the reverse of the pair task. VLM and histogram baselines not run (reasons in the file).
      Failure analysis (`scripts/evaluation/retrieval_failures.py`, `results/retrieval_failures/`): hit@1 fails on 0.252 of anchors, 85.2% with a far-scene shot on top (adjacent scene 14.8%); by eye 14 of 40 recurring element, 9 lookalike, 8 label in doubt, 5 no place, 4 scene made of unrelated shots. Human review done (one annotator, all 40 blind): same 19, different 11, unsure 10; 6 of my 8 label-in-doubt calls confirmed, 13 of my other 32 also called same. Person-judged hit@1 roughly 0.87 (0.83 to 0.91) against 0.748 by the labels, top-1 only.
      Scene-weighted rerun done (`results/retrieval_scene.md`, 5,201 anchors): DINO+CLIP `_fb` mAP 0.282 / hit@1 0.539, DINO 0.263 / 0.521, Qwen 0.264 / 0.499, CLIP 0.202 / 0.456, cosine DINO 0.229 / 0.516, random 0.015 / 0.010. Same order as the shot-weighted table, lower numbers. Color near-duplicates (>= 0.80) are 0.063 of failures (`dup_check.md`).

## 10. Human check and error analysis

- [x] Make a sheet of 100 test pairs with images for the user to label same or different, plus a "can't tell" option.
      Compute human accuracy and the ambiguity rate once the user returns it.
      Two sheets built (not yet labeled), the SAME 100 items in the same order for two independent annotators: `results/human_check/sheet_a.html` and `sheet_b.html` (open in a browser, buttons Same / Different / Can't tell, "Download labels_a.csv" / "labels_b.csv"; progress is kept per browser under a separate key each), images in `results/human_check/img/` (tracked, so a clone works), `scripts/analysis/make_human_sheet.py`. Scoring should report each annotator against the key, Cohen's kappa between the two, and the can't-tell rate.
      100 test pairs from 53 movies (50 same-scene, 25 neighbor, 25 far, at most 3 per movie, seed 0), shuffled. Answer key `results/human_check/key.csv` (hidden from the user). Scored 2026-12-02 with `scripts/analysis/score_human_check.py` -> `results/human_check/scores.md`. Annotator A: 0.750 on answered items (0.660 strict, can't tell 0.12), B: 0.793 (0.650 strict, 0.18). Both answered 75 items, kappa 0.757 on those (0.527 on 3 answers). On the same 75 items: A 0.747, B 0.813, MLP Qwen `_fb` 0.760, DINO+CLIP `_fb` 0.747, zero-shot VLM 0.707. Human accuracy on same-scene pairs is the lowest cell (A 0.689, B 0.721). 75 items give a CI of about +-0.10, so models and humans tie.
- [x] Read 50 wrong predictions from the best model. Sort each one: close-up without background, returning place,
      unrelated shots in one scene label, scene label in doubt, true miss. Save `results/error_analysis.md` with
      the counts and 2 or 3 example images per category.
      Done 2026-12-02 (`scripts/analysis/error_sample.py`, `error_report.py`, `results/error_analysis.md`, sheets and `categories.csv` in `results/error_analysis/`): model MLP Qwen `_fb`, random sample of errors (seed 0, max 3 per movie), one rater. Close-up with no place in view 23 of 50, unrelated content in one scene 9, returning place 7, label in doubt 5, true miss 6.

- [x] Task 10 recheck, blind. DONE 2026-12-02 (`scripts/analysis/score_recheck.py`, `results/error_analysis/recheck/scores.md`, `derived_categories.csv`, section in `results/error_analysis.md`). Result: close-ups are NOT over-represented among errors (no place: errors 9/50 = 0.180, controls 4/26 = 0.154), rater scene answer opposite to the label on 16/40 = 0.400 of answered errors against 2/23 = 0.087 of controls (p = 0.009, all in missed-same errors, 12/18), derived categories agree with the first pass on 23/50 (kappa 0.331), true_miss 27 of 50. Sheet BUILT 2026-12-02 (`scripts/analysis/make_recheck_sheet.py`): `results/error_analysis/recheck/sheet_recheck.html` (open in a browser, "Download labels_recheck.csv" when done, save it in that folder),
      76 items = the 50 sampled errors of `qwen_fb` plus 26 correct controls (same tier mix, half as many, <= 3 per movie), shuffled, 47 movies. The old `sheet_*.jpg` print `truth=`, so they were not reused.
      Do NOT open `key_recheck.csv` (item, pair_id, kind error|control, orig_item, label, tier) before labeling. Per item two truth-free answers: scene (same / different / can't tell) and place (no place / same place / different places).
      Written after the labels arrived: `scripts/analysis/score_recheck.py`. Categories are derived from the answers plus the key, rules in the docstring of `make_recheck_sheet.py`
      (no place -> close_up; model said same: different places -> true_miss, same place -> label_doubt if rater said same scene and tier neighbor, else returning_place; model said different: different places -> unrelated_in_scene, same place -> true_miss).
      Score: Cohen's kappa of derived categories against `categories.csv`, the share of items where the rater's scene answer differs from the key on errors against on controls (the label-doubt rate, my by-eye count was 5 of 50 and I undercounted in the retrieval review),
      can't-tell rate, and a corrected category table in `results/error_analysis.md`. Controls exist so the rater cannot assume every item is an error. About 25 minutes of the user's time.

## 11. Follow-ups if time allows
- [x] CLIP uses a center crop and drops about 40% of a wide frame's width (DINO squashes the full frame instead). Rerun CLIP on the full frame to see whether the cropped sides matter.
  Done 2026-12-02 (`clip_full`, `results/task11.md`): full frame +0.018 cosine, +0.027 plain MLP, +0.022 `_fb` balanced accuracy (all CIs clear), gain only where a shot is medium or close;
  with DINO only +0.002 to +0.005. Blackout on the full frame: CLIP now agrees with the other families (person minus moved mask AUC +0.027 / +0.023), the crop caveat is settled.
  DINO+CLIP-full `_fb` val AUC 0.8341 vs Qwen `_fb` 0.8292: a tie by the headline rule that would go to DINO+CLIP-full, left for the user to decide.

- [x] Rerun at lower resolution to see whether resolution limits accuracy.
  Done 2026-12-03 (`extract_features.py --downscale`, `run_followups.sh lowres`, `results/task11.md`): 50% changes nothing (-0.001 to +0.001), 25% (about 99x60) costs 0.004 to 0.006 balanced accuracy.
  Resolution does not limit accuracy; the signal is coarse.
- [x] Use all 3 keyframes per shot (mean of features) and compare with `img_1` only.
  Done 2026-12-02 (`mean_keyframes.py`, `run_followups.sh kf`, `results/task11.md`): +0.008 balanced accuracy for DINO cosine, +0.011 to +0.013 for the MLPs (AUC +0.013 to +0.015, CIs clear),
  as large for `_fb` as for plain. Qwen rerun on 3 keyframes 2026-12-03 (`kf_qwen0`, `kf_qwen2`, `kf_qwen`): +0.014 plain, +0.011 `_fb`. Like-for-like val AUC: Qwen `_fb` kf3 0.8432,
  DINO+CLIP `_fb` kf3 0.8408 (gap 0.0024, a tie by the headline rule, tie-break to the cheaper DINO+CLIP): headline question for the user.
- [x] Use the `story` segments as an extra, looser negative tier or as a looser definition of setting.
  Done 2026-12-02 as slices (`story_slices.py`, `results/task11.md`): same-story neighbor negatives are harder for the learned models and the VLM (-0.051 to -0.072 balanced accuracy, CIs clear)
  than for cosine and histogram, inside shot-distance bins too: the models respond to a coarser setting than the scene label.
- [x] If fresh pairs (fallback b) help: extract features for ALL shots of the train movies (not only those in pairs.csv) so fresh pairs also
      bring new shots. DINO about 20 min for 400k shots, CLIP the same, Qwen about 2 h. GPU cap and resumable, movienet interpreter.
  DINO and CLIP done 2026-12-03 (`data/train_shots.csv` 285,621 shots, `--pool-shots`, `run_followups.sh alltrain`): test AUC +0.002 (CIs clear), balanced accuracy unchanged. Val gain +0.0024 / +0.0026
  passed the pre-set 0.002 rule, so Qwen ran too (`alltrain_qwen`, 2026-12-03): AUC +0.003, balanced accuracy +0.001 (CI around 0), val 0.8292 to 0.8322. New shots add less than new movies.
  Best epochs move to 73 to 100, the 100-epoch budget now cuts the runs short (not tuned).
- [ ] Optional: a Colab fallback (tar of features, pairs.csv and the training scripts, about 2.8 GB) if the local GPU hangs again.
- [x] Optional: train on a few train movies only (learning curve) to see whether more movies would help, since the MLP overfits to movie style.
  Done 2026-12-02 (`learning_curve.py`, `results/task11.md`): 25/50/100% of the 190 movies, 3 nested subset draws, DINO, DINO+CLIP, Qwen, plain and `_fb`. Each doubling adds +0.005 to +0.010
  test AUC and the second doubling as much as the first: not flattened, more movies would help. Qwen `_fb` gains most (+0.010 per doubling); `_fb` on 25% matches plain on 100% for DINO and DINO+CLIP.

## 12. Write-up inputs

- [x] Produce final figures: example grid, accuracy by tier, accuracy by slice, blackout drop, error categories.
      Done 2026-12-02: `scripts/reporting/make_figures.py` -> `report/figures/fig_{examples,tier,slices,blackout,errors}.png`, all read from the generated CSVs (error figure uses the blind recheck). Histogram recall 0 under color similarity 0.3 is by construction (val cutoff 0.414).
- [x] List the numbers that replace the placeholders in the proposal (movie counts, pair counts, accuracies) in
      `results/NOTES.md` so the proposal doc can be updated. Include the plan changes: 5 seeds instead of 3, the VLM and Qwen embedding
      baselines, the fallbacks (b changes the training data, c is transductive), boxes on all 3 keyframes, the person-box coverage of 27%.
      Done 2026-12-02: `scripts/reporting/proposal_numbers.py` -> `results/proposal_numbers.md` (generated tables plus the plan-change list), short entry in NOTES. The proposal doc itself was not read or edited (no link available), the user pastes the numbers in.
- [x] Final report (asked for 2026-12-02): `report/report.md` (Obsidian markdown, conference structure, figures in `report/figures/`), checked by `scripts/reporting/check_task12.py` (helpers, proposal_numbers reproducible, cross-file cells, every 3-4 decimal number in the report found in a generated results file, image links).

## 13. Further analysis (README section 6), answerable now

Source: README section 6 (A to D). Listed 2026-12-02, none run yet. Rules for all of them: the movienet interpreter with `-I` (full path), one script per item taking paths as arguments,
fixed seeds, bootstrap CIs by movie (reuse `evaluate.py` helpers), choices by val only, test numbers are descriptive, readings quote generated table cells, write results to
`results/further_<id>.md` (+ csv) and a short line in `results/NOTES.md`. Say which analyses were planned in advance (all of these were) because many contrasts are read without correction.
Inputs that already exist: `data/pairs.csv` (pair_id = row number), `data/pair_hist.csv` (histogram similarity), `data/pair_slices_det.csv` (gap, scene length, box share, people),
`data/audit_movies.csv`, `features/{dino,clip,qwen,place}/`, `results/preds_*_{0..4}.csv` (plain), `_fb_`, `_fbc_`, `results/preds_base_*.csv` (cosine, histogram, VLM), `data/boxes/`, `meta.v1.zip`.
Recommended first batch: A1, B1, C1 (minutes, they say whether the gap is calibration, features or label noise). Then B3, A3, B2, D1, D2, C4.

### A. What the MLP learns
- [x] A1, does the MLP add anything beyond cosine and color? Per pair, build a small table: cosine of DINO, CLIP, Qwen, histogram similarity (`pair_hist.csv`). Fit logistic regression on
      train pairs, pick C on val, score test with the same AUC and balanced accuracy rule, paired difference against the MLP `_fb` of the same family (`evaluate.py`, identical pairs).
      Reading: MLP clearly higher means it uses more than similarity and color, a tie means the learned gain over cosine is a reweighting.
  Done 2026-12-03 (`further_a1.py`, `results/further_a1.md`): `_fb` minus LR(cosine + histogram) +0.035 DINO, +0.041 DINO+CLIP, +0.046 Qwen balanced accuracy (CIs clear), still +0.039 / +0.044 against the 4-similarity LR; CLIP `_fb` ties (+0.002). Not a reweighting. Histogram adds +0.028 to DINO cosine.
- [x] A2, which input channel? Add a flag to `train_pair_mlp.py` (`--channels product|diff|both`, default both) that keeps only `f(a)*f(b)` or only `|f(a)-f(b)|` in `PairMLP.pair_features`,
      standardize as before, frozen hyperparameters, 5 seeds, plain and `_fb`, DINO first. A small training run, same cost as the task 6 grid cell. Compare val AUC, then test.
  Done 2026-12-03 (`--channels`, `run_further_analysis.sh a2`, `further_a2.py`, `results/further_a2.md`): DINO, DINO+CLIP, Qwen, plain and `_fb`. Product only: val AUC slightly lower for every model, test -0.001 to -0.007; |difference| only: val 0.7750 to 0.8007 against 0.8048 to 0.8292, test -0.021 to -0.028. The MLP reads per-dimension agreement; both halves stay.
- [x] A3, movie / scene / shot variance share. Per family, on all cached shots of the 318 movies: total variance per dimension split into between-movie (movie means), between-scene within movie
      (scene means minus movie mean), and residual (shot). Report shares per family, and the same on the unit-normalized features. Needs the shot to scene map (annotations or `pairs.csv` scene ids).
      Reading: a large movie share explains the overfit to movie style and why fresh pairs and centering help.
  Done 2026-12-03 (`further_a3.py`, `results/further_a3.md`): movie share 0.073 DINO, 0.089 place, 0.163 to 0.187 CLIP / CLIP full / Qwen; scene above chance 0.156 to 0.207; shot 0.48 to 0.58. Modest, does not predict the centering gain (Qwen high share, no gain); follows its other-movie cost.
- [x] A4, why is CLIP weaker than DINO untrained? From the cosine of each family, within-scene against between-scene distributions per tier (neighbor, far), d-prime and AUC per family and tier with movie bootstrap.
      Reading: separation quality, or something else (the crop, see C3).
  Done 2026-12-03 (`further_a4.py`, `results/further_a4.md`): CLIP cosine AUC -0.036 / -0.034 below DINO (neighbor / far), d' 0.650 vs 0.831; full frame halves the gap (-0.016 / -0.013). Against other movies CLIP is better (+0.034, full +0.048): CLIP tells movies apart, DINO scenes.

### B. Why pairs fail
- [x] B1, cross-movie scale problem. For each model (cosine, MLP plain and `_fb`, VLM): pooled test AUC against the mean of per-movie AUCs (movies with both classes), plus the spread of per-movie balanced accuracy
      at the global cutoff and the gain if each movie had its own best cutoff chosen on its own val-like half (descriptive only, label it as an oracle bound).
      Reading: within-movie AUC much higher than pooled means the single cutoff and score scale lose accuracy, which centering partly fixes.
  Done 2026-12-03 (`further_b1.py`, `results/further_b1.md`): no scale problem. Mean per-movie AUC minus pooled -0.003 to +0.005 for all 13 scorers, cross-fitted per-movie cutoff (oracle) -0.005 to +0.002. Per-movie balanced accuracy sd 0.033 to 0.046.
- [x] B2, which movies are hard. Per test movie (and val for choosing nothing): balanced accuracy and AUC of the headline model against movie properties: color variance, black and white, scene count, mean scene length,
      people share, fraction of dark shots (`audit_movies.csv`, `pair_slices_det.csv`), and from `meta.v1.zip` (`meta/<imdb_id>.json`) genres, runtime, rating, year parsed from the title (311 of 318).
      Spearman correlations with movie bootstrap CIs, and per-genre cells for the big genres only (Drama 193, Thriller 119, Action 90 of 318 movies, the test set has 64 movies so cells are small).
      Read the metadata zip with `python -I` (untrusted data), no pickle involved.
  Done 2026-12-03 (`further_b2.py`, `results/further_b2.md`): only mean scene length replicates on val (rho -0.474 / -0.540 Qwen `_fb`, -0.480 / -0.553 DINO+CLIP `_fb`). Color, saturation, dark shots, runtime, rating: nothing. No black-and-white movie in val/test. Action harder / Drama easier for DINO+CLIP, confounded with scene length.
- [x] B3, same place but different scene. On the 25 test movies with `place_tag`: split neighbor and far negatives into same tag and different tag, report accuracy for each, and positives whose two shots have different tags.
      Caveat to state: tags are coarse (one tag can cover different physical places), only 25 test movies.
      Cast (folded in 2026-12-02 after the recheck and G1): per shot the set of named MovieNet `pid`s over all 3 keyframes (drop None and `others`; 838 of 1,726 boxes lack a pid in tt0047396, so report coverage).
      Split negatives into shares a character / named people but none shared / unknown, and positives the same way; false-same and missed-same rates per split for all 17 models, within fixed
      histogram-similarity bins (bins fixed before looking, e.g. quintiles of val pairs) so cast is not color again. No frames read, 247 movies with boxes.
  Done 2026-12-03 (`further_b3.py`, `results/further_b3.md`): inside color bins, shared place tag +0.152 to +0.235 false-same on neighbors (learned), shared character +0.27 to +0.30 for CLIP and VLM, +0.12 to +0.14 DINO; different-cast positives missed more (VLM -0.314, DINO -0.13 to -0.15). Positives always share the scene's tag, so that sub-question is vacuous.
- [x] B4, GPU, color-bound features. Needs a re-extraction of DINO and CLIP on grayscale (or histogram-equalized) frames of the test pairs, GPU cap 0.5, a few batches first, then recompute recall by color-similarity bin
      (about 10 min per family, `extract_features.py` with a new mask or transform mode like `blackout.py`). Not answerable from existing files.
  Done 2026-12-03 (`--gray`, `run_further_analysis.sh gray b4`, `further_b4.py`, `results/further_b4.md`), DINO and CLIP full frame on all 183,305 shots: retrained on gray DINO `_fb` -0.025, CLIP full `_fb` -0.018 balanced accuracy, cosine -0.014 / -0.022. Low-color-similarity recall rises only via a looser cutoff; AUC inside that bin falls. Color is signal, not just a lure.

### C. Models and the ceiling
- [x] C1, do the VLM and the MLP fail on the same pairs? On the shared test pairs (the VLM scored all test pairs): 2x2 table of correct and wrong at each model's val cutoff, McNemar test, overlap share of errors,
      then a combiner (logistic regression on the two scores, fitted on val pairs, applied to test) with a paired difference against the better single model. Different errors mean an ensemble helps, overlapping errors mean label ambiguity.
  Done 2026-12-03 (`further_c1.py`, `results/further_c1.md`): error overlap with the VLM 0.468 Qwen `_fb`, 0.428 DINO+CLIP `_fb`; MLPs win on positives, VLM on negatives. Val-fitted combiner VLM + Qwen `_fb` + DINO+CLIP `_fb` 0.767 (+0.020 over DINO+CLIP `_fb`); two MLPs alone 0.763, VLM adds +0.003.
  Larger VLM (user, 2026-12-03): Qwen3-VL-4B zero-shot `results/vlm4b.md`: better than the 2B on val (AUC +0.020), test 0.747, ties the `_fb` MLPs, so verdict (d) holds against the 2B only; ensemble with the 4B 0.771. Follow-ups `*_vlm4b.md`.
  Reported as a row (user, 2026-12-03): `results/ensemble.md`, full breakdown. Gain on negatives only; recall on hard positives below Qwen `_fb` (sim < 0.3: 0.436 against 0.538). Not the headline (in-sample val AUC).
- [x] C2, human ceiling. Done in task 10 (`results/human_check/scores.md`): humans 0.750 and 0.793, models 0.747 to 0.760 on the same 75 items, a tie. Still open from it: model accuracy on items where the annotators agree against where they differ (small cells).
  Follow-up done 2026-12-03 (`further_c2.py`, `results/further_c2.md`): on the 12 items where both annotators agree against the label, all three models (Qwen `_fb`, DINO+CLIP `_fb`, VLM) are right on 2; where both agree with it (54) on 0.889 to 0.926. The models side with the people.
- [x] C3, GPU, CLIP center crop (also item 11). Rerun CLIP on the full frame (squash like DINO), retrain, compare with the crop version.
  Done in task 11 (`clip_full`, `results/task11.md`).
- [x] C4, learning curve. Retrain the frozen MLP (plain and `_fb`) on 25%, 50% and 100% of the 190 train movies (nested subsets chosen by seed), 5 seeds, score val and test.
      A flat curve means a ceiling, a rising one means data is the limit. The all-train-shot extraction (item 11) is only needed for the `_fb` fresh-pair gain with more shots.
  Done in task 11 (`learning_curve.py`, `results/task11.md`): +0.005 to +0.010 test AUC per doubling, not flattened.

### D. Blackout follow-ups
- [x] D1, is the background signal just color? HSV histogram similarity (same code as `pair_hist.py`) computed on the background only (person boxes from `data/boxes/` blacked, or set to the mean color) against people only,
      then the same threshold rule (cutoff on val), balanced accuracy and AUC on test. Reads the frames, so run it per movie, resumable. If background-only histograms recover most of the accuracy the signal is color and place.
      Costume and lighting (folded in 2026-12-02): the person-region histogram similarity doubles as the costume cue. In the same frame pass add brightness and contrast per frame (mean and sd of V) as the lighting cue.
      Then, like G1 (`false_same_color.py`), compare each cue on the errors against correct calls for all 17 models, within the same histogram-similarity bins, because lighting overlaps with color.
  Done 2026-12-03 (`further_d1_frames.py` -> `data/shot_stats/`, `further_d1.py`, `results/further_d1.md`): people pairs, background-only histogram 0.666, people-only 0.678, whole frame 0.694; brightness 0.609, contrast 0.577. Color is spread over the frame; background color alone is far below the models. Costume and lighting explain errors only weakly inside color bins.
- [x] D2, movie look or place? Using the masked features already extracted (`features_<mode>/`) and the `other_movie` tier (main=0) of `pairs.csv`: same-movie against other-movie score separation and balanced accuracy
      for plain, person-blacked and moved-mask conditions. Separates movie style from place.
      Style (folded in 2026-12-02): this is the style test. Inside one movie the overall look (grading, film stock, aspect) is mostly constant, so it cannot separate scenes of one movie; what varies per scene is covered by color (G1) and lighting (D1).
  Done 2026-12-03 (`further_d2.py`, `results/further_d2.md`): people carry movie identity (person minus moved mask, movie AUC -0.016 to -0.026 for CLIP full, Qwen, DINO+CLIP), the rest of the frame carries the scene (retrained scene AUC +0.013 to +0.026). DINO: no movie-identity effect.
- [x] D3, GPU, heavy, optional: mask by region type with a segmentation model. Only if D1 and D2 are inconclusive.
  Run anyway at the user's request (2026-12-03): SegFormer-B2 ADE20K regions (person, structure, nature, objects), DINO `_fb`, area-matched moved-mask control (`segment_regions.py`, `run_further_analysis.sh seg d3x d3`, `further_d3.py`). 
  Done 2026-12-03 (`results/further_d3.md`): after retraining, structure, nature and objects are each worth what an equal area elsewhere is worth (g minus shift AUC +0.005,
  -0.001, -0.001); people less (+0.010 [+0.006, +0.015]). The scene signal is spread over the non-person frame, not held by one region type. Losses follow area.
  Mask check (`scripts/blackout/check_regions.py`, `results/region_check.md`): person pixels inside detector boxes 0.940 (chance 0.697); by eye 30 of 40 frames clean, 4 clear errors.
  Other families moved to task 14 (`d3clip`, `d3clip_train`, `d3dinoclip_train`; `d3v3` only if DINOv3 replaces DINO v1).

### F. Boundary AP as a secondary, literature-facing metric (proposed 2026-12-02; DROPPED by the user 2026-12-05)
- [-] F1 (dropped, not run), boundary AP from the pair scorer. For each test movie take every pair of consecutive labeled shots (i, i+1), score it with the `_fb` models (and cosine and histogram baselines), boundary score = minus the same-scene score,
      ground truth = a scene boundary between i and i+1. Mean over movies of per-movie AP (the MovieNet definition, MovieNet supplement C.5), plus mIoU if cheap. Features for all 105,420 test shots and the `_fb` weights already exist (`features_pool/`, `results/task9/model_*.pt`), so no extraction is needed.
      Label it clearly: no temporal context, frozen features, adjacent-shot pairs only, so it is NOT comparable with MS-LSTM 0.465, ShotCoL 53.4 or BaSSL 57.4 (they use context windows, trained boundary heads and pretraining). Use it as a reference row next to the temporal reference of task 9, never as a headline or to pick a model.
      Caveat: consecutive shots are mostly same-scene pairs (in the sample movie tt0047396, 122 boundaries over 791 consecutive pairs), so AP depends on a rare class and on how the scorer treats very similar adjacent shots. Count the boundary share on the test movies before quoting it.

### G. Follow-up from the task 10 recheck (2026-12-02)
- [x] G1, false-same color lure: `scripts/evaluation/false_same_color.py` -> `results/false_same_color.md`. False-same errors have somewhat higher color similarity than correct negatives (AUC 0.645 neighbor, 0.606 far), the histogram baseline gets 0.507 and 0.631 of them right, 6 of 20 sampled different-place errors are above its cutoff. Color is a part, not the main cause. Extended to all 17 models (`--models`, `false_same_color.csv`, readings in `false_same_color_readings.md`): AUC above 0.5 for every model, highest for DINO and DINO cosine (neighbor 0.704 to 0.717), lowest for CLIP and Qwen (0.623 to 0.645), VLM 0.693. Audit: the above-0.5 AUCs and that order follow from score-color correlation (rho), only the VLM (DINO-level AUC at rho 0.267) and the `hist right` shares are informative.
- [x] G2, redo the retrieval human review with controls (top-1 failures, true top-1 hits, random far shots), because the "person-judged hit@1 about 0.87" figure has no control. Optional, about 15 minutes of the user's time, otherwise label the 0.87 uncontrolled in the write-up.
  Sheet built 2026-12-03 (`make_retrieval_review.py` -> `results/retrieval_review/sheet.html`, 80 items: 40 new failures, 20 true top-1 hits, 20 random far shots, hidden key `key.csv`). Done 2026-12-05: the user labeled all 80 (`labels.csv`), `results/retrieval_review/scores.md`. Same on failure 0.575, hit 0.950, far 0.050: the controls validate the rater. Corrected share of wrong top-1 shots read as the same scene s = 0.583 [0.389, 0.778]; person-judged hit@1 of the sheet's model 0.895 [0.846, 0.944] (label 0.748), so the uncontrolled 0.87 holds up. Report, speaker notes, README, NOTES updated.

### E. Related work check (2026-12-02)
- [x] Done 2026-12-02 (CAT not readable, see NOTES section "Related work, read in full"). Read the papers in full and record in `results/NOTES.md` which of our findings agree or differ: Baraldi et al. 2015 (Siamese shot pairs), ShotCoL, ScN, BaSSL, CAT, MovieNet, REFRAMED (MovieNet over-segmentation claim), ComicScene154, scene bias in action recognition (Choi 2019, Zhou 2025).

### H. Audit 2026-12-02
- [x] Whole-repo audit and all fixes (details in NOTES, "Audit 2026-12-02"). `scripts/evaluation/selfcheck.py` (sampler rules, headline cells) passes.
      CLIP blackout controls not area-matched inside CLIP's crop (person 0.683 vs shift 0.560 black, `results/clip_crop_area.csv`): CLIP's keep advantage is a crop artifact, the person rows are conservative; caveat in `blackout_b.md`, full-frame CLIP rerun in task 11 would settle it.
      Place vs DINO at equal training data: tie (plain -0.002 [-0.011, +0.010], `_fb` +0.012 [-0.001, +0.027] DINO minus place, `eval_place_data_*_test.csv`).
      Fallback trigger was read on test; val gives the same decision (DINO+CLIP AUC +0.008 [-0.002, +0.018] vs VLM, `eval_before_val_vs_vlm.csv`), disclosed in `eval.md`.
      Color-lure readings reworded, helpers merged, trainer defaults = frozen setting, run records and task 9 weights added to `pack_preds.sh`.

### P. Poster, 24 x 36 in portrait (2026-12-03, user request; CHANGED 2026-12-04: landscape 36 x 24 in, three-keyframe hero chart, rebuilt in task 14 write-up)
- [x] `poster/`: panel text `panels/*.md` (494 words incl. references, sources in hidden comments), figures at print size `figures/p1..p7` (`scripts/reporting/make_poster_figures.py`),
      one-page draft `poster_draft.pdf` + `poster_preview.png` (`scripts/reporting/build_poster.py`, prints block heights, fails on overflow), layout, fonts, colors and checklist in
      `poster/README.md`, Q&A crib sheet `poster/speaker_notes.md`. CLIP row is the full-frame run (0.722), the report table still has the crop (0.700).
- [x] Add the D3 result to panel 4 when it lands. Done 2026-12-03: third bullet in panel 4, panel 6 Evidence bullet shortened, still one page.

## 14. Three keyframes for the headline, DINOv3, D3 for more families (2026-12-03, user request; rules fixed before any result in NOTES "Task 14")

**Status: DONE 2026-12-04 (experiments and write-up).** Started on the user's go, 2026-12-03 ("continue task 14"). Earlier: the user took 14a and 14b off the queue on 2026-12-03 ("remove everything from DINOv3 onward, pre-download the model but no GPU
job"). Start a step only when the user says go. Done so far: code and runner prepared (no GPU run), DINOv3 weights downloaded
(`/home/jerry/models/dinov3-vitb16`, `facebook/dinov3-vitb16-pretrain-lvd1689m`, 343 MB, gated, accessed with the user's HF login; DINOv3ViTModel,
768-d, 4 register tokens, processor resizes the whole frame to 224x224 with no crop, like DINO v1).

**Order and scope (agreed with the user 2026-12-03; nothing starts before the user says go).**
1. `dinov3` full run (the 10-movie pilot only checks that it runs), then the val rule decides: DINOv3 replaces DINO v1 only if DINOv3 `_fb` val AUC
   beats DINO `_fb` by more than 0.005.
2. Three keyframes for every headline scorer: `kf3x`, `vlm0`, `vlm2`, `kf3eval`. `d3clip` (CLIP extraction) can run any time; `d3clip_train` too.
   `d3dinoclip_train` waits for step 1, because DINO+CLIP becomes DINOv3+CLIP if DINOv3 wins.
3. Only if DINOv3 wins: redo everything DINO v1 went through, with DINOv3 in place of DINO v1 and DINOv3+CLIP in place of DINO+CLIP. Settings stay
   frozen: no new hyperparameter grid, no new fallback screening (the `_fb` setting and the MLP size stay as chosen on DINO v1). Covers:
   cosine, plain, `_fb` and `_fbc` MLPs; slices and breakdowns; three keyframes; person blackout (random, person, largest, keep and their moved-mask
   controls, pretrained and retrained); D3; retrieval; place-movie comparison; task 11 (learning curve, resolution, all train shots, story slices);
   task 13 A1 to A4, B1 to B4, C1, C2, D2 and the color lure. About 10 h of GPU in 8 or so background runs, plus every DINO number in the report,
   poster and speaker notes. Not redone (no DINO in them): VLM, histogram, CLIP alone, Qwen, D1, human check labels.
4. Qwen3-VL-Embedding-8B last, only on the user's go: compared with Embedding-2B (8B `_fb` val AUC above 2B `_fb` + 0.005). Weights 16 GB do
   not fit the card, so part of them sit in RAM (`extract_features.py --gpu-gib`); speed not measured (guess 4 h or more per extraction, 2B 58 min).
   Scope: one result row on img_1, plus three keyframes if it wins. No blackout or D3 sweep (14 more extractions, days of GPU). Runner step to add.
   - [x] Pilot (2026-12-04, user request, NOTES "Qwen3-VL-Embedding-8B pilot"): own int8 weights, group 32, cosine to exact bf16 0.99872 mean (bf16 batch noise
     0.99919), 19.52 img/s, 12.1 GiB card total, main extraction projected 2.61 h. GGUF Q8_0 (llama.cpp Vulkan): 0.99553, 8.94 img/s, so own int8 g32 wins.
   - [x] Full extraction and `_fb` MLPs (2026-12-04, user's go; `scripts/pipelines/run_qwen8b.sh`, tables `results/qwen8b/qwen8b.md`, NOTES "Qwen3-VL-Embedding-8B full run"):
     extraction `extract_features.py --int8-group 32` per split (train 90 min, val 31 min, test 31 min, 20 img/s), plain and `_fb` MLPs at the frozen settings.
     Val rule PASS: 8B `_fb` AUC 0.8440 against 2B `_fb` 0.8292 (+0.0148). Test: 8B `_fb` 0.762 / 0.842, +0.011 [+0.006, +0.015] balanced accuracy over the
     2B `_fb` (AUC +0.015 [+0.011, +0.018]); neighbor +0.005 [-0.000, +0.011], far +0.016 [+0.011, +0.021]. Plain 8B 0.754 ties the 2B `_fb` (+0.003 [-0.001, +0.007]).
     Three keyframes for the 8B ("if it wins") moved to task 15.

**Why.** (a) The MLPs gain +0.011 to +0.014 from three keyframes (task 11: Qwen `_fb` 0.762, DINO+CLIP `_fb` 0.758) but the VLM only ever saw img_1, so
"MLP ties the VLM" is only tested on one keyframe. Put the remaining headline scorers on three keyframes. (b) We use DINO v1 (2021, ImageNet-1k);
DINOv3 (2025) is the same size but trained on far more data: does a newer self-supervised encoder of equal size help?

**Rules (pre-registered).**
- Three-keyframe score per scorer: MLP and cosine = mean of the three keyframe features (task 11); CLIP full frame the same; histogram = mean of the three
  keyframe histograms per shot; VLM 4B = mean of its scores on the three same-index keyframe pairs (img_k of both shots, both orders each); combiner refit
  on the 4B's 4,000 val pairs. Cutoffs: max balanced accuracy on val, as always. Slices keep their img_1 definitions. The VLM 2B is not rerun.
- Only the headline scorers move to three keyframes. Blackout, D3, slices, human check, retrieval stay on img_1 (the task 11 gain is uniform across
  families and settings, so within-setup contrasts should not change). Place features exist once per shot: no three-keyframe version.
- MLP against VLM on three keyframes = the paired test difference, descriptive. Headline model rule unchanged (val AUC, tie within 0.005 goes to the simpler model).
- DINOv3 counts as better than DINO v1 only if val AUC of DINOv3 `_fb` beats DINO `_fb` by more than 0.005 on the same pairs. If so, ASK the user before
  rerunning anything built on DINO v1 (blackout, D3, retrieval, poster). Never decide from test numbers.
- D3 for more families (user, 2026-12-03, after the mask check in `results/region_check.md`): CLIP full frame and DINO+CLIP full `_fb`, same
  SegFormer maps (no new segmentation), same 8 conditions, same report (`further_d3.py --preds --label`). Read retrained g minus shift as in task 13.
  D3 for DINOv3 (`d3v3`, `d3v3_train`) runs ONLY if DINOv3 replaces DINO v1 under the rule above and the user says so; as an extra row it needs no D3.
  Qwen embedding is not included (8 masked extractions at about 60 min each).
- The DINOv3 pilot (10 movies) is a smoke test, not a quality test: 10 movies are far too few to tell better from worse. Full extraction takes about
  10 minutes, so the order is pilot (does it run), full run, then the val rule decides.

**Steps** (one step per background Bash call, run in the foreground of that call, never `&` or `nohup`; each under 2 h). Before every GPU step:
`/home/jerry/miniconda3/envs/movienet/bin/python -I -c "import torch;print(torch.__version__)"` must print `2.11.0+rocm7.13.0`. Then
`scripts/pipelines/run_dinov3_keyframes.sh <step> > logs/task14_<step>.log 2>&1`.

| step | what | GPU | estimate | outputs |
|---|---|---|---|---|
| (code) | add a `dinov3` encoder to `extract_features.py` (AutoModel, CLS token, `--model dinov3`); only when no job runs extract_features.py | no | 10 min | |
| dinov3 pilot | `extract_features.py --model dinov3 --model-path /home/jerry/models/dinov3-vitb16 --limit 10 --out-dir features_pilot/dinov3`, then `check_features.py --features-dir features_pilot/dinov3 --pairs data/pairs.csv`; watch `rocm-smi --showmeminfo vram` | yes, 50% cap | 2 min | gate: runs, 768-d, no NaN, shots differ, VRAM total well below 16 GB, speed near DINO v1 (313 img/s) |
| `dinov3` | full extraction (183,305 shots), cosine baseline, `_fb` MLPs on DINOv3 and DINOv3+CLIP (5 seeds), evals against DINO v1 (test paired, val for the rule) | yes, 50% cap | 30 min | `features/dinov3/`, `results/task14/preds_base_dinov3_cos.csv`, `preds_dinov3_fb_?`, `preds_dinov3_clip_fb_?`, `eval_dinov3_{cos,fb,clip_fb}_test.csv`, `eval_dinov3_val.csv` |
| `kf3x` | CLIP full frame on keyframes 0 and 2, mean of three, `_fb` MLP; histogram on three keyframes (CPU part, about 10 min) | yes, 50% cap | 25 min | `features_kf0/clip_full`, `features_kf2/clip_full`, `features_kf3/clip_full`, `results/task14/preds_clip_full_kf3_fb_?`, `data/pair_hist_kf3.csv` |
| `vlm0` | Qwen3-VL-4B on keyframe-0 pairs, 37,268 pairs (33,268 test + 4,000 val), `--vram-frac 0.75` | yes, RAISED cap: nothing else on the GPU | 72 min | `results/task14/vlm4b_scores_kf0.csv` |
| `vlm2` | the same on keyframe 2 | as vlm0 | 72 min | `results/task14/vlm4b_scores_kf2.csv` |
| `kf3eval` | VLM mean score, histogram preds, combiner refit (`further_c1.py --vlm vlm4b --suffix _kf3`), headline table, one vs three per scorer | no (CPU) | 15 min | `results/task14/preds_base_{hist,vlm4b_kf3}.csv`, `preds_ens_ens{2,3}_vlm4b_kf3.csv`, `further_c1_vlm4b_kf3.md`, `eval_kf3_{test,val}.csv`, `eval_kf_{hist,clip_full_fb,vlm4b,ens3}_test.csv` |
| `d3clip` | CLIP full frame on the 8 region conditions (`features_seg_<g>[_shift]/clip_full`) | yes, 50% cap | 80 min | 8 feature dirs |
| `d3clip_train` | CLIP full `_fb` trained on original frames and scored on every condition, then retrained per condition (9 models x 5 seeds), report | yes, 50% cap | 50 min | `results/task14/preds_clip_full_fb_d3*`, `further_d3_clip_full_fb_d3.md` |
| `d3dinoclip_train` | the same for DINO+CLIP full (needs `d3clip`) | yes, 50% cap | 60 min | `preds_dino_clip_full_fb_d3*`, `further_d3_dino_clip_full_fb_d3.md` |
| `d3v3`, `d3v3_train` | D3 for DINOv3, only if DINOv3 replaces DINO v1 (needs `dinov3`) | yes, 50% cap | 80 + 50 min | `features_seg_*/dinov3`, `further_d3_dinov3_fb_d3.md` |

Order: dinov3 first (shortest) or kf3x; vlm0 and vlm2 need nothing else; kf3eval needs kf3x, vlm0 and vlm2; d3clip before d3clip_train and d3dinoclip_train.

**Guardrails.**
- Movienet interpreter only (full path, `-I`); models load offline from `/home/jerry/models` (the runner sets `HF_HUB_OFFLINE=1`). No downloads, no new packages.
- One GPU job at a time. vlm0 and vlm2 run at the raised 0.75 cap (13.0 GB total VRAM measured for the 4B): check `rocm-smi --showmeminfo vram` in the first
  minutes, total must stay well below 16 GB; nothing else on the GPU meanwhile. Every other step keeps the 50% default.
- Do not edit `run_dinov3_keyframes.sh` or any Python file it calls while a step runs (bash reads by offset; a loop restarts Python per pass and re-reads the file).
- New files only under `results/task14/`, `features*/clip_full`, `features/dinov3`, `data/pair_hist_kf3.csv`. Never overwrite the img_1 results.
- The VLM keyframe runs must use the same subsample (`data/vlm_subsample.csv`), prompt and batch as `results/vlm4b_scores.csv`; `make_baseline_preds.py`
  asserts the three score files cover the same pairs.
- Never choose from test. Decisions: the val rules above.

**When something breaks.**
- Session ended or job killed: rerun the same step. Extraction skips finished movies, training skips models whose `preds_<name>_4.csv` exists, VLM scoring
  appends and skips scored pairs, evals skip existing files. Delete a 0-byte or half-written output first (an empty CSV makes append scripts skip the header;
  a VLM score file whose last line is cut off: delete that line).
- GPU out of memory: VLM, lower `--batch-pairs` (runner, only while nothing runs) or offload with `--gpu-gib` as the 4B start did; extraction, lower
  `--batch-size`. Do not raise the cap beyond what keeps total VRAM well below 16 GB.
- First batch slow: normal warmup (about 25 s for Qwen). Minutes per new input shape: MIOpen search, set `MIOPEN_FIND_MODE=FAST` before Python starts.
- Machine freeze or grey screen: read `journalctl -b -1` first, confirm the interpreter, then say what is known; do not guess.
- `check_features.py` fails (missing shots, NaN): delete that movie's files in the output dir and rerun the step (it redoes only missing movies).
- DINOv3 load error: transformers 5.24.1 has `dinov3_vit`; read the error and the model's `config.json`, never upgrade torch or transformers from the default index.
- `make_baseline_preds.py` coverage assert fails: a VLM keyframe step is incomplete, rerun it (it resumes).

**What goes into the report and the poster** (numbers only from generated table cells; write readings from the final tables, check every cell a range covers).
- Report: a "three keyframes" subsection with the headline table on three keyframes (`eval_kf3_test.csv`: all eight scorers, balanced accuracy and AUC with CIs,
  paired differences against VLM 4B three-keyframe), the one-against-three gain per scorer (`eval_kf_*_test.csv` plus task 11 `eval_kf3_*_test.csv`),
  the three-keyframe combiner (`further_c1_vlm4b_kf3.md`), and the updated verdict sentence (does the MLP still tie the VLM when both see three frames).
  Keep the img_1 table as the controlled main comparison unless the user decides otherwise.
- Report: DINOv3 as a feature row next to DINO v1 (cosine, `_fb`, DINOv3+CLIP `_fb`; paired differences from `eval_dinov3_*_test.csv`, the val rule result
  from `eval_dinov3_val.csv`), plus one sentence on whether a newer encoder of equal size helps.
- Poster: ask the user whether the hero chart switches to three keyframes (all scorers on the same three frames) or stays on img_1 with one bullet; DINOv3
  gets one bullet in Results or Limitations. Rebuild with `scripts/reporting/build_poster.py --poster poster` (must stay one page; it prints block heights).
- D3 for more families: one table per family next to the DINO one (report section on what carries the signal), readings on retrained g minus shift;
  the poster bullet in panel 4 says "Walls, sky or props ..." for DINO only until these land: keep it to the families that were run.
- Speaker notes: add the three-keyframe table, the DINOv3 row and the D3 families; `results/NOTES.md` "Task 14": results under the rules; CLAUDE.md status line.
- Before a commit (only when the user says): add a `task14` group to `scripts/pipelines/pack_preds.sh` (`GROUPS_` and `members()`), run it, keep `*.log` and `*.json` untracked.

- [x] (code) `dinov3` encoder in extract_features.py (AutoModel, sdpa, `pooler_output` = normed CLS, registers dropped; verified 2026-12-03: equals `last_hidden_state[:, 0]` and `norm(last layer)[:, 0]`, sequence 1 CLS + 4 registers + 196 patches)
- [x] dinov3 pilot, then `dinov3`. Pilot passed 2026-12-03: 10 movies, 4,329 vectors, 768-d, no NaN, mean cosine of random pairs 0.129, 260 img/s
      (DINO v1 313), peak total VRAM 3.4 GB. Full step done (`logs/task14_dinov3.log`, NOTES "Task 14"): val AUC DINOv3 `_fb`
      0.8395 vs DINO `_fb` 0.8166 (+0.0229 > 0.005), DINOv3 wins the rule; test `_fb` +0.0261 balanced accuracy [+0.0207, +0.0313]. User chose the full step 3 (2026-12-03), runner `scripts/pipelines/run_dinov3_rerun.sh`.
- [x] `kf3x` (2026-12-04): CLIP full kf0, kf2 OK (183,305 x 512), `clip_full_kf3_fb` val AUC 0.8152 to 0.8160 per seed, `data/pair_hist_kf3.csv` written.
- [x] `vlm0` (done 2026-12-04, 68 min, 37,268 pairs = the img_1 set, no NaN; total VRAM 12.4 GB, 9.16 pairs/s)
- [x] `vlm2` (done 2026-12-04, 68 min, 37,268 pairs = the img_1 set, no NaN, 12.4 GB, 9.14 pairs/s)
- [x] `kf3eval` (done 2026-12-04, v1 and DINOv3 tables, NOTES)
- [x] Write-up (user, 2026-12-04; done 2026-12-04): readings for every regenerated table, `report/report.md` (headline DINOv3+CLIP `_fb`; fold in tasks 11, 13, 4B, ensemble, 14;
      img_1 stays the main table), poster LANDSCAPE 36 x 24 in with the three-keyframe hero chart and img_1 bullets, speaker notes; every number traced (check scripts) and re-read twice.
      Result: `results/task14/v3/task14.md` (16 sections, `scripts/reporting/task14_report.py`), `eval_{before,after}_v3.md`, `eval_det_slices_v3.md` (+ story eval, learning curve, `run_dinov3_rerun.sh reports`);
      report rewritten (Table 2 img_1 with DINO v1 reference rows, Table 3 three keyframes, Table 4 retrieval, sections 5.1 to 5.4 on DINOv3), figures with `make_figures.py --dino dinov3`;
      poster landscape (three 10.97 in columns, 529 words, exactly one 36 x 24 page), hero = all eight scorers on three keyframes, blackout and failure figures on DINOv3; speaker notes rewritten.
      Checks: `check_task12.py` passes on the report (206 numbers), the speaker notes (127) and the visible poster text (23); a cell-by-cell script matched 62 poster and notes claims to their CSV cells; `check_task13.py` passes
      (task 14 moved to its own `## 14.` heading, it had sat inside the task 13 section and its log-only numbers failed the check).
- [x] `d3clip`, then `d3clip_train` and `d3dinoclip_train`, readings (runs done 2026-12-04, readings in NOTES; `d3dinoclip_train` replaced by `run_dinov3_rerun.sh d3v3clip_train`)
- [x] `d3v3`, `d3v3_train` (DINOv3 won the rule and the user chose the full step 3, 2026-12-03) (runs done 2026-12-04, readings in NOTES; `d3dinoclip_train` replaced by `run_dinov3_rerun.sh d3v3clip_train`)
- [x] Step 3, GPU, all steps done 2026-12-04 (`scripts/pipelines/run_dinov3_rerun.sh <step> > logs/task14b_<step>.log 2>&1`, outputs `results/task14/v3/<task>/`, names as DINO v1 with dino -> dinov3),
      one step per background call in this order, each under 2 h:
  - [x] `main` (done 2026-12-04, 34 min; 16 models, place-movie pairs 48,573 as `dino_pm`) plain and `_fbc` (dinov3, dinov3+clip), place-movie runs `dinov3_pm[_fb]`, `dinov3_clip_full[_fb]` (task 11), A2 channels (8 runs). About 45 min.
  - [x] `bx` (done 2026-12-04, 74 min, all 7 dirs pass check_features) blackout extraction, 7 modes (person, random, person_shift, largest, largest_shift, keep, keep_shift). About 90 min.
  - [x] `bt_fb` (done 2026-12-04, 16 runs + 14 scored-on files) blackout `_fb` MLPs, tag `t8v3` (trained on orig and scored on all modes, retrained per mode). About 80 min.
  - [x] `bt_plain` (done 2026-12-04, 60 blackout prediction sets in all) the same, plain. About 20 min.
  - [x] `x` (done 2026-12-04, 60 min, all 6 pass check_features, pool 105,420 shots) extractions kf0, kf2, lr50, lr25, gray, retrieval pool. About 70 min.
  - [x] `t` (done 2026-12-04, 53 min, 16 runs, 10 model_*.pt) MLPs on them (kf3, low resolution, B4 gray, task 9 `_fb` with weights). About 60 min.
  - [x] `all` (done 2026-12-04, 37 min, 285,621 train shots + links = 360,738) all train shots (extraction + `_fb --pool-shots`). About 40 min.
  - [x] `lc` (done 2026-12-04, 24 runs) learning curve (24 runs). About 45 min.
  - [x] D3 (done 2026-12-04: d3clip, d3v3, d3v3_train, d3clip_train, d3v3clip_train; reports `results/task14/further_d3_{dinov3,clip_full}_fb_d3.md`, `results/task14/v3/d3/`): `run_dinov3_keyframes.sh d3clip` (CLIP full, needed for DINOv3+CLIP full), `run_dinov3_keyframes.sh d3v3`, `run_dinov3_keyframes.sh d3v3_train`, `run_dinov3_rerun.sh d3v3clip_train`
        (replaces `d3dinoclip_train`); `run_dinov3_keyframes.sh d3clip_train` (CLIP alone, unchanged).
- [x] Step 3, CPU, done 2026-12-04, all outputs in `results/task14/v3/` (readings in NOTES "Task 14"):
      `run_dinov3_rerun.sh evals` (30 evaluate.py tables; the call reproduces `results/eval_after_test.csv` byte for byte on the DINO v1 files),
      `blackout_v3.{csv,md}` (eval_blackout + blackout_report, 7 modes), `retrieval_v3.{csv,md}` (`retrieval.py --dino dinov3`, same 6,400 anchors as task 9) and
      `retrieval_v3_vs_v1.md` (`retrieval_compare.py`, control row 0), task 13 on the symlink shadow root (`v3_shadow.py`, 13 tables in `v3/task13/`, `dino` = DINOv3 there),
      D3 reports (`results/task14/further_d3_{dinov3,clip_full}_fb_d3.md`, `v3/d3/`), `kf3eval` for DINO v1 (`results/task14/eval_kf3_*`) and DINOv3 (`v3/eval/eval_kf3_*`).

## 15. Two headline models: DINOv3+CLIP `_fb` and Qwen3-VL-Embedding-8B `_fb` (decided 2026-12-04, user; done 2026-12-05)

**Why.** On val the 8B `_fb` (AUC 0.8440) is within the 0.005 tie margin of DINOv3+CLIP `_fb` (0.8463), and the user chose to name both as the headline
instead of letting the tie go to the simpler model. The 8B test evaluation so far uses the 2B `_fb` as reference, so the 8B has no paired CI against the
VLMs or DINOv3+CLIP yet (plain subtraction on test: 0.005 below DINOv3+CLIP `_fb`, 0.023 above the VLM 2B; `results/qwen8b/qwen8b.md`).

- [x] Rerun the test evaluation with the 8B as reference: `evaluate.py --ref qwen8b_fb --diff-all` with the VLM 2B, VLM 4B, DINOv3+CLIP `_fb`, DINOv3 `_fb`,
      Qwen 2B `_fb`, the plain 8B and both cosines (paired CIs on identical pairs, all slices). Val diagnostics with the same reference.
  Done 2026-12-05 (`run_qwen8b.sh refeval`, `results/qwen8b/eval_{test,val}_ref8b.csv`, tables at the end of `results/qwen8b/qwen8b.md`). Test, model minus 8B `_fb`, balanced accuracy / AUC:
  VLM 2B -0.023 [-0.029, -0.017] / -0.027 [-0.031, -0.022], VLM 4B -0.015 [-0.022, -0.009] / -0.011 [-0.015, -0.006]: the 8B beats both VLMs. DINOv3+CLIP `_fb` +0.005 [-0.000, +0.010] /
  +0.003 [-0.001, +0.006], a tie (only neighbor clears zero, +0.006 [+0.001, +0.013]); DINOv3 `_fb` +0.001 [-0.005, +0.006], tie. Val shows the same order (8B `_fb` 0.763 / 0.844, DINOv3+CLIP `_fb` 0.767 / 0.846).
- [x] Three keyframes for the 8B (task 14 item 4 scope, "plus three keyframes if it wins"): extract `img_0` and `img_2` with `--int8-group 32 --keyframe`
      (about 2.6 h each), `_fb` on the mean of three, add it to the three-keyframe table against the VLM 4B; decide with the user whether the ensemble gets the 8B.
  Done 2026-12-05 (`scripts/pipelines/run_qwen8b_keyframes.sh`, `features_kf{0,2,3}/qwen8b`, 20 images/s, `results/qwen8b/eval_kf3_{test,test_ref8b,val}.csv`, tables at the end of `qwen8b.md`). Test, three keyframes:
  8B `_fb` 0.775 / 0.855 (img_1 0.762 / 0.842), +0.019 [+0.013, +0.025] balanced accuracy and +0.014 [+0.009, +0.018] AUC over the VLM 4B. DINOv3+CLIP `_fb` minus 8B `_fb`: +0.004 [+0.000, +0.008]
  (unrounded lower bound 0.0002) / AUC +0.002 [-0.001, +0.005], a tie under the 0.005 margin; the 8B beats Qwen 2B `_fb` by 0.012 [0.008, 0.017]. Ensemble (VLM 4B + Qwen 2B `_fb` + DINOv3+CLIP `_fb`) is 0.016 [0.012, 0.020] above the 8B. Val: 8B 0.775 / 0.855, DINOv3+CLIP 0.776 / 0.857.
  Ensemble (user, 2026-12-05): the reported ensemble swaps the 2B for the 8B (`run_qwen8b_keyframes.sh ens`, further_c1.py on `results/qwen8b/root`, `eval_ens8b_{img1,kf3}_test.csv`). Test, VLM 4B + Qwen 8B `_fb` +
  DINOv3+CLIP `_fb`: img_1 0.783 / 0.862, three keyframes 0.793 / 0.872; +0.036 over the VLM 4B in both; 2B ensemble minus 8B ensemble -0.002 [-0.005, -0.000] / AUC -0.002 [-0.003, -0.001] (img_1),
  -0.002 [-0.005, +0.001] / -0.002 [-0.003, -0.001] (three keyframes): a small gain, AUC clear, balanced accuracy only on img_1.
- [x] Write-up: report (`report/report.md` tables 2 and 3, abstract, conclusion), poster, speaker notes and README name both headline models; rerun
      `make_figures.py`, `make_poster_figures.py`, `build_poster.py` and `check_task12.py` on report, notes and poster text.
  Done 2026-12-05: report (abstract, method incl. the 8B rule and tie, Tables 2 and 3 with the 8B and the 8B ensemble, findings, limitations, reproducibility, ref [9]), Figure 2 with the 8B
  (`make_figures.py --qwen8b results/qwen8b/eval_test_ref8b.csv`), poster hero chart (8B row, 8B ensemble) and bullets (one page, 494 words), speaker notes (incl. "why two headline models"),
  README. `check_task12.py` passes on report, speaker notes, poster text and README; every new CI triple traced to its table row. Slices, blackouts and retrieval keep the 2B (stated).

## 16. The 8B through everything the 2B went through (noted 2026-12-05, user; run later)

**Why.** The 8B `_fb` is a headline model, but centering, blackout, learning curve, all train shots, channel ablation, retrieval, story slices, color lure,
task 13 and the human-check comparison exist only for the 2B (file check 2026-12-05). Same settings as the 2B runs, nothing tuned on test, outputs under `results/qwen8b/`.

**VRAM rule for this task (user, 2026-12-05).** The 50% cap may be lifted for these jobs. Target 14.0 to 14.5 GB TOTAL (`rocm-smi --showmeminfo vram`, desktop included),
never above. Pilot every GPU step on a few batches first, read rocm-smi during the pilot, then set `--vram-frac` / batch size so the total lands in that band.
The trainer and `retrieval.py` hard-code `VRAM_FRACTION` (0.5): add a `--vram-frac` flag (default 0.5, so old runs are unchanged) before the runs that need more. One GPU job at a time.
Reference: 8B extraction at `--vram-frac 0.7`, batch 32 used 13.5 GB total at 20 images/s.

Costs below use the measured 20 images/s (8B extraction) and 10 s / 95 s per seed (8B plain / `_fb` MLP). One background step per GPU call, each under 2 h, extraction resumable per movie.
Total about 11 h extraction + about 2 h training and scoring. New run script `scripts/pipelines/run_qwen8b_analyses.sh` (steps as below), modelled on the 2B scripts named in each item.

- [x] Write-up of the slices already computed: `results/qwen8b/eval_test_ref8b.csv` holds every 8B slice (gap, scene length, color similarity, shot scale, people, `ni_` sweep,
      boxes, tiers). Readings into `qwen8b.md`. CPU, minutes.
  Done 2026-12-05 (`scripts/evaluation/qwen8b_slices.py` -> `results/qwen8b/slices_8b.md`, readings `slices_8b_readings.md`, every number a table cell). Neighbor 0.729 [0.716, 0.741] is the hardest tier; recall falls 0.811 to 0.614 with shot gap and 0.799 to 0.697 with scene length; lowest color cell 0.542 [0.512, 0.570]; wide+close is the lowest scale cell (0.750 [0.731, 0.767], overlapping close+close); near-identical negatives explain at most 0.009.
- [x] Centering `_fbc` (as `run_dinov3_rerun.sh main`): 5 seeds `--center`, paired against 8B `_fb`. About 8 min.
  Done 2026-12-05 (`run_qwen8b_analyses.sh center`, `results/qwen8b/t16/eval_center_test.csv`). `_fbc` minus `_fb`: balanced accuracy +0.007 [+0.004, +0.010], AUC +0.006 [+0.004, +0.009]; far +0.009 [+0.004, +0.014], neighbor +0.005 [+0.000, +0.009], other-movie -0.033 [-0.042, -0.024] (same pattern as the 2B).
- [x] Channel ablation A2 (as `run_further_analysis.sh a2`): `--channels product|diff`, plain and `_fb`. About 18 min.
  Done 2026-12-05 (`run_qwen8b_analyses.sh a2`, `eval_a2_{plain,fb}_test.csv`). `_fb`, test, against both channels: product only -0.000 [-0.003, +0.002] (AUC -0.003 [-0.004, -0.002]), |difference| only -0.010 [-0.014, -0.007] (AUC -0.010 [-0.012, -0.007]); plain product -0.003 [-0.006, -0.000], diff -0.017 [-0.021, -0.013]. The 8B reads mostly the product channel, as the 2B.
- [x] Learning curve (as `run_followups.sh lcurve`): `--train-frac 0.25|0.5 --subset-seed 0|1|2`, plain and `_fb` (12 runs x 5 seeds). About 20 min (estimate).
  Done 2026-12-05 (`run_qwen8b_analyses.sh lcurve`, `learning_curve.py --families qwen8b`, `results/qwen8b/t16/learning_curve_8b.csv`). Test AUC per doubling of train movies, `_fb`: 25 to 50% +0.0065 [+0.0050, +0.0078], 50 to 100% +0.0079 [+0.0067, +0.0092]; plain +0.0045 [+0.0037, +0.0052] and +0.0055 [+0.0044, +0.0066]. Not flattened.
- [x] Story slices, color lure (`false_same_color.py`), task 13 A1 / B1 / B3 / C2 and the human-check comparison (`score_human_check.py`, same 75 items): scoring only, on a symlink root
      where `qwen` / `qwen_fb` point at the 8B files (as `run_qwen8b_keyframes.sh ens`). About 1 h CPU. D2 waits for the blackout features.
  Done 2026-12-05 except D2 (needs the blackout features): `results/qwen8b/t16/{eval_story_test,story_contrast}.csv` (same-story minus different-story balanced accuracy -0.078 [-0.092, -0.063], neighbor -0.068 [-0.091, -0.040], far -0.037 [-0.062, -0.018]); `results/qwen8b/false_same_color_8b.md` (neighbor AUC 0.671 [0.654, 0.688], rho 0.285; hist right 0.482); `results/qwen8b/task13/further_{a1,b1,b3,c2}.md` via `run_qwen8b_analyses.sh t13` on `results/qwen8b/root13` (A1: `_fb` over LR on cosine + color +0.039 [+0.033, +0.045]; B1: pooled minus within-movie AUC -0.001 [-0.005, +0.002]); `results/qwen8b/human_check_8b.md` (same 75 items: 8B `_fb` 0.720, annotators 0.747 and 0.813, DINOv3+CLIP 0.747, 2B 0.760, VLM 4B 0.733).
- [x] Person blackout (as `run_blackout_area_matched.sh qwen`): 8B int8 g32 on `person` and `person_shift` masks, plain and `_fb` pretrained-on-original and retrained per mode, `eval_blackout.py --tol 0.5` + `blackout_report.py`, then D2.
  Done 2026-12-06 (`run_qwen8b_analyses_gpu.sh xperson_* xshift_* blackout`, `run_qwen8b_reports.sh eval d2`; shifted-mask extraction 5,467 s train + 63 min val/test at about 19.8 images/s, 13.2 GB total VRAM; `results/qwen8b/blackout_8b.{csv,md}`, `results/qwen8b/task13/further_d2.md`, readings `t16/readings_{blackout,d2}_8b.md`). Retrained, person minus person_shift AUC +0.012 [+0.006, +0.017] plain and +0.009 [+0.004, +0.015] `_fb` (2B +0.015 and +0.011, DINOv3 +0.011 and +0.008): same sign, the people region carries less same-scene signal than an equal area elsewhere. Pretrained: -0.007 [-0.012, -0.003] and -0.009 [-0.015, -0.004]. D2: movie identity sits in the people (8B `_fb` retrained movie AUC person minus shift -0.013 [-0.024, -0.002], cosine -0.025 [-0.034, -0.016]); the 8B has less movie identity than the 2B (movie AUC `_fb` 0.660 against 0.694); scene AUC after retraining +0.008 [+0.002, +0.014].
- [x] Retrieval (as `run_retrieval.sh extract retrieve`): 8B on the 105,420-shot test pool (`data/retrieval_shots.csv` -> `features_pool/qwen8b`, about 1.5 h), `retrieval.py` with the existing
      `model_qwen8b_fb_*.pt`, paired against DINOv3+CLIP `_fb` (`retrieval_compare.py`, same 6,400 anchors). Shot- and scene-weighted.
  Done 2026-12-05 (`run_qwen8b_analyses_gpu.sh xpool retrieve`, pool features 5,671 s at 18.6 images/s, `results/qwen8b/t16/retrieval_8b{,_scene}.md`, `retrieval_8b_vs_2b.md`, `retrieval_8b_scene_vs_2b.md`, control rows exactly 0). Shot-weighted 8B `_fb` mAP 0.351 [0.330, 0.371], hit@1 0.731 [0.706, 0.755]; minus DINOv3+CLIP `_fb` mAP -0.020 [-0.026, -0.015], hit@1 -0.030 [-0.041, -0.019]; minus the 2B `_fb` +0.040 [+0.035, +0.045] / +0.041 [+0.032, +0.050]. Scene-weighted 0.297 [0.279, 0.315] / 0.537 [0.510, 0.565]; minus DINOv3+CLIP -0.014 [-0.019, -0.008] / -0.020 [-0.032, -0.007]; minus the 2B +0.033 [+0.028, +0.037] / +0.038 [+0.027, +0.048]. The 8B does not reach DINOv3+CLIP in retrieval.
- [x] All train shots (as `run_followups.sh alltrain_qwen`): 8B on the 285,621 train shots (`data/train_shots.csv` -> `features_alltrain/qwen8b`, val/test linked, about 4.0 h, 2 to 3 steps),
      `_fb --pool-shots`, paired against 8B `_fb`. VRAM: the 360,738 x 4096 fp32 feature matrix is about 5.9 GB on the GPU, so this needs the raised cap; pilot one seed first.
      Lowest value (the 2B gained only +0.002 to +0.003 AUC), run last.
  Done 2026-12-06 (`run_qwen8b_analyses_gpu.sh xall1 xall2 xall3 alltrain`, `run_qwen8b_reports.sh alltrain`, `features_alltrain/qwen8b`, 285,621 shots in about 4.1 h extraction (115 + 115 + 10 min), `results/qwen8b/t16/eval_alltrain_test.csv`). Pilot seed 0 at `--vram-frac 0.8`: 9.2 GiB total VRAM, no OOM (inside the band), then 5 seeds. Test, all-train `_fb` 0.7645 / 0.8452 against the 8B `_fb` 0.7621 / 0.8423: balanced accuracy +0.0024 [+0.0002, +0.0045], AUC +0.0029 [+0.0020, +0.0037]; neighbor +0.0024 [-0.0000, +0.0050], far +0.0024 [-0.0005, +0.0051], other-movie -0.0037 [-0.0070, -0.0005] (AUC +0.0018 [+0.0008, +0.0028]). Same small ranking gain as the 2B (+0.003 [+0.002, +0.004] AUC), balanced accuracy at the edge of zero. Best epochs 72, 33, 30, 35, 50 against 15, 46, 21, 39, 27 for the task 15 runs (run json files).
- [x] Task 13 A3, A4, B2, D1 for the 8B (added 2026-12-05 after a check of what the 2B went through; CPU, not run yet). On the symlink root `results/qwen8b/root13` (built by `run_qwen8b_analyses.sh t13`, `qwen*` = the 8B):
      A3 variance shares (`further_a3.py --families dino clip clip_full qwen8b place`, the 8B features are `features/qwen8b`, 4096-d), A4 cosine d' and AUC per family and tier (`further_a4.py`, `qwen_cos` = 8B cosine),
      B2 hard movies (`further_b2.py`, `qwen_fb` = 8B), D1 background colour against the learned models (`further_d1.py`, needs `data/shot_stats`). Add them as steps to `run_qwen8b_analyses.sh t13` (append, never edit a running script),
      outputs in `results/qwen8b/task13/`, readings by hand from the generated tables.
  Done 2026-12-06 (`run_qwen8b_analyses.sh t13b`, 6 min CPU, `results/qwen8b/task13/further_{a3,a4,b2,d1}.md`, readings under the tables, every number a table cell or a named 2B cell). A3: 8B movie share 0.113 (2B 0.163, DINOv3 0.078, CLIP 0.177), scene above chance 0.196 (2B 0.188, DINOv3 0.191). A4: the 8B cosine beats the DINOv3 cosine in every tier, AUC neighbor 0.748 vs 0.738 (+0.010 [+0.004, +0.015]), far +0.016 [+0.010, +0.022], other-movie +0.036 [+0.031, +0.042] (the 2B cosine was -0.027 and -0.035 on neighbor and far). B2: scene length (rho -0.454 test, -0.522 val) and people share (+0.288, +0.281) replicate on both splits, scene count and year do not, no genre cell clears zero on both splits. D1: cue AUCs for the 8B `_fb` errors 0.510 to 0.585 on false same, 0.419 to 0.455 on missed same, same as the 2B.
- [x] Paired slice contrasts with detector boxes for the 8B (added 2026-12-05; CPU, not run yet): the 2B had them (`eval_det_slices.py`, `eval_slice_contrast.py`, `results/eval_det_slices.md`, `slice_contrast.csv`), `slices_8b.md` has only the cell tables.
      Run both on the 8B `_fb` with the VLM 4B and DINOv3+CLIP `_fb` as comparison models (`--models name=label` form, as `run_dinov3_rerun.sh reports`), readings under the tables.
  Done 2026-12-06 (`run_qwen8b_analyses.sh slices`, `results/qwen8b/eval_det_slices_8b.md`, `results/qwen8b/t16/{eval_slices_mb_test,eval_slices_det_test,det_contrast_8b}.csv`, readings `t16/readings_det_8b.md`, 4 min CPU). Wide+close is the lowest scale cell for all three (8B 0.750, DINOv3+CLIP 0.739, VLM 4B 0.743); for the 8B it is clearly below wide+wide, wide+medium and medium+medium (-0.025 to -0.034) but not below medium+close or close+close, DINOv3+CLIP is clearly below all five cells (-0.034 to -0.058). Different against same scale: clear only for DINOv3+CLIP (-0.020 [-0.032, -0.008]), 8B -0.006 [-0.018, +0.006]. 3+3 against 1+1 clearly positive for all three (8B +0.034 [+0.011, +0.058]).
- [x] Checked and NOT owed for the 8B (2026-12-05): the retrieval failure analysis (`retrieval_failures.py`) was run for DINO+CLIP only; B4 grayscale and the lower-resolution runs were DINO and CLIP only; Qwen blackout for `largest` and `keep`
      was not run for the 2B either; C1 with the 8B is done (task 15 `run_qwen8b_keyframes.sh ens`).
- [x] Not by script: the error analysis and blind recheck rated the 2B's errors; the 8B needs a new rating round by people if wanted.
  Sheet ready 2026-12-05: `results/error_analysis_8b/recheck/sheet_recheck.html` (76 items: 50 sampled 8B `_fb` errors from 44 test movies + 26 correct controls, blind; key in `key_recheck.csv`, do not open before rating; Download button writes `labels_recheck.csv`). Scoring would use `score_recheck.py` as for the 2B.
  Rated 2026-12-06 (`score_recheck.py --model qwen8b_fb`, `results/error_analysis_8b/recheck/scores.md`): scene answer contradicts the label on 23/42 answered errors against 2/24 controls (p < 0.001; missed same 15/23, false same 8/19), no-place 5/50 errors and 2/26 controls, scene answer follows place answer 51/65, place answer matches the label 40/69; derived categories true miss 19, unrelated in scene 17, returning place 7, close-up 5, label doubt 2. Added to report 5.4 (no figure; Figure 5 stays on the 2B).
- [x] Afterwards: decide with the user whether the report's slice / blackout / retrieval / task 13 sections move to the 8B or the 8B goes in a supplement; `pack_preds.sh` (new group if needed).
  Decided 2026-12-06 (user): include both the 2B and the 8B; where it does not fit, the 8B only. Done 2026-12-06: report (abstract, 4.2 centering, 4.4 Table 4 and text, 5.1 to 5.5, 6, reproducibility; Figures 3 and 4 gain the 8B), poster (blackout chart and failure curves show both, human chart the 8B only because column 3 was full; results, blackout, limits, contribution text), speaker notes, README, CLAUDE.md, NOTES "Task 16". `check_task12.py` passes; archive group `qwen8b` already uploaded.
  Added 2026-12-06 (user: "add them"): task 13 A3 (variance shares), A4 (untrained separation by tier) and D1 (color cues) for the 8B to report Sections 5.2 and 5.3; fixed a stale sentence in 4.2 (the 8B cosine, 0.704, is above the histogram and the DINOv3 cosine). Poster unchanged (no room).

## Needs the user

- [x] Ask the instructor: does "setting" mean the same scene segment or the same physical place? Settled by the user 2026-12-02: same scene segment. No question sent, see NOTES.
      Evidence now (2026-12-02): an annotator called 19 of 40 retrieval failures the same scene, including 3 over 1,000 shots away, consistent with a place reading. MovieNet has no place identity label (place_tag is a type, 0.324 of scenes; story segments do not explain the calls), see NOTES.
- [x] The 100-pair human labeling (task 10). Done, both sheets returned.
- [x] Confirm 5 seeds instead of 3 for task 6: the user said use 5.
- [ ] Optional: name one headline near-identical cutoff for the write-up. Task 7 reports the whole sweep, so this is not blocking.
- [x] Review and commit the task 7a files, the fallback code and the fallback results. Done: everything through task 11 is committed and pushed (last b43ed74).

- [x] Choose the headline model for the write-up after 7b. Decided 2026-12-02: val AUC rule, see NOTES (Qwen `_fb` headline, DINO+CLIP `_fb` a tie).
      Replaced 2026-12-04 by DINOv3+CLIP `_fb` (task 14), then the same day by two headline models, DINOv3+CLIP `_fb` and Qwen3-VL-Embedding-8B `_fb` (task 15).