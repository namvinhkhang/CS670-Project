# NOTES

Decisions, surprises and numbers worth quoting. Newest at the bottom of each section.

## Environment (task 0)

- GPU: AMD Radeon RX 9070 XT (ROCm). `torch.cuda.is_available()` is True, `torch.version.hip` = 7.13.99004.
- Conda env `movienet`, Python 3.12: torch 2.11.0+rocm7.13.0, torchvision 0.26.0+rocm7.13.0, transformers 5.24.1,
  Pillow 12.2.0, numpy 2.4.6, pandas 3.1.1, scikit-learn 1.9.1, matplotlib 3.11.2, scipy 1.18.1, tqdm, accelerate,
  safetensors, huggingface_hub, qwen_vl_utils. Nothing needed installing.
- `open_clip` is not installed on purpose: CLIP comes from transformers (`openai/clip-vit-base-patch16`).
- Remaining packages all present and meet the minimums: transformers 5.24.1 (>=4.57), qwen-vl-utils 0.0.14 (>=0.0.14),
  torchvision 0.26.0+rocm7.13.0, accelerate 1.16.0, scipy 1.18.1, safetensors 0.8.0, huggingface_hub 2.4.0. Nothing installed.
- GPU smoke test (fp16 4096x4096 matmul on `cuda`): finite, max rel error vs CPU fp32 0.0004, about 15.5 TFLOPS.
- GPU memory (`torch.cuda.mem_get_info()`): 15.9 GiB total, 15.8 GiB free at start, 15.4 GiB free with the test tensors held.
  Enough for Qwen3-VL-2B in fp16 (about 4.3 GB).
- Qwen models, loaded offline from `/home/jerry/models` (`HF_HUB_OFFLINE=1`), bf16 + sdpa, both run on torch 2.11 ROCm
  with no traceback, about 4.1 GiB peak each (`scripts/features/test_qwen_embed.py`, `scripts/features/test_qwen_instruct.py`).
  - Embedding-2B: 2048-d, last-token pooling via the bundled `Qwen3VLEmbedder`. It normalizes in bf16 (norms 0.9987 to
    1.0023 seen once), so re-normalize in fp32. Same image twice cos 1.0, batch vs single cos 0.9998. First call is about
    25 s (kernel warmup), then about 1 s for 4 images.
  - Instruct-2B: score = logit(Yes) - logit(No) at the first answer token, both frame orders, about 0.1 s per forward
    after warmup. Yes/No token ids 9454/2753.
  - One smoke-test pair set from `tt0047396` (shots 2-3 same scene, 2-4 neighbor, 2-20 far) gave embedding cos
    0.425 / 0.438 / 0.509 and Instruct mean score -4.19 / -4.12 / -5.31. That is one pair each, not evidence of
    anything, only that the code runs.
- The duplicate Embedding-2B copy that an earlier download put in `~/.cache/huggingface/hub` was deleted. Only the
  `/home/jerry/models` copy remains.

## Data checks (task 0)

- Frames `tt0047396`: 2379 files = 793 shots x 3, shot ids 0..792 contiguous, all names match
  `shot_XXXX_img_N.jpg`, size 397x240.
- `cast.shot_idx` is 0-based: range 4..792, every value has frames on disk, and 1-based would need a shot 793 that
  does not exist. `scene.shot` covers 0..791, so shot 792 has no scene label and must be skipped.
- Split file: train 660, val 220, test 220, full 1100. `full` equals both the movie list and train+val+test, no overlap.
- Scene-labeled movies: 348 annotation files have scenes, but 30 are outside the 1,100 list. The 318 in the list split
  190 / 64 / 64 (train / val / test). Use only these 318.
- `list.v1.txt` is one bare imdb id per line (1100 lines), not `idx<TAB>id` as CLAUDE.md says. Parse accordingly.

## Place features (task 0)

- Pickles live in `place_feature/place_feat/<imdb_id>.pkl` (note the extra `place_feat` folder).
- 261 pickles extracted; re-running `bsdtar -k -xf` adds nothing (error: truncated input), so 261 is all the zip holds.
- 260 load with the restricted unpickler (numpy only), each value float32[2048]. `tt0109686.pkl` is the truncated
  one (invalid load key), drop it.
- Coverage among the 318 scene-labeled movies: 98 (train 60, val 20, test 18). Small test set, so place-feature
  results get wide CIs. Report coverage with every place-feature number.

## Data audit (task 1)

Full tables in `results/data_audit.md`, per-movie rows in `data/audit_movies.csv`, script `scripts/data/audit.py`.

- All 318 scene-labeled movies have keyframes on disk and are usable (a scene with 2+ non-black shots). Split 190 / 64 / 64,
  boxes 247 (146 / 51 / 50), both as expected. `tt0047396` matches CLAUDE.md (123 scenes, 792 shots, 54 single-shot, max 60).
- Scenes: 42,281 total, 28.5% single-shot, median 4 and mean 11.9 shots per scene. Dropping near-black shots (mean gray < 12)
  removes 19,014 shots (3.77%), and 443 scenes drop below 2 shots (scenes with 2+ shots: 30,231 to 29,788). 148 movies start on a black shot 0.
- Dataset size with build_pairs defaults (4 per scene, 300 per movie): 82,339 positive groups, each with one negative
  (train 48,979, val 16,726, test 16,634). The count is exact by construction (group counts depend only on scene sizes);
  task 3 should reproduce it.
- Long scenes: 52 movies have a scene over 200 shots, 6 over 400, max 783 (`tt0116367`, 31 scenes in total). Such a
  scene probably holds visually unrelated shots, so check accuracy by scene length in task 7. The pair cap keeps
  these scenes from dominating (12.3M possible within-scene pairs vs 82k sampled).
- Place tags: 111 movies (train 67, val 19, test 25) have `place_tag` and `action_tag` on the same set, 90% of their scenes
  tagged. Tags are lists of coarse categories (`desert`, `living room`, `yard (outside)`), 39 distinct values in
  `tt0049730` with 93 of 132 scenes repeating an earlier tag. Returning-place analysis via tags is feasible on these 111 movies,
  with the caveat that one category can cover different physical places.

## Example grid (task 2)

`results/example_grid.png`, script `scripts/data/example_grid.py`. Picked by eye from candidates found with color-histogram
similarity (easy), person-box share spread (close-up vs wide) and repeated `place_tag` (returning place).

- A returning place is a different-scene pair (label 0) that can look alike, so it is a hard negative for any
  appearance feature: tt0088247 scenes 14 and 34, same police-station interior, 19 scenes apart.
- Place tags are noisy. In tt0088247 the "bedroom" scenes 23 and 35 do not match each other or look like a bedroom,
  and tt0088944 scene 30 ("bedroom") looks like a different place from scene 16. Treat tag-based returning-place
  slices as approximate and check examples by eye before quoting numbers.
- Box share above the frame: the largest person-box share of the 992x720 frame came out at 1.48 and 1.11 in some
  scenes, so some boxes extend past the frame. Clip boxes to the frame before using them as the shot-scale proxy (task 7).
- Opening scene of tt0047396: scene 0 is shot 0 alone (black), scene 1 is shots 1-3 (earth, credits, building).

## Build pairs (task 3)

Files: `data/pairs.csv`, `data/pair_hist.csv`, `results/pairs_grid_<tier>.png`. Scripts: `build_pairs.py` (seed 0,
`--drop-dark`, official split, defaults 4 per scene and 300 per movie), `check_pairs.py`, `pair_grid.py`, `pair_hist.py`.

- 82,339 positives, each with one negative (neighbor 41,116, far 41,223) and 15,900 other_movie reference rows (`main=0`).
  Per split (positives): train 48,979, val 16,726, test 16,634. 164 of 318 movies hit the 300 cap, min 63 per movie.
- Flags from earlier tasks: the audit's count was reproduced exactly (per movie); long scenes are not a problem
  (0.3% of positives come from scenes over 200 shots); 582 negative pairs are duplicates within a movie (0.7%, left in,
  they sit inside one split and do not leak).
- Eyeballed 20 random pairs per tier. Positives include hard ones (title card vs interior, hand close-up vs face), which is
  the intended difficulty. A few neighbor negatives show the same setting from another angle.
- Color-histogram similarity (HSV 8x4x4 bins, histogram intersection) by tier, median / p90 / p99: same 0.50 / 0.74 / 0.92,
  neighbor 0.35 / 0.58 / 0.75, far 0.30 / 0.52 / 0.68, other_movie 0.21 / 0.42 / 0.57. Color alone separates tiers
  weakly, so it is a fair "not under test" feature for flagging.
- Near-identical cutoff, viewed in bands of different-scene pairs: 0.6 to 0.8 are different compositions; 0.8 to 0.9 is mixed
  (same camera setup for some, only similar color and darkness for others); above 0.9 mostly the same setup twice,
  but black-and-white and very dark frames score high without being alike.
- **Decision (with the user): treat the cutoff as a sweep**, 0.60 to 0.95 in steps of 0.05, instead of one number.
  `data/pair_hist.csv` has `hist_sim` and a flag column `ni_<cutoff>` per cutoff (different-scene pairs only), and
  `results/near_identical_sweep.csv` has the flagged counts per cutoff, split and tier. Task 7 reports accuracy on the
  different-scene pairs against the cutoff, with and without the flagged pairs. This avoids choosing the cutoff by test
  accuracy and gives a curve instead of one tiny slice. Rerun with `scripts/data/pair_hist.py --reuse` to change the grid.
- Flagged different-scene main pairs per cutoff (train / val / test; test negatives are 16,634):
  0.60: 2,973 / 912 / 880 (5.3%), 0.65: 1,529 / 454 / 453, 0.70: 721 / 196 / 199 (1.2%), 0.75: 314 / 76 / 83,
  0.80: 132 / 27 / 27, 0.85: 51 / 10 / 9, 0.90: 18 / 3 / 3, 0.95: 2 / 0 / 0. Low cutoffs give enough pairs for a
  stable estimate but include pairs that only share colors (0.6 to 0.8 looked like different compositions), high
  cutoffs are pure but too few (under 30 test pairs at 0.80 and above, so read those with a very wide CI).
- Size: `data/pairs.csv` is 20 MB and `data/pair_hist.csv` about 8 MB, both regenerable with seed 0.

## Feature extraction (task 4)

Scripts: `extract_features.py`, `check_features.py`, `extract_place_features.py`, `run_extract_features.sh` (runs all steps, resumable).
Features in `features/<model>/<imdb_id>.npy` (raw float32) with `<imdb_id>.shots.npy`; L2-normalize at use time.
Models are local in `/home/jerry/models` (DINO and CLIP were downloaded there, 0.94 GB, official `facebook/dino-vitb16` and
`openai/clip-vit-base-patch16`). Only the 183,305 middle keyframes used by `data/pairs.csv` are extracted.

| model | dim | feature | raw norm | mean cosine, random pairs | speed | full run |
|---|---|---|---|---|---|---|
| DINO ViT-B/16 | 768 | CLS token, last layer | 54 to 71 | 0.23 | 313 img/s | 581 s |
| CLIP ViT-B/16 | 512 | projected image embedding | 7.7 to 13.2 | 0.62 | 318 img/s | 571 s |
| Qwen3-VL-Embedding-2B | 2048 | last-token embedding, bf16 | 85 to 111 | 0.34 | 52.6 img/s | 3,446 s |
| place (provided) | 2048 | provided pickle vector | 8.7 to 24 | 0.66 | n/a | under 1 min |

- CLIP random-pair cosine is high (0.62) because CLIP image embeddings share a large common component, so a cosine
  cutoff for CLIP sits higher than for DINO. This is a baseline offset, not a collapse (AUC is unaffected).
- Preprocessing differs: DINO's processor squashes the whole frame to 224x224 (aspect ratio distorted, nothing lost), CLIP
  resizes the short side to 224 and center-crops, which drops about 40% of a 397x240 frame's width (more for wider frames).
  Qwen sees the full frame at its native size. A full-frame CLIP rerun is added to task 11.
- Repeat check, same shot extracted twice with different batch sizes: DINO and CLIP min cosine 1.000000 (max abs diff 1e-4 and
  2e-5). Qwen min cosine 0.996 (bf16 batch noise). Against an fp32 Qwen reference, bf16 gives mean cosine 0.999 and worst 0.994
  on 32 frames, so Qwen features carry about 0.1% noise. Not worth fp32 (about 4x the memory).
- Qwen throughput fix. The embedder's patch embedding is a Conv3d. On this ROCm build MIOpen crashed it at batch 32 ("Failed to
  launch kernel: invalid argument") and re-tuned for every new image size (frame widths differ per movie, 397 to 611+ px),
  which gave 9 img/s. Turning MIOpen off made it about 70x slower (CPU fallback). Running the same layer as a linear layer
  (`patch_embed_as_linear`, kernel equals stride so it is exact math) gives 64 img/s with no crash. Its bf16 error against
  fp32 matches the Conv3d path (mean cosine 0.9989 vs 0.9990).
- Place features: 98 of 318 movies have them (train 60, val 20, test 18; 219 have no pickle, `tt0109686` is truncated). Positive
  groups covered: train 14,407 of 48,979, val 4,856 of 16,726, test 4,269 of 16,634. other_movie rows need both movies:
  960 / 292 / 257 of 9,500 / 3,200 / 3,200. Any place-feature number must be reported with this coverage and compared with
  DINO and CLIP on the same covered subset.

## Task 5: untrained baselines (`scripts/models/baselines.py`, `results/baselines.csv`)

Rule: predict same scene when score >= cutoff. Cutoff maximizes balanced accuracy on val main-set pairs only, then is applied unchanged to test. Cosine uses L2-normalized features (normalized at use time). Tiers `neighbor` and `far` pair all positives of the split with that tier's negatives, so the positive half is identical in each row.

| Score | Val cutoff | Test bal. acc | Test AUC | neighbor | far | other_movie (ref) |
|---|---|---|---|---|---|---|
| random (seed 0) | 0.5 | 0.499 | 0.499 | 0.500 | 0.497 | 0.500 |
| HSV histogram | 0.414 | 0.680 | 0.742 | 0.657 | 0.703 | 0.777 |
| DINO cosine | 0.411 | 0.673 | 0.733 | 0.659 | 0.687 | 0.739 |
| CLIP cosine | 0.746 | 0.645 | 0.698 | 0.628 | 0.662 | 0.766 |
| Qwen embedding cosine | 0.553 | 0.670 | 0.728 | 0.656 | 0.684 | 0.789 |

Place features (18 test movies, 4,269 positive groups, cutoff tuned on the 20 place val movies): place 0.643 / 0.700, DINO 0.664 / 0.729, CLIP 0.638 / 0.692, Qwen 0.665 / 0.723, histogram 0.654 / 0.721 on the same pairs.

- The color histogram is as good as frozen DINO cosine (0.680 vs 0.673). The bar for the learned models is about 0.68, not 0.50.
- Neighbor negatives are harder than far for every score (DINO 0.659 vs 0.687), as expected for adjacent scenes.
- CLIP is the weakest untrained, perhaps partly because its center crop drops about 40% of the width (task 11 has the full-frame rerun).
- Place features do not beat DINO or Qwen when used as raw cosine, on a quarter of the test data. Report with coverage.
- No near-identical filtering and no CIs yet (task 7). Random's 0.499 is within noise (SE about 0.003 on 33k pairs).

## Task 5b: zero-shot VLM baseline (`scripts/models/vlm_baseline.py`, `scripts/pipelines/run_vlm_baseline.sh`)

Qwen3-VL-2B-Instruct (local, bf16, sdpa), both `img_1` frames in one prompt, score = logit("Yes") - logit("No") at the first answer token, averaged over both frame orders. Prompt (fixed, not tuned): "Do these two movie frames come from the same scene? Answer Yes or No." Needed the task 4 Conv3d-as-linear fix (MIOpen crash).

Pairs: first a seed-0 subsample (2,000 test, 500 val), then ALL 33,268 test pairs and 4,000 val pairs (2,000 positive, 1,000 neighbor, 1,000 far), because 2,000 pairs from correlated movies gives SE of about 0.01 or more. Cutoff -3.56 from the 4,000 val pairs (the model leans toward "No"; `evaluate.py` fits it on all 4,443 scored val pairs, the 4,000 plus 443 left from the 2k run, and gets the same -3.5625); it predicts "same" for 43% of the test pairs. Test balanced accuracy / AUC on all 33,268 pairs:

| Score | all | neighbor | far |
|---|---|---|---|
| Qwen3-VL-2B zero-shot | 0.739 / 0.816 | 0.710 / 0.780 | 0.768 / 0.851 |
| HSV histogram | 0.680 / 0.742 | 0.657 / 0.715 | 0.703 / 0.770 |
| DINO cosine | 0.673 / 0.733 | 0.659 / 0.716 | 0.687 / 0.750 |
| Qwen embedding cosine | 0.670 / 0.728 | 0.656 / 0.711 | 0.684 / 0.745 |
| CLIP cosine | 0.645 / 0.698 | 0.628 / 0.680 | 0.662 / 0.715 |
| random | 0.497 / 0.501 | 0.493 / 0.496 | 0.500 / 0.507 |

- The zero-shot VLM beats every untrained feature baseline, the histogram by +0.059, with no training. It is the bar for the learned MLPs (about 0.74, not 0.68).
- The earlier 2,000-pair run gave 0.714 / 0.800 (`results/vlm_baseline_2k.csv`), 0.025 lower: within its noise, and also a cutoff from only 500 val pairs. Report the full-test numbers.
- The two frame orders correlate at 0.845, so order matters somewhat and averaging both helps.
- Speed 14.3 pairs/s (two passes each), 35,211 pairs in 2,467 s, peak 5.1 GiB.
- Two copies of the run were launched by accident and both appended to the scores file. 304 duplicate rows were removed (kept the last), results are unaffected.
- The VLM may read "same scene" as same place or same moment differently from the labels (the open instructor question). No CIs yet (bootstrap by movie in task 7).

## Task 3b: pilot on 10 movies (DINO only), files in `data/pilot/`, `results/pilot/`, `features/pilot/`

Movies: 6 train, 2 val, 2 test drawn with seed 0 from the 318 usable (`data/pilot/list.txt`). `--max-movie 60` caps groups per movie, so 1,700 pairs: main 720 train, 240 val, 240 test, plus 500 other_movie. Everything below used only these.

| Step | Time |
|---|---|
| build pairs (`build_pairs.py`, dark-frame check included) | 10.9 s |
| HSV histograms (`pair_hist.py`, 2,026 frames) | 0.5 s |
| DINO extraction (2,026 images) | 9.9 s, 240 img/s steady (full run was 313 img/s) |
| MLP training, 30 epochs, 720 pairs, with per-epoch train/val/test metrics | 1.7 s |
| baselines, evaluation (200 bootstrap resamples) | a few seconds |

Checks: pilot DINO vectors equal the full extraction on shared shots (max abs diff 1e-4); the evaluation's test AUC (0.7640) equals the training curve's test AUC at the chosen epoch; a pilot random baseline gives 0.496.

Problems found and fixed:
- MLP stalled with raw inputs: the product of two unit-norm 768-d vectors has entries of about 1/768, so loss only went 0.688 to 0.489 in 30 epochs and val AUC peaked at epoch 1 (an untrained model). Fix: standardize `[f(a)*f(b), |f(a)-f(b)|]` with mean and std of the TRAIN pairs (fixed buffers, still symmetric in a and b). Train AUC then reaches 1.0 by epoch 4.
- Severe overfitting on the 720 pilot pairs (train AUC 1.000, val 0.70, val loss rising from epoch 2). Expected from 6 movies, so the full run is the real test, but for task 6: select the epoch on val AUC (done), tune dropout, weight decay, hidden size and epochs on val only, and watch val loss as well as AUC.
- `baselines.py` prints a `place` subset identical to `all` when no place features are passed (harmless, the full run has them).
- Bootstrap by movie with only 2 test movies gives meaningless CIs. The code is exercised, the numbers are not.

Pilot numbers (not for the report): MLP selected at epoch 2, test balanced accuracy 0.721 and AUC 0.764 vs DINO cosine 0.704 / 0.751 and histogram 0.679 / 0.744 on the same 240 test pairs. Near-identical removal at 0.60 flags 9 of 120 test negatives and moves the MLP by +0.009.

Estimate for full runs (not measured): training on 97,958 pairs is about 380 steps per epoch, so a 30-epoch run should take a few minutes per model and seed. The full test bootstrap by movie (64 movies, 1,000 resamples) will be the slowest part of evaluation.

## Task 6 plan (written before tuning, so a pivot can be judged against it)

Measured on the full data (97,958 train pairs, DINO, default hyperparameters hidden 256, dropout 0.1, lr 1e-3, wd 0.01, batch 256): about 0.6 s per epoch including scoring train, val and test, about 20 s per 30-epoch run, concat costs the same. Final models at 5 seeds are about 10 minutes, a 60-config grid about 20 minutes.

Overfitting is the first problem to solve, not a pilot artifact. In a 5-epoch run with the defaults, DINO val AUC is 0.802 at epoch 1 and 0.772 at epoch 5 while train AUC goes 0.827 to 0.973 (concat: val 0.814 to 0.783, train 0.846 to 0.983). One epoch already gives test AUC 0.800 (DINO) and 0.812 (concat), against 0.733 for DINO cosine and 0.816 for the zero-shot VLM. Those are default-setting numbers and not for the report.

Likely cause: 190 train movies, shots reused across pairs, and movie-wide cues (color, grain, lighting) shared by all pairs of a movie, which a 400k-parameter MLP can memorize.

Plan, in order (nothing is chosen by test):
1. Tune on DINO, val AUC only, 2 seeds per config: lr {1e-4, 3e-4} x dropout {0.3, 0.5} x wd {0.01, 0.1} x hidden {64, 256}, 20 epochs, plus a logistic regression floor. Freeze the winner for every feature set.
2. Final runs: 5 seeds per feature set (proposal says 3, the user decided on 5: about 4 more minutes, and early stopping makes seeds matter more), save per-pair predictions, add an averaged-seeds ensemble row.

Fallbacks if the first plan does not work, in order: (a) noise or dropout on the pair features; (b) fresh training pairs each epoch from the train movies (more variety than the cap of 4 per scene, test pairs unchanged, log it as a training-data change); (c) per-movie feature centering, only as a separate ablation because it uses unlabeled shots of the test movies; (d) if the learned models still do not clearly beat the baselines (cosine 0.673, histogram 0.680, zero-shot VLM 0.739 balanced accuracy), report that and spend the effort on the analysis of what stops it. Record every fallback tried and its val result here.

## Task 6 results (steps 1 and 2 done, fallbacks not tried)

Crash and environment rule. Two GPU hangs happened while starting the tuning grid. Cause found: I ran `/usr/bin/python3` (Arch `python-pytorch-rocm` 2.14.1 on system ROCm 7.2.4) and not the conda env. The first run segfaulted in `/opt/rocm/lib/libhsa-runtime64.so.1.18.0`, the second froze the whole machine (journal just stops, no amdgpu error). That the system stack is the root cause is likely but not proven. With `/home/jerry/miniconda3/envs/movienet/bin/python` (torch 2.11.0+rocm7.13.0, its own `_rocm_sdk_core` libhsa, confirmed in `/proc/self/maps`) the grid and all 25 final runs ran clean. Rule: always call that interpreter by full path. GPU scripts also cap PyTorch at 50% of VRAM (peak use was 2.2 GiB). The kernel was also updated 7.2.15-1 to -4 in between.

Step 1 (DINO, val AUC only, `results/tuning_dino.csv`). Flat grid: 16 MLP configs span val AUC 0.8022 to 0.8031 (seed sd 0.0003), logistic regression 0.7995. Winner: hidden 256, dropout 0.5, lr 1e-4, wd 0.1 (wd 0.01 ties). Weight decay does nothing at these learning rates. Frozen for every feature set.

Step 2 (5 seeds, 20 epochs, epoch chosen on val, `results/task6_summary.csv`, `results/curves_overfit.png`). Test ROC-AUC, mean over seeds: dino 0.801, clip 0.754, dino_clip 0.811, qwen 0.811, place 0.772 (98 movies, 8,538 test pairs). For reference on all test pairs: DINO cosine 0.733, histogram 0.742, Qwen embedding cosine 0.728, zero-shot VLM 0.816. Place baselines on the same 8,538-pair subset are DINO cosine 0.729 and place cosine 0.700, so the learned place model gains 0.07 over place cosine and 0.04 over DINO cosine there. Accuracy and balanced accuracy at the val cutoff come with task 7.

Reading: the learned MLP clearly beats every untrained feature score, but the best (dino_clip, qwen: 0.811) is still 0.005 below the zero-shot VLM in AUC, and the MLP adds only +0.004 AUC over a logistic regression on the same features. Train AUC reaches 0.91 to 1.00 while val and test stay near 0.80, so the pair features carry a ceiling of about 0.80 for DINO that more regularization did not move.

Fallback trigger (plan above): "does not clearly beat the baselines" is met for the VLM (0.816) and not for cosine and histogram. No fallback (a), (b) or (c) was run. Whether to run them, and in what order, is for the user to decide, judged on val only.

## Task 6 fallbacks: screening on DINO (val AUC only, 2 seeds, `results/tuning_fallbacks_dino*.csv`)

All three fallbacks (a) noise / feature dropout on the standardized pair features, (b) fresh train pairs every epoch, (c) per-movie centering, alone and in every combination (24 configs, MLP frozen at hidden 256, dropout 0.5, lr 1e-4, wd 0.1). First screen with a 40-epoch cap, then the same grid with a 100-epoch cap because the cap bound for 14 of 24 configs (best epoch 37 to 40): 9 configs moved by more than 0.0005 (max +0.0042) and only 2 of 48 runs now peak at 95 or more epochs. The 100-epoch grid is the one used. Mean val AUC of key configs (100 epochs, seed sd 0.0002):

| config | val AUC |
|---|---|
| all off (the committed task 6 setting) | 0.80310 |
| (a) noise 0.5 only | 0.80530 |
| (b) fresh pairs only | 0.81070 |
| (b) + (a noise 0.5), the default winner `_fb` | 0.81325 |
| (c) centering only | 0.81575 |
| (b) + (c) | 0.81930 |
| (b) + (a noise 0.5) + (c), the ablation winner `_fbc` | 0.82075 |
| best of all 24: (a noise 0.5 + dropout 0.2) + (b) + (c) | 0.82155 |

Marginal effects averaged over the other factors: fresh pairs +0.0059, centering +0.0095, any corruption +0.0020. Corruption adds about the same alone (+0.0022) and on top of fresh pairs (+0.0026), fresh pairs and centering are the larger levers. Fresh pairs also make the net train much longer before val peaks: best epoch 31 to 34 with fresh pairs alone and 51 to 98 with fresh pairs plus corruption (center off), against 5 to 7 with nothing.

Selection rule, written before looking: highest mean val AUC, ties within 0.001 go to the simpler config (fewest components). Center off: the top config is within 0.001 of four others, fresh alone is 0.0030 below, so the pick is the simplest in the band with the highest val, fresh pairs + noise 0.5 (`_fb`). Center on: five equally simple configs lie within 0.0009 of the top, I took fresh pairs + noise 0.5 + centering (`_fbc`, 0.0004 below the top, inside the seed noise) so that `_fbc` differs from `_fb` by centering only. That last tie-break is a choice, not part of the rule.

Caveats: (b) changes the training data (new combinations of the same 104,608 train shots, 9.5% of a fresh draw overlaps the fixed pairs, val and test pairs unchanged, no new shots). (c) uses unlabeled shots of the test movies (transductive), so `_fbc` is reported as an ablation and never as the default. Everything here is val; test numbers come from the final runs in task 7b. The fallbacks ran on the movienet GPU stack for about 1.5 h with no freeze.

## Task 6 fallbacks: final runs and verdict (d) (test, `results/eval.md`)

Final runs: `_fb` (fresh train pairs each epoch + feature noise 0.5) and `_fbc` (the same + per-movie centering), 5 seeds, 100 epochs, five families. Frozen on val by the rule above, test never chose anything. CLIP `_fb` best epochs average 88.8 of 100, so the epoch cap may bind for CLIP.

Verdict (d): with the fallbacks the learned models pass the zero-shot VLM on test. Paired balanced accuracy against the VLM: Qwen +0.013 [+0.007, +0.019], DINO+CLIP +0.007 [+0.000, +0.015] (borderline, AUC +0.010 clear), DINO -0.002 (tie), CLIP -0.039, place -0.022 (own pairs; place trained on 60 movies, see the audit section). Disclosure: this round was triggered by the test comparison above; on val no plain model clearly beat the VLM either (audit section), so the decision would have been the same. Fallback (b) recombines the same train shots (training-data change), (a) is train-only noise.

What the fallbacks did not fix: neighbor-scene negatives remain the hardest tier, recall still falls about 0.2 from the closest to the farthest shot gap, and same-scene pairs that differ in color stay poorly recalled.

Centering ablation (`_fbc` minus `_fb`, `results/eval_centering.md`): balanced accuracy +0.006 DINO, +0.007 CLIP, +0.006 DINO+CLIP, +0.002 Qwen (not clear of 0), +0.016 place. The gain sits on far negatives, not neighbor negatives, and other-movie accuracy drops by 0.027 to 0.052 for every family, so movie style is a large part of what the models separate. `_fbc` is transductive and stays an ablation.

## Task 8: person blackout ablation (`results/blackout.md`, `results/blackout.csv`, `scripts/blackout/detect_people.py`, `blackout.py`, `run_person_blackout.sh`, `eval_blackout.py`)

- Detector: torchvision Faster R-CNN ResNet50-FPN v2, COCO weights `fasterrcnn_resnet50_fpn_v2_coco-dd69338a.pth` (public file from download.pytorch.org,
  hash prefix checked, saved in `/home/jerry/models/fasterrcnn`, loaded with `weights_only=True`; the only download of this task). Person class, score kept >= 0.3 in
  `data/boxes/<movie>.npz` (fractions of the frame), cutoff 0.5 used everywhere after. Run at short side 480 px (trial on 3 movies: recall of MovieNet boxes 0.927 at
  480 against 0.921 at 240, 40 against 64 img/s, so 480). All 183,305 shots of pairs.csv in about 76 min, 40.4 img/s, 3.88 GiB peak (cap 50%).
- Speed trap: MIOpen's default kernel search took 153 s for the first batch of 16 and repeats for every new frame size (movies differ in width), 1 img/s overall.
  `MIOPEN_FIND_MODE=FAST` (set at the top of `detect_people.py`, before torch loads) removes it with the same results (47 img/s from the first batch).
- Detector against MovieNet `img_1` boxes (`results/detector_vs_movienet.csv`, 247 movies, 73,516 shots, 130,543 MovieNet boxes), score 0.5: recall of MovieNet boxes
  (IoU >= 0.5) 0.922, correlation of the largest-box share 0.848, mean absolute difference 0.061, same box count on 53.0% of shots, 2.2% of shots with no detection.
  The detector finds 231,844 boxes, 1.8 times as many: MovieNet marks only cast members, so only 52.7% of detector boxes match an annotated one (a lower bound on precision).
- Coverage: 88.2% of test shots have a detected person, 79% of test pairs have one on both shots (MovieNet boxes: 27%). Detector slices: `data/pair_slices_det.csv`.
- Blackout: people boxes filled black before the model's own resize (`scripts/blackout/blackout.py`, `extract_features.py --mask-boxes ... --mask-mode person|random`). Random
  control: boxes of the same width and height at uniformly random places (seeded per movie and shot). On shots with a detected person the person blackout covers a mean
  55.9% of the frame (median 58.0%, 90th percentile 91.1%), the random control a mean 51.0% (overlapping boxes), so it is a slightly weaker intervention. Frames without a
  detected person are unchanged in both. Features: `features_person/`, `features_random/` (DINO, CLIP, 318 movies, about 330 img/s each). Qwen blackout was not run (about 1 h per condition).
- Models: DINO, CLIP, DINO+CLIP, frozen plain setting (20 epochs, fixed pairs) and `_fb` setting (100 epochs, fresh pairs, noise 0.5), 5 seeds. `train_pair_mlp.py --score-on`
  scores the trained model on the altered features of the same pairs (pretrained), and a separate run retrains on them. The original models are retrained as well (`*_t8`
  names in `results/task8/`) so the comparison is within one run, they reproduce the earlier AUCs (DINO plain 0.803).
- Result (test, 33,268 pairs, 1,000 movie resamples): blacking out people costs a model that never saw it 0.089 to 0.126 balanced accuracy and 0.111 to 0.161 AUC, a
  retrained model 0.035 to 0.055 balanced accuracy and 0.041 to 0.070 AUC. The random control costs the same: person minus random is 0.003 to 0.009 AUC for pretrained
  DINO-based models (the control covers 5 points less area), no difference after retraining (-0.001 to -0.002, CIs include 0), and CLIP is hurt less by people than by random
  boxes (+0.013 AUC). So at this coverage there is no measurable person-specific cost: removing people hurts about as much as removing the same amount of picture elsewhere,
  and more than half of the pretrained drop is the shift to frames with black boxes (retraining recovers 51% to 67% of the person drop).
  Pairs where no frame was altered (1,049): pretrained scores unchanged, AUC change 0.0000 (asserted in code).
- Limits: the blackout is heavy (over half the frame), so this cannot separate "people" from "a lot of picture". A targeted version (largest person only, a score cutoff of 0.8,
  or only people above a size) would test it; not run. Boxes are not dilated, hair and outlines can remain. The random boxes can land on people.
- Task 7b follow-up (`results/eval_det_slices.md`, `results/eval_after_det_test.csv`): shot-scale and people slices with detector boxes cover 26,280 test pairs instead of 9,151,
  half-widths drop from about ±0.017 to ±0.011. Corrections to the MovieNet-box reading: wide+close is the lowest scale cell for every model including Qwen (0.736) and the VLM
  (0.730), and pairs with many people on both shots are easiest for Qwen and the VLM (3+3 0.775 and 0.776 against 1+1 0.730 and 0.726).

## Task 8b: area-matched controls, lighter blackouts, background-only, Qwen (`results/blackout_b.md`, `results/blackout_q.md`, `scripts/pipelines/run_blackout_area_matched.sh`)

- New modes in `scripts/blackout/blackout.py`: `person_shift` (the person mask moved by a random wrap-around offset, exact same area and shape), `largest` (largest person only, 43.3% of the frame on shots
  with a person against 55.9% for all people), `largest_shift`, `keep` (only the people kept, background black, 44.1% black) and `keep_shift`. Features in `features_<mode>/`
  (DINO, CLIP for all; Qwen for person and person_shift), results in `results/task8b/` and `results/task8q/`.
- Result, retrained models, ROC-AUC (mode minus its area-matched control, test): DINO and DINO+CLIP lose less when the people are removed than when the same mask is removed
  elsewhere (person +0.018 to +0.025, largest +0.007 to +0.014); Qwen the same (+0.011 to +0.015); CLIP shows no difference (person +0.005 to +0.006, largest -0.005).
  Keeping only people against keeping a moved region: tie for DINO (+0.004), +0.009 to +0.010 DINO+CLIP, +0.028 CLIP. So the task 8 line "no person-specific cost" is wrong for DINO-based
  models and Qwen: the background carries more same-scene signal than the people region of equal area. Without retraining the picture is mixed (a distribution-shift effect).
- Limits: boxes contain background, a moved mask can land on people, contrasts are uncorrected (36 for DINO and CLIP families, 2 per Qwen setting).
- Qwen bf16 embeddings move with batch composition: on shots with no detected person the cosine to the original feature is 0.9993 mean (min 0.9952), up to 0.30 logits on the pairs'
  scores, AUC effect under 0.001. `eval_blackout.py --tol` loosens the unaltered-pair assert for Qwen only.
- Item 4: paired contrasts between 7b slice cells (`results/slice_contrast.csv`, section in `results/eval_det_slices.md`).

## Decision (2026-11-29): the label is scene segment, not physical place

- The user chose to keep "same scene" as the MovieNet scene segment (story continuity), not physical place. No relabeling by `place_tag`. The report should say that a segment can span several places and a place can recur in several scenes, and that this probably explains the hard neighbor-scene negatives and the weak place features. Not measured: how often same-place/different-scene pairs occur (the human check could count them).

## Task 10: human check and error analysis (2026-12-02, `results/human_check/scores.md`, `results/error_analysis.md`)

- Human check, 100 test pairs (50 same, 25 neighbor, 25 far), two annotators, same items. Accuracy on answered items: A 0.750, B 0.793; with can't tell counted wrong: 0.660, 0.650. Can't tell: A 12, B 18, both 5.
  Kappa 0.757 on the 75 items both answered (raw agreement 0.880), 0.527 on three answers. Same 75 items: A 0.747, B 0.813, MLP Qwen `_fb` 0.760, DINO+CLIP `_fb` 0.747, VLM 0.707. Humans and models tie within about +-0.10.
  Same-scene pairs are the hardest tier for the humans too (A 0.689, B 0.721 against 0.810 to 0.895 on neighbor and far answered items).
- Error analysis: 50 random errors of MLP Qwen `_fb` (val cutoff -0.077), one rater, sorted by eye. Close-up or no place in view 23, unrelated content inside one scene label 9, returning place 7, label in doubt 5, true miss 6.
  "Best model" was first taken as the highest learned test balanced accuracy from 7b (Qwen `_fb`, 0.751), which broke the never-choose-from-test rule. It was checked afterwards on val (`results/eval_after_val.csv`): Qwen 0.7506 / 0.8292 (balanced accuracy / AUC), DINO+CLIP 0.7483 / 0.8285, DINO 0.7387 / 0.8166. Qwen is first on val but the lead over DINO+CLIP is a tie (0.0023, 0.0007).
- Limits: one rater and 50 items for the categories, 100 items for the human check. The two numbers are descriptive, not tested.
- Recheck, blind (`results/error_analysis/recheck/scores.md`, `scripts/analysis/score_recheck.py`): 50 errors plus 26 correct controls shuffled, one rater, two frames per item, scene and place answers.
  The first by-eye pass overcounted close-ups and undercounted label doubt. Rater scene answer opposite to the label: errors 16/40 = 0.400 [0.263, 0.554], controls 2/23 = 0.087 [0.024, 0.268], p = 0.009. All of the gap is in missed-same errors (12/18 = 0.667, controls with label 1: 0/11), false-same errors 4/22 = 0.182 are at the control level 2/12 = 0.167.
  No place in view: errors 9/50 = 0.180, controls 4/26 = 0.154 (p = 1.000), so close-ups are not over-represented among errors (first pass said 23/50 = 0.46; 12 of those 23 became true_miss because the rater saw places in them).
  Derived categories agree with the first pass on 23/50, kappa 0.331. Recheck counts: true_miss 27, unrelated_in_scene 10, close_up 9, returning_place 2, label_doubt 2. Of the 27 true_miss, 20 are false same on frames the rater called different places (16 of them also a different scene, so the label holds), 7 are missed same.
  The derived label_doubt (2) undercounts doubt: it is defined for false same on neighbor pairs only, while the scene disagreement above is mostly on missed-same errors.
  Limits: one rater who knows the project, 26 controls, can't tell 10/50 on errors, scene and place are first impressions. Descriptive.
- Recheck, the rater's own reasons for the 12 missed-same errors answered "different" (items 18, 29, 30, 32, 36, 48, 49, 53, 56, 57, 65, 75), written down afterwards by the rater:
  5 were guesses on frames with no usable evidence (30 blurred, 48 close-up and haze, 18 close-up of a photo, 32 and 49 "cannot imagine a sequence"), with "different" as the tie-break instead of can't tell, so the 16/40 disagreement rate is an upper bound on label doubt.
  6 were a visible change read as a scene change: indoor to outside (65), stone walls to office (53), brick to limestone (57), suits to no suits (75), outfit and room changed (36), different characters (56). Item 29 was a toss-up.
  My earlier by-eye reading of these items was wrong on several (36, 56, 65), the rater's account replaces it.
- Recheck, place against scene (`scores.md`, section "Place against scene"): the rater's scene answer follows the place answer on 46/54 = 0.852 [0.734, 0.923] items. The place answer matches the label on 47/63 = 0.746 [0.627, 0.837]: same place with label same 17, different places with label different 30, same scene in different places 11, different scene in the same place 5.
  So the errors sit where place and scene come apart (insert or indoor/outdoor cut inside a scene, returning place across scenes), and a person judging by place fails there too. Sample is errors plus controls: a mechanism, not a rate. (In chat I first said 13 mismatches, 9 and 4, from the 54-item subset with a scene answer, the 63-item table above is the one to quote.)
- Color lure check (`results/false_same_color.md`, test, qwen `_fb`): false-same errors have higher histogram similarity than correct negatives, AUC 0.645 [0.627, 0.665] (neighbor, 2,481 errors) and 0.606 [0.585, 0.629] (far, 1,561), Spearman of model score with histogram similarity on negatives 0.233.
  The histogram baseline gets 0.507 (neighbor) and 0.631 (far) of the false-same errors right, and only 6 of the 20 sampled errors the rater called different places are above the histogram cutoff (median 0.310). Missed-same errors have LOWER color similarity than correct positives (AUC 0.301 [0.285, 0.317]), as in the color slice.
  My chat guess that false-same errors fit a color shortcut was only partly right: color is a weak lure, most false-same errors on different places are not explained by it. Style, light, costume and cast are untested.
  All 17 models (plain, `_fb`, `_fbc` of five families, DINO cosine, VLM; `results/false_same_color.md`, `.csv`): every false-same CI is above 0.5 (neighbor 0.623 clip_fbc to 0.717 dino_fb, far 0.580 qwen to 0.696 dino_fb), every missed-same AUC below (0.222 dino_cos to 0.329 clip_fbc).
  The lure is strongest for DINO (and DINO cosine) and weakest for CLIP and Qwen, following rho (0.333 to 0.410 against 0.198 to 0.237). The VLM is at the DINO level on neighbor (0.693) with rho 0.267. Fallbacks and centering do not change it (dino 0.704, dino_fb 0.717, dino_fbc 0.696, overlapping CIs). The histogram baseline is right on 0.410 to 0.531 (neighbor) and 0.522 to 0.657 (far) of any model's false-same errors.

## Decision (2026-12-02): headline model rule

- Headline model = highest val AUC among the learned `_fb` models, decided on val, not test. Tie-break: if the gap is under about 0.005 val AUC, take the simpler or cheaper model.
- Applied: Qwen `_fb` (val AUC 0.8292) is the headline, DINO+CLIP `_fb` (0.8285) is a tie by this rule and is reported next to it. By the tie-break DINO+CLIP is the cheaper model, so say both in the write-up and do not claim Qwen is better.
- All finalists stay in the test tables (`results/eval.md`), the headline is only a label. The task 10 error sample used Qwen `_fb`, chosen before this rule, and the model choice is the same under it.

## Task 9: retrieval (2026-12-02, `results/retrieval.md`, `scripts/pipelines/run_retrieval.sh`)

- Setup written before any result: anchors = shots of scenes with 2 or more shots, at most 100 per movie (seed 0), pool = every other scene-labeled shot of the same test movie, relevant = the anchor's scene mates. Metrics AP/mAP and hit@1/5/10, bootstrap by movie.
  Anchors are drawn by shot, so long scenes dominate (0.83 of anchors are in scenes of 11+ shots). A scene-weighted draw would put more weight on short scenes and was not run.
- Pool features: DINO, CLIP, Qwen for all 105,420 labeled test shots in `features_pool/` (new root, the old cache is untouched). A pool shot's feature equals the cached one (cosine 0.9999999 on a pilot movie).
- Models: the four `_fb` families retrained with the frozen task 6 config and `--save-model` (weights in `results/task9/model_*.pt`, gitignored, regenerate with `scripts/pipelines/run_retrieval.sh train`). Retrain is deterministic: the 5-seed test AUC and every logit equal the old preds
  (max |dlogit| 0.000). Scoring a known pair through the pool-feature path matches the saved score to 0.0000 for DINO, CLIP, DINO+CLIP and to 0.125 logits for Qwen (bf16 batch effect, see Lessons).
- Results: see tasks.md and `results/retrieval.md`. DINO+CLIP `_fb` is best (mAP 0.338, hit@1 0.748), Qwen `_fb` is clearly lower (0.311, 0.690), the opposite of the pair task order. The learned models beat cosine on mAP (+0.037 to +0.057) but not on hit@1 (DINO +0.006, Qwen -0.005, inside 0).
  The temporal reference (rank by shot-index distance) reaches mAP 0.836, so appearance ranks scene mates far below what the order of the film gives.
- Headline rule (2026-12-02, val AUC on pairs) is unchanged: it was set for the pair task. Retrieval is reported next to it, and the model was not picked by retrieval numbers.
- Not run: zero-shot VLM (10.5M pairs in total, about 165k per movie, roughly 0.2 s per pair for both frame orders), histogram baseline (no pool histograms), place family (98 movies only).

### Task 9 follow-up: retrieval failures (2026-12-02, `results/retrieval_failures/failures.md`, `scripts/evaluation/retrieval_failures.py`)

- DINO+CLIP `_fb`, same 6,400 anchors. hit@1 fails on 1,612 anchors (0.252). In 85.2% of those the wrong top-1 is from a far scene, 14.8% from an adjacent scene. Top 10 composition: same scene 0.492 (chance 0.034), adjacent scene 0.044 (0.023), far scene 0.464 (0.943).
  So the model is strongly scene-aware and the failures are not mostly boundary confusions between neighbors. hit@1 failure rate falls from 0.858 (1 scene mate) to 0.193 (10+).
- By eye, 40 random hit@1 failures, one rater: recurring element (same character, prop, set or reused footage in another scene) 14, lookalike 9, label in doubt 8, no place in view 5, scene made of visually unrelated shots 4.
  Wrong top-1 within 20 shots of the anchor: 0.203 of failures, in line with the 8 of 40 label-in-doubt calls. A human second look at that call is requested (`results/retrieval_failures/README.md`).
- The 16 low-AP anchors with a correct top-1 (`sheet_deep_*.jpg`) show the same pattern: scene mates mixed with the same actors or sets from other scenes, some only 10 to 15 shots away across a short scene. Looked at, not counted.

### Task 9 follow-up: scene-weighted anchors and a color floor on label noise (2026-12-02)

- Scene-weighted draw (`retrieval.py --anchor-sampling scene`, `results/retrieval_scene.md`): pick scenes with 2+ shots uniformly (at most 100 per movie), then one shot each, 5,201 anchors. The default `shot` mode was re-run on 2 movies and gives the same anchors and metrics (max difference 0.0).
  DINO+CLIP `_fb` hit@1 0.539, mAP 0.282 (shot-weighted 0.748 and 0.338): short scenes are much harder, so the shot-weighted numbers overstate a typical scene. Model order and the MLP-vs-cosine pattern are unchanged. Both tables go in the write-up.
- Near-identical floor (`results/retrieval_failures/dup_check.md`, `scripts/evaluation/failures_dup_check.py`): share of the 1,612 hit@1 failures whose wrong top-1 has HSV histogram similarity with the anchor of at least 0.80 is 0.063, at least 0.90 is 0.016 (random far shot: 0.001 and 0.000). Color-identical frames explain a small part of the failures,
  well below the 8 of 40 (0.20) I called label in doubt by eye, so most of those are same-moment frames that differ in color. The human second look on the 40 items settles it.
- MovieNet character ids cover too few shots to check the recurring-element category: 10,671 of 105,420 pool shots (0.101) have an `nm…` id on `img_1`, and only 24 of 1,612 failures have one on both the anchor and the wrong top-1.

### Human second look at the 40 retrieval failures (2026-12-02, `results/retrieval_failures/failures.md`)

- One annotator, blind to my categories, 40 random hit@1 failures: same 19, different 11, unsure 10. Share `same` 0.475 (95% CI 0.315 to 0.639). I had called 8 label in doubt (0.20); the annotator agreed on 6 of them and called 13 of my other 32 `same` (kappa 0.227). My by-eye count was too low.
- The `same` calls are on far scenes too (16 of 34 far-scene items, 3 of 6 adjacent), three of them over 1,000 shots away. Consistent with a place-based reading of "same scene" (the instructor question stays open), not proven: the annotator was not asked which they used.
- If this share held for all failures, a person-judged hit@1 of DINO+CLIP `_fb` would be about 0.868 (0.827 to 0.909) instead of 0.748, top-1 only, no statement on mAP. Treat as a rough bound: one annotator, 40 items.
- Caveat for task 10: the error analysis of 50 pair errors (`results/error_analysis.md`) counted label in doubt as 5 of 50 by my eye alone. By this result it is probably an undercount there too. Not re-checked by a human.
- Write-up: say the retrieval numbers are against MovieNet scene segments, and that a person accepts a large share of the top-ranked wrong shots as the same scene or place.

### Can MovieNet annotations define "same physical place"? (2026-12-02, checked after the 40-item human review)

- `place_tag` is a place TYPE from a fixed vocabulary (top tags: meeting room, living room, road, forest jungle and canyon, bedroom), a list per scene, not a place identity: two different living rooms share the tag. It exists on 13,700 of 42,281 scenes (0.324) in 111 of 318 movies, 1,733 distinct tag lists. It cannot label "same physical place", and it covers a third of the data.
- `story` segments (4,145 over the 318 movies, about 13 per movie, with shot range, description, subtitles) are coarser story units. They do not explain the human `same` calls on the 40 retrieval failures: the wrong top-1 is in the same story segment as the anchor for only 8 of 38 items (5 of them called `same`), and 12 of the 17 `same` calls are in different story segments. Not a usable proxy for place.
- So a place-based label needs new human labels. Options and the instructor question are in tasks.md. The label stays scene segment (decision of 2026-11-29) until the instructor answers.

## Decision confirmed (2026-12-02): the target is the same scene segment

- The user confirmed that "same setting" in the proposal means the same MovieNet scene segment, not the same physical place. All training, pair labels, retrieval relevance and metrics use segments (as already assumed since 2026-11-29). No instructor question is needed.
- Consequence for the write-up: a person accepts many wrong top-1 retrieval shots as the same scene or place (19 same, 11 different, 10 unsure of 40, one annotator, `results/retrieval_failures/failures.md`). Report this as a limitation of the label, with the rough person-judged hit@1 of about 0.87 (0.83 to 0.91) next to the 0.748 by the labels, top-1 only.
- Nothing is retrained or rescored because of this.

## Related work, read in full (2026-12-02)

Read from the full text (PDF text extracted locally): Baraldi et al. 2015 (arXiv HTML), MovieNet (ECCV 2020, incl. supplement), ShotCoL (CVPR 2021), ScN (CVPR 2022), BaSSL (ACCV 2022, arXiv 2201.05277),
REFRAMED (arXiv 2608.09765), ComicScene154 (arXiv 2508.16190), Choi et al. 2019 (arXiv 1912.05534, abstract, intro and method; the results section was only grepped), Zhou et al. 2025 and Kobayashi et al. 2025 (HTML).
NOT read: CAT (AAAI 2023, the AAAI page blocks automated access and no arXiv copy was found). The ICLR 2026 genre-prior paper was only seen in a search summary.

What each paper says, and how it relates to ours:
- **Same formulation, different use.** Baraldi et al. train a Siamese network on the middle frame of shot pairs (plus transcript words) with a contrastive loss, balanced batches from all pairs, then spectral clustering for boundaries.
  Their test is boundary quality on 11 BBC Planet Earth episodes (M_iou 0.48, F_co 0.62 average, table read from a flattened conversion), not pair accuracy. They give no failure analysis and no annotator count or agreement.
  So no number of theirs is comparable with ours. The pair classifier itself is not evaluated there.
- **MovieNet annotation.** Annotators watch two adjacent shots with frames before and after (Fig. B9), decide scene change or not, can answer "unsure", each chunk (500 to 700 shots) goes to three annotators and disagreements go to two more (supplement B.3). No agreement statistic is reported.
  The supplement says visual cues are not enough for some boundaries, because frames look similar and character, action and audio are needed (Flight scenes 84 to 89). Splits: 25K/8.9K/8.1K scene segments, no movie overlap.
  Baselines: MS-LSTM AP 0.465, and place feature only 0.442 against audio 0.210, character 0.213, action 0.227 (Table C6). Agrees with ours: place-type signal and appearance carry most of the boundary cue. Differs: our place features (0.703) did not beat DINO (0.727), but ours is a pair classifier on 98 movies, theirs a boundary LSTM, so not a contradiction. (Audit: trained on the same 60 movies, DINO and place tie, see the audit section.)
- **REFRAMED vs MovieNet.** REFRAMED (appendix, one movie, Les Miserables 2012) says MovieNet has 228 scenes against its own 113 and that MovieNet boundaries "consistently oversegment, in particular in settings when neighbouring shots are visually different but in fact just a different view of the same scene". It describes MovieNet annotators as seeing "only stills from neighbouring shots".
  The MovieNet supplement says annotators watch the shots, so that description does not match the MovieNet paper. It is also a single movie, its own annotation has no double annotation, and it was inspected by the REFRAMED authors, not measured at scale.
  Use it as a supporting example only. Our own evidence is the human check (19 of 40 retrieval failures called same) and the error analysis, both one or two annotators.
  BaSSL reports the same pattern from the model side: "the noise existing in the ground truth" for pseudo-boundary mismatches, and an "over-segmentation issue in many cases using any competing methods" (appendix of arXiv 2201.05277).
- **ComicScene154** (comics, not movies): three groups of two annotators on a third of the data, average pk 0.17 against the authors' labels, and it states "a major challenge in scene segmentation remains the lack of an intersubjective definition of a scene" (one tester segmented into much shorter scenes).
  Supports the ambiguity reading, but it is a different medium and metric.
- **ShotCoL, ScN, BaSSL.** All use MovieNet 190/64/64 scene-labeled movies and report boundary AP, so numbers do not compare with our pair accuracy. Protocol points that matter for us:
  ShotCoL pretrains on all 1,100 movies (test movies unlabeled) and trains the classifier on the 190 train movies. ScN says earlier pretraining that includes test videos is "not recommended" and also reports train-only pretraining. BaSSL follows ShotCoL (all 1,100 movies, shot encoder frozen when training the boundary head).
  We use frozen generic features and train only on the train movies, so we do not touch test movies, except the transductive `_fbc` centering ablation, which is labeled as such.
  Frozen generic features are the baseline row in their tables, not their method: ImageNet ResNet-50 AP 41.26 and Places 43.23 on MovieScenes (ShotCoL Table 2, copied in ScN Table 1), against ShotCoL 53.4 and BaSSL 56.26 to 57.40 (10 and 40 epochs).
  So in-domain self-supervised pretraining beats frozen generic features in their setting. We have not tested that, and our overfitting to movie style makes it a fair open follow-up. Different tasks and metrics, so this is not a contradiction of our 0.75 plateau.
  ShotCoL Table 1: 3 keyframes per shot gave AP 56.13 against 55.24 for 1 keyframe at 4 shots of context (validation). Supports the planned 3-keyframe follow-up (task 11), the gain is small there.
  ShotCoL Fig. 4 and 5: nearest-neighbor retrieval inside a movie, ImageNet and Places ResNet features return visually similar shots "almost none of them are from the query shot's scene" (qualitative figure, no numbers in the text). Our frozen DINO and CLIP retrieval (task 9) is scored with hit@1 0.655 to 0.748 and mAP 0.244 to 0.338, with the temporal reference at 0.940 and 0.836. The two agree on direction (appearance retrieval is far from the scene structure) and differ on features (ours are DINO and CLIP, theirs ResNet) and metric.
  ScN and BaSSL: scene-consistency and NMI analyses show the same issue, longer scenes have more visual diversity (BaSSL NMI, scenes of 8 to 32 shots). Agrees with ours: recall falls with scene length and gap.
- **Background and scene bias.** Choi et al. 2019 measure that a Places365 ResNet-50 with a linear classifier gets 59.7% on UCF-101 (chance 1.0%), a scene bias of log(59.7/1.0) = 4.09, and add a human-mask confusion loss, which pushes the model to be unable to predict actions when people are masked.
  Zhou et al. 2025 (action recognition, Kinetics-50): a model trained on segmented humans only falls from 49.93 to 23.46 accuracy, "due to loss of context cues", and background bias (SBErr) falls from 23.42 to 2.09, concluding "background remains important for action understanding". Kobayashi et al.: masking the background "widens the gap between training and inference" because it "severely alters the appearance".
  None of the three tests scene or place matching, or retrieval, so none tests removing people on our task. Consistent with our blackout result (background carries more signal than people, area-matched control), but it is a different task and the agreement is by analogy. Their warning about appearance shift applies to our black boxes, which is why the area-matched moved-mask control and retraining were needed.

Net: we found no paper that contradicts a finding of ours. The pair-level frozen-feature classifier, the zero-shot VLM baseline, the retrieval protocol and the person blackout have no direct counterpart in what we read, so those results stand on our own evidence.
Left for the report: say that boundary AP and our pair accuracy are not comparable, and cite REFRAMED only as a one-movie example.

## Audit 2026-12-02 (code, method, reports)

Whole-repo audit. Checked and correct: splits (no movie crosses splits, other-movie pairs stay in their split), labels (no positive across scenes, no negative inside one), the fresh-pair sampler on the real pool (train only, labels match scenes, neighbor share 0.499), train-only standardization, val-only epoch and cutoff choice, the run settings in every `preds_*.json`, and the headline cells (recomputed independently with sklearn). `scripts/evaluation/selfcheck.py` now repeats these checks (ALL CHECKS PASSED). Fixes and corrections:

- CLIP blackout controls (task 8b) are not area-matched for CLIP, whose center crop sees only the middle 60% of the width (`scripts/blackout/clip_crop_area.py`, `results/clip_crop_area.csv`, 33,021 altered test shots). Black share inside CLIP's crop: person 0.683 vs person_shift 0.560, largest 0.577 vs largest_shift 0.433, keep 0.317 vs keep_shift 0.440 (full frame equal: 0.559, 0.433, 0.441). The task 8 random control is close inside the crop (0.676 vs 0.683). So CLIP's 8b keep advantage (+0.028) is explained by the crop and is not evidence about people. For person the crop hides MORE of CLIP's view, so CLIP's person tie and the DINO+CLIP person advantage are conservative, not reversed. DINO and Qwen see the full frame and are unaffected. Caveat added to `blackout_b.md` and `blackout.md`. A full-frame CLIP rerun (task 11) would settle it.
- Fallback trigger: task 6 read the trigger on TEST (DINO+CLIP AUC 0.811 vs VLM 0.816). On the 4,443 val pairs the VLM scored (`results/eval_before_val_vs_vlm.csv`, cutoffs fit on val, diagnostic), plain models minus VLM AUC: DINO+CLIP +0.008 [-0.002, +0.018], Qwen -0.001 [-0.012, +0.011], DINO -0.003 [-0.014, +0.009]. No plain model clearly beat the VLM on val either, so a val trigger gives the same decision. The headline-model rule (val AUC) was also written after the test numbers were known. Both disclosed in `eval.md` (paired differences).
- Place vs DINO had unequal training data: place trains on 28,814 pairs of 60 movies, DINO on 97,958 of 190. DINO retrained on the same 60 movies (`features_placemovies/dino` = links to the 98 place movies, `preds_dino_pm_*`, `preds_dino_pm_fb_*`, identical 48,573 pairs): DINO minus place, test, plain -0.002 [-0.011, +0.010] balanced accuracy, AUC +0.001 [-0.009, +0.011]; `_fb` +0.012 [-0.001, +0.027], AUC +0.009 [-0.001, +0.021] (`results/eval_place_data_plain_test.csv`, `eval_place_data_fb_test.csv`). Full-data DINO `_fb` leads by +0.022 [+0.007, +0.035], so about half the gap is training data and the rest is inside the noise. Place does not lose to DINO at equal data. Readings updated in `eval_before.md`, `eval_after.md`, `eval.md`.
- Color lure (`false_same_color.md`): AUC above 0.5 for every model and the DINO-highest order follow from score-color correlation (rho) and the definition of a false-same error; readings reworded, only the VLM row and the `hist right` shares are informative.
- VLM val coverage: 4,443 val pairs (4,000 subsample + 443 from the 2k run), not all val pairs; same cutoff either way.
- Shot-scale terciles are pair-weighted (an anchor counts twice): 0.291, 0.490 against unique-shot 0.299, 0.496 (MovieNet boxes), 0.314, 0.523 against 0.323, 0.528 (detector). Kept as is, wording corrected.
- Code: one `val_cutoff` and one `md` in `evaluate.py` (were copied in 8 and 5 scripts, outputs verified byte-identical after the merge), trainer defaults now the frozen setting, per-run `preds_*.json` and `results/task9/` (weights) added to `pack_preds.sh` as groups `runinfo` and `task9`.

## Task 12: write-up inputs (2026-12-02, `scripts/reporting/make_figures.py`, `scripts/reporting/proposal_numbers.py`)

- Figures in `report/figures/` (all drawn from the generated CSVs, no model rerun): `fig_tier.png` (balanced accuracy by negative tier, CIs by movie bootstrap), `fig_slices.png` (recall by gap, scene length and color similarity, balanced accuracy by detector shot scale),
  `fig_blackout.png` (change in balanced accuracy, pretrained and retrained, each mode against its moved-mask control, `_fb` models, Qwen only for person), `fig_errors.png` (blind-recheck categories, errors against controls with Wilson CIs), `fig_examples.png` (copy of the task 2 grid).
  The error figure uses the recheck, not the first-pass shares (CLAUDE.md: first-pass shares superseded). Cells read off the figure match `recheck/scores.md` (16/40 vs 2/23, 9/50 vs 4/26).
- In `fig_slices.png` the histogram baseline has recall 0.000 below color similarity 0.3 by construction: its cutoff on val is 0.414, so every pair under 0.3 is called different. Do not read that point as a finding about histograms.
- `results/proposal_numbers.md`: movie, scene and pair counts per split and tier, the final accuracy table (before and after fallbacks, paired differences against the VLM), retrieval point values, blackout drops, and the plan-change list. Generated, rerun the script after any result changes.
  Counts checked against the audit (318 movies 190/64/64, 164,678 main pairs, 183,305 shots, 27.5% vs 79.0% of test pairs with boxes on both shots).
- Not done: the proposal doc was not read or edited (no link in the repo, and the Claude Docs connector needs the doc id). The user has to paste the numbers into it, or give the link and say which placeholders exist.
- Final report `report/report.md` (2026-12-02, Obsidian markdown: YAML front matter, callout, mermaid, MathJax, `%%` comments hidden in reading view). About 4,100 words of body text plus 5 figures and 3 tables. `scripts/reporting/check_task12.py` passes; a planted number and a broken link were both caught.
  Claims were checked against every cell they cover, and six were corrected before the final version (fallback gain range, color recall above 0.7 includes CLIP 0.903, near-identical gain is larger for the histogram, wide+close is only marginally lowest for Qwen and the VLM, pretrained blackout range 0.037 to 0.126, MLP vs cosine stated per family).
  Open for the user: author list, bibliographic details of [9], [11], [12].

## Task 11: follow-ups (2026-12-02, `results/task11.md`, `scripts/pipelines/run_followups.sh`, `scripts/reporting/task11_report.py`)

- Story segments (`scripts/data/story_slices.py` -> `data/pair_slices_story.csv`, evaluate.py slices `story_same/diff`, `eval_slice_contrast.py --set story`): a shot gets a story id only if exactly
  one MovieNet story segment covers it (segments overlap and leave gaps). 292 of 318 movies, 9,298 of 16,634 test negatives known. Same-story neighbor negatives cost the learned models and the VLM
  0.051 to 0.072 balanced accuracy against different-story neighbors, cosine and histogram much less; holds inside shot-distance bins. Reading in `results/task11_readings.md`.
- CLIP full frame (`extract_features.py --model clip_full`: processor with `do_center_crop=False`, size 224x224, as DINO): +0.018 to +0.027 balanced accuracy for CLIP alone, +0.002 to +0.005 combined
  with DINO. The center crop explained more than half of the DINO-CLIP gap; earlier CLIP rows understate CLIP. Blackout on the full frame: the CLIP crop caveat of the audit is settled, CLIP now
  agrees with the other families (person minus moved mask AUC +0.027 plain, +0.023 `_fb`; keep advantage gone).
- Headline rule check (val AUC, ensemble): DINO+CLIP-full `_fb` 0.8341, Qwen `_fb` 0.8292, DINO+CLIP `_fb` 0.8285. The gap 0.0049 is inside the 0.005 tie band and the tie goes to the cheaper
  model, so by the rule DINO+CLIP-full `_fb` would become the headline. NOT switched: a model change is the user's decision (flagged 2026-12-02).
- All train shots (`build_retrieval_pool.py --split train --drop-dark`, same filter as pairs.csv -> `data/train_shots.csv`): 285,621 labeled non-dark shots in the 190 train movies, against 104,608
  shots in the train rows of pairs.csv (2.7x). Trainer flag `--pool-shots` builds the fresh-pair pool from that list (val/test unchanged); selfcheck check 5 verifies that the list holds every
  train-pair shot under the same scene.
- Learning curve (`learning_curve.py`, nested subsets of 48/95/190 train movies, 3 subset draws, 5 seeds each): each doubling +0.005 to +0.010 test AUC, the second as large as the first, so not
  flattened. First run printed zero-width CIs (rng re-created per resample, fixed, lesson in CLAUDE.md).
- Three keyframes (`features_kf0/`, `features_kf2/`, mean in `features_kf3/`): +0.008 cosine, +0.011 to +0.013 MLP balanced accuracy, the same for `_fb`. Bug caught before reading: the eval calls
  passed the reference glob unquoted, bash expanded it and the reference was seed 0 only (kf3 0.724 vs ensemble 0.727). Call sites quoted, `eval_variant` now rejects arguments without `=`, evals rerun.
  DINO+CLIP `_fb` kf3 val AUC 0.8408 (Qwen `_fb` 0.8292, img_1 only): would pass the headline rule, but the inputs differ; left to the user.
- Per-slice recall differences between two models are not comparable when their val cutoffs differ (kf3 moved DINO `_fb` toward recall, DINO+CLIP `_fb` toward specificity): use bal/AUC cells.
- Lower resolution (`features_lr50/`, `features_lr25/`, DINO and CLIP, box filter before the processor): 50% no change, 25% -0.004 to -0.006 balanced accuracy. The features use coarse layout and color.
- All train shots (`features_alltrain/`, train movies extracted, val/test symlinked to `features/`; `--pool-shots data/train_shots.csv`): test AUC +0.002 for DINO and DINO+CLIP `_fb` (CIs clear),
  balanced accuracy unchanged. Val AUC +0.0024 (DINO `_fb` 0.8166 to 0.8190) and +0.0026 (DINO+CLIP `_fb` 0.8285 to 0.8312). Rule fixed before the result (2026-12-03): run Qwen on all train shots
  if either val gain is at least 0.002 (about 4x seed noise). Both pass, so Qwen all-train is queued after the Qwen keyframes. New shots add less than new movies (+0.005 to +0.007 AUC per doubling).
- Qwen on three keyframes (`features_kf0/qwen`, `features_kf2/qwen`, 54 min each at 56.8 img/s): +0.014 plain, +0.011 `_fb` balanced accuracy, AUC +0.014, the same as DINO and DINO+CLIP.
  Like-for-like val AUC: Qwen `_fb` kf3 0.8432, DINO+CLIP `_fb` kf3 0.8408 (gap 0.0024, tie by the headline rule, tie-break to the cheaper DINO+CLIP). Not switched, the user decides.
- Qwen all-train first run (2026-12-03 04:37): OOM under the 50% cap at seed 1 (feature matrix 360,738 x 2048 = 2.95 GB plus the full train pair-feature matrix in `set_scale`). Fixed at the root:
  `PairMLP.set_scale` computes mean and std in chunks with float64 sums (max relative difference to the old values 2.6e-7 on the DINO train pairs, selfcheck 6). Seed 0 of the failed run was deleted
  and all 5 seeds rerun with the new code. Earlier runs are unaffected (same statistics to float32 rounding).
- Qwen on all train shots (rerun with chunked `set_scale`): test AUC +0.003 [+0.002, +0.004], balanced accuracy +0.001 [-0.002, +0.004]; val AUC 0.8292 to 0.8322; best epochs 73 to 100 against 32 to 58.

## Task 13: further analysis (2026-12-03, `results/further_<id>.md` + `.csv`, scripts `scripts/further_*.py`, GPU steps `scripts/pipelines/run_further_analysis.sh`)

All items were planned in advance in tasks.md (README section 6). Choices by val only, test numbers descriptive, 95% CIs from 1,000 test-movie
resamples (`further_common.movie_resamples`), many contrasts read without multiple-comparison correction. Readings in `results/further_<id>_readings.md`,
inserted into each markdown by its script. Shared helpers in `scripts/analysis/further_common.py` (model list, val cutoffs, paired compare).
- A1 (`further_a1.md`): LR on cosine + histogram (C by val AUC, val AUC 0.771 to 0.779) stays well below the MLPs: `_fb` minus LR +0.035 DINO, +0.041
  DINO+CLIP, +0.046 Qwen balanced accuracy (CIs clear), against the 4-similarity LR still +0.039 / +0.044. CLIP `_fb` ties its LR (+0.002 [-0.006, +0.011]).
  The learned gain is not a reweighting of similarity and color. Histogram adds to DINO cosine +0.028; standardized histogram weight about equal to the cosine weight.
- A2 (`further_a2.md`, `run_further_analysis.sh a2`, trainer flag `--channels`): product-only val AUC slightly below both halves for every model (DINO `_fb` 0.8086 vs
  0.8166, Qwen `_fb` 0.8233 vs 0.8292), test -0.001 to -0.007 balanced accuracy; |difference|-only clearly weaker (val 0.7750 to 0.8007, test -0.021 to -0.028).
  The MLP mostly reads per-dimension agreement (the terms of the cosine) with learned weights; the default (both) stays.
- A3 (`further_a3.md`): variance shares (unit-length features) movie / scene above chance / shot: DINO 0.073 / 0.170 / 0.579, CLIP 0.177 / 0.156 / 0.507,
  CLIP full 0.187 / 0.173 / 0.483, Qwen 0.163 / 0.188 / 0.487, place 0.089 / 0.207 / 0.539. The movie share is modest and does not predict the centering
  gain (Qwen high share, no gain); it follows the other-movie cost of centering (CLIP highest, DINO lowest).
- A4 (`further_a4.md`): CLIP cosine separates scenes worse than DINO at both tiers (AUC -0.036 neighbor, -0.034 far; d' 0.650 vs 0.831), the full frame halves
  the gap (-0.016, -0.013). Against other movies CLIP is better (+0.034, full frame +0.048, Qwen +0.048): CLIP and Qwen tell movies apart, DINO tells scenes apart.
- B1 (`further_b1.md`): no cross-movie scale problem: mean per-movie AUC minus pooled AUC -0.003 to +0.005 for all 13 scorers; a cross-fitted per-movie cutoff
  (oracle bound) changes balanced accuracy by -0.005 to +0.002. Per-movie balanced accuracy sd 0.033 to 0.046. Centering's gain shows inside movies.
- B2 (`further_b2.md`, per-movie values `further_b2_movies.csv`): only mean scene length replicates on val: rho with per-movie balanced accuracy -0.474 / -0.540
  (Qwen `_fb` test / val), -0.480 / -0.553 (DINO+CLIP `_fb`). Color diversity, saturation, dark shots, runtime, rating: nothing. No val/test movie is black and
  white (lowest mean saturation 0.257). Action harder, Drama easier for DINO+CLIP `_fb` on both splits, confounded with scene length (median 15.1 vs 11.5 shots).
- B3 (`further_b3.md`): inside color bins, a shared place tag raises the false-same rate on neighbor negatives by +0.152 to +0.235 for the DINO, CLIP, DINO+CLIP and Qwen MLPs
  (VLM +0.191, DINO cosine +0.077). A shared named character raises it by +0.269 to +0.300 for CLIP and the VLM +0.303, DINO +0.122 to +0.139; positives with
  different named people are missed more (VLM -0.314, CLIP -0.253 to -0.292, DINO -0.132 to -0.151 missed-same rate shared minus different). Cast covers
  0.301 of boxes; 0.63 to 0.69 of pairs unknown. Place tags: 25 test movies; positives always share the tag (scene-level label), so that part is vacuous.
- B4 (`further_b4.md`, `run_further_analysis.sh gray b4`, `extract_features.py --gray` -> `features_gray/{dino,clip_full}`, 10 min each): grayscale costs every scorer.
  Retrained on gray: DINO `_fb` -0.025, CLIP full `_fb` -0.018 balanced accuracy; cosine -0.014 / -0.022; color-trained models on gray -0.030 / -0.038.
  Recall below color similarity 0.3 rises only through a looser gray cutoff (false-same +0.054 DINO cosine); AUC inside that bin falls for every model but CLIP
  full cosine (a tie; -0.045 DINO `_fb` retrained). Color is part of the signal; grayscale does not rescue color-different positives. Color reference `_fb_t13` reproduces
  `_fb` (same best-epoch val AUC per seed up to seed noise, run records `results/task13/preds_*_fb_t13_*.json`).
- C1 (`further_c1.md`): VLM and Qwen `_fb` errors overlap 0.468 (phi 0.514), DINO+CLIP `_fb` 0.428, DINO `_fb` 0.410; shared errors mostly on positives.
  MLPs win on positives, the VLM on negatives. Combiner fitted on the 4,443 VLM val pairs: VLM + Qwen `_fb` + DINO+CLIP `_fb` 0.767 balanced accuracy, AUC 0.849,
  +0.020 [+0.016, +0.025] over DINO+CLIP `_fb` (val best); the two MLPs alone 0.763, the VLM adds +0.003 [+0.001, +0.005]. Not adopted as a headline (a model
  change is the user's decision, and it is a 3-model ensemble).
- C2 follow-up (`further_c2.md`): on the 12 human-check items where both annotators agree AGAINST the label (9 of them labeled same scene), all three models
  are right on only 2 of 12; where both agree with the label (54) the models are right on 0.889 to 0.926. The models side with the people against the label.
- D1 (`further_d1.md`, frame pass `further_d1_frames.py` -> `data/shot_stats/`, 72,585 val/test shots, 21 s): on pairs with people in both shots, background-only
  histogram 0.666 balanced accuracy, people-only 0.678, whole frame 0.694; brightness alone 0.609, contrast 0.577. Background color alone is far below the
  learned models (0.746 to 0.751), so the blackout "background signal" is more than background color. Inside color bins costume and lighting cues separate
  errors only weakly (false-same AUC at most 0.611, missed-same people-color AUC 0.369 to 0.421), and every cue correlates with the scores (rho up to 0.56).
- D2 (`further_d2.md`): blacking out people lowers the movie AUC (far vs other-movie negatives) more than the moved mask for CLIP full, Qwen, DINO+CLIP
  (person minus shift -0.016 to -0.026, all CIs below 0), while after retraining it lowers the in-movie scene AUC less (+0.013 to +0.026). People carry movie
  identity (the cast is constant over a movie), the rest of the frame carries the scene. DINO shows no movie-identity effect (CIs include 0).
- D3 (`further_d3.md`, done 2026-12-03, SegFormer-B2 ADE20K regions, DINO `_fb`, area-matched moved mask): after retraining no region type holds the
  scene signal. Structure, nature and objects each cost about what the same mask moved elsewhere costs (g minus shift AUC +0.005, -0.001, -0.001); people
  cost less (+0.010 [+0.006, +0.015] AUC, same sign as 8b boxes). Losses follow area (structure -0.035, person -0.021, nature and objects -0.009 balanced
  accuracy). Pretrained rows flip sign for people against 8b (mask shape), so the retrained rows are the test. Seg 2,495 s, 8 masked extractions about 590 s each, 9 models.
  Mask check (`region_check.md`, `check_regions.py`): person pixels inside detector boxes 0.940 (chance 0.697), inside MovieNet boxes 0.855 (chance 0.609);
  by eye 30 of 40 frames clean, 4 clear errors (one rater, Claude); black backdrops count as structure. Masks good enough to read D3.
  D3 for CLIP full and DINO+CLIP full, and for DINOv3 if it replaces DINO v1, are task 14 steps (user, 2026-12-03), not run.
- C3 and C4 were done in task 11 (CLIP full frame, learning curve), F1 not run (marked not decided).
- C1 ensemble reported as a row at the user's request (2026-12-03, `results/ensemble.md`, `further_c1.py --preds-dir results` -> `results/preds_ens_ens{2,3}.csv`,
  evaluate.py + eval_report.py, slices on MovieNet boxes as in `eval.md`): VLM + Qwen `_fb` + DINO+CLIP `_fb` 0.767 balanced accuracy (neighbor 0.737, far 0.796),
  AUC 0.849; two MLPs 0.763. The gain is on negatives: the ensemble's recall is below Qwen `_fb` in every gap and length bin (gap 1-2 0.770 against 0.802) and below
  similarity 0.3 (0.436 against 0.538), so it does not fix the color failure. A separate row, not the headline (its val AUC 0.8460 is in-sample).
  eval_report.py got `--models name=Label`, `--ref-label` and `--note` (old reports reproduce byte for byte).

## Qwen3-VL-4B zero-shot (2026-12-03, user request; rule written before any 4B result was read)

- Model `Qwen/Qwen3-VL-4B-Instruct` (rev ebb281ec, bf16, sdpa), same prompt, score and pairs as the 2B VLM (`data/vlm_subsample.csv`: 33,268 test + 4,000 val),
  `vlm_baseline.py --vram-frac 0.75` (the user allowed a raised cap if total VRAM stays well below 16 GB; 13.0 GB total measured). Scores `results/vlm4b_scores.csv`
  (the first 2,008 pairs ran with half the decoder offloaded to RAM under the 50% cap, the rest fully on the GPU; same weights and math).
- Decision rule, fixed now: the 4B counts as better than the 2B if its val AUC on the identical 4,000 val pairs is higher by more than 0.005 (the headline tie
  margin). Then the VLM follow-ups are rerun with the 4B (C1 overlap and ensembles, human-check items, color lure, cast and place-tag cues) as separate outputs;
  the 2B rows stay as they are. Test numbers are descriptive only.
- Result (`results/vlm4b.md`, `vlm4b_val.md`, `vlm4b_ensembles.md`): val AUC 4B minus 2B on the identical 4,000 pairs +0.020 [+0.013, +0.026], so by the rule the 4B
  is better. Test: 0.747 balanced accuracy, AUC 0.832 (2B 0.739, 0.816; +0.008 [+0.004, +0.012]). It ties the `_fb` MLPs (DINO+CLIP -0.001, Qwen +0.005, CIs include 0)
  and is the best single scorer by AUC. Verdict (d) holds against the 2B only. Gains are on negatives; recall on short-gap and color-different positives does not
  improve (sim < 0.3: 0.412). Ensemble with the 4B 0.771, AUC 0.855, +0.005 [+0.002, +0.008] over the 2B ensemble.
- Follow-ups as separate files (`further_c1_vlm4b`, `further_c2_vlm4b`, `further_b3_vlm4b`, `further_d1_vlm4b`, `false_same_color_vlm4b`, `human_check/scores_vlm4b`):
  4B and 2B errors overlap 0.624; shared characters lure the 4B less (+0.217 against +0.303); color, place-tag, costume and lighting patterns as for the 2B;
  human-check items 0.733 (2B 0.707), a tie. Code: `vlm_baseline.py --gpu-gib --vram-frac`, `make_baseline_preds.py --vlm-name --only-vlm`, `further_c1.py --vlm`,
  `--models` for B3, D1, C2 (default outputs reproduce exactly), `EXTRA_SPECS` in further_common, eval_report `--header` and optional `--eval-vs-vlm`.
- Speed: 8.66 pairs/s fully on the GPU (the offloaded start ran at 8.85, preprocessing bound), 9.8 GiB peak, 68 min for all pairs.

## Task 14: three keyframes for the headline, and DINOv3 (2026-12-03, user request; rules written before any result, `scripts/pipelines/run_dinov3_keyframes.sh`)

- Why: the MLPs on three keyframes (task 11: Qwen `_fb` 0.762, DINO+CLIP `_fb` 0.758) cannot be set against the VLM, which only ever saw img_1. Three
  keyframes for the headline scorers only; blackout, D3, slices, human check and retrieval stay on img_1 (task 11: the gain is the same +0.011 to
  +0.014 for every family and for plain and `_fb`, so within-setup contrasts should not change). Place features exist once per shot, no three-keyframe version.
- Three-keyframe scores: MLP and cosine = mean of the three keyframe features (task 11); CLIP full frame the same (new); histogram = mean of the three
  keyframe histograms per shot (`pair_hist.py --keyframes 0 1 2`); VLM 4B = mean of its scores on the three same-index keyframe pairs (img_k of both shots,
  both orders each; `vlm_baseline.py --keyframe`, `make_baseline_preds.py --vlm f0 f1 f2`); combiner refit on the 4B's 4,000 val pairs (`further_c1.py --suffix _kf3`).
  Same cutoff rule (max balanced accuracy on val). Slice definitions stay on img_1 (color similarity from `data/pair_hist.csv`). The VLM 2B is not rerun.
- Reading rule: the MLP against VLM statement on three keyframes is the paired test difference (descriptive, as for img_1); the headline model rule is unchanged
  (val AUC, tie within 0.005 to the simpler model). Nothing is chosen from test.
- DINOv3 ViT-B/16 (`facebook/dinov3-vitb16-pretrain-lvd1689m`, same size as DINO v1 ViT-B/16), img_1 only, as an extra family: DINOv3 counts as better than
  DINO v1 if the val AUC of DINOv3 `_fb` exceeds DINO `_fb` by more than 0.005 on the same pairs. If it is better, ask the user before any rerun of the
  analyses built on DINO v1 (blackout, D3, retrieval, poster). Cosine and DINOv3+CLIP `_fb` are reported alongside, descriptive.
- Result `dinov3` (2026-12-03, `results/task14/eval_dinov3_val.csv`, `eval_dinov3_{cos,fb,clip_fb}_test.csv`). Encoder check: `pooler_output` = normed CLS
  (token 0 of 1 CLS + 4 registers + 196 patches), verified against the transformers source and one frame. Full extraction 183,305 vectors, 768-d, mean random-pair cosine 0.124.
  Val rule: DINOv3 `_fb` val AUC 0.8395 against DINO `_fb` 0.8166 (+0.0229, threshold 0.005): **DINOv3 is better under the rule.** Per the rule, ask the user
  before any rerun built on DINO v1. Val, descriptive: cosine 0.7599 vs 0.7347, DINOv3+CLIP `_fb` 0.8463 vs DINO+CLIP `_fb` 0.8285 (also above Qwen `_fb` 0.8292
  and VLM 4B 0.8263, `eval_after_val.csv`, `eval_vlm4b_val.csv`).
  Test, paired v3 minus v1 (balanced accuracy / AUC, CI by movie): cosine 0.6954 / 0.7587, +0.0223 [+0.0172, +0.0270] / +0.0257; `_fb` 0.7626 / 0.8400,
  +0.0261 [+0.0207, +0.0313] / +0.0251; DINOv3+CLIP `_fb` 0.7668 / 0.8450, +0.0206 [+0.0157, +0.0254] / +0.0192. The gain holds on neighbor and far negatives
  for all three (`_fb` neighbor +0.0235, far +0.0286). A newer self-supervised encoder of the same size helps by about 0.02 to 0.03 everywhere.
- User decision 2026-12-03 (after the val rule): full step 3, redo everything DINO v1 went through with DINOv3 in place of DINO v1 and DINOv3+CLIP in place
  of DINO+CLIP, settings frozen (no new grid, no new fallback screening). Runner `scripts/pipelines/run_dinov3_rerun.sh` (new file, so `run_dinov3_keyframes.sh` is never edited mid-run).
- Step 3 blackout (2026-12-04, `results/task14/v3/blackout_v3.md` + `.csv`, tag `t8v3`, 7 modes in one run, `blackout_report.py` LABEL got the DINOv3 names).
  Sanity: pretrained AUC change on the 1,049 untouched pairs 0.0000. Main 8b contrast, retrained, person minus person_shift AUC: DINOv3 plain +0.011 [+0.007, +0.016],
  `_fb` +0.008 [+0.004, +0.012], DINOv3+CLIP plain +0.012 [+0.007, +0.016], `_fb` +0.007 [+0.003, +0.012] (DINO v1: +0.025, +0.022, +0.021, +0.018). Same sign, CIs
  above zero, about half the size. Pretrained person minus person_shift: -0.009 to -0.002 (v1 DINO +0.010, +0.013). Retrained keep minus keep_shift +0.002 to +0.004,
  CIs touching zero (v1 DINO +0.004). Reading: "people regions carry less same-scene signal than an equal area elsewhere" still holds for a retrained DINOv3, but
  smaller; with DINOv3 the people region is closer to an average region. Report and poster must say so when the DINO numbers are swapped.
- Step 3 retrieval (2026-12-04, `results/task14/v3/retrieval_v3.md` + `.csv`, `retrieval.py --dino dinov3 --models-dir results/task14/v3/task9 results/task9`, run on CPU).
  Same 6,400 anchors as task 9 (random, temporal, CLIP and Qwen rows identical to `results/retrieval.md`). mAP / hit@1: DINOv3+CLIP `_fb` 0.371 / 0.760 (DINO+CLIP 0.338 / 0.748),
  DINOv3 `_fb` 0.363 / 0.761 (DINO 0.319 / 0.740), cosine DINOv3 0.318 / 0.754 (DINO 0.275 / 0.734). Qwen `_fb` minus DINOv3+CLIP `_fb` mAP -0.060 [-0.067, -0.053].
  Paired v3 minus v1 per anchor not computed yet (reports phase).
- Step 3 evals (2026-12-04, `scripts/pipelines/run_dinov3_rerun.sh evals` -> `results/task14/v3/eval/eval_*.csv`, 30 tables; the evaluate.py call reproduces `eval_after_test.csv` byte for byte on
  the DINO v1 files). Test, balanced accuracy against the VLM 2B (paired, CI by movie):
  plain DINOv3 +0.011 [+0.004, +0.017] (DINO v1 tie), DINOv3+CLIP +0.013 [+0.007, +0.020]; `_fb` DINOv3 0.7626, +0.024 [+0.017, +0.030] (DINO v1 -0.002, tie),
  DINOv3+CLIP 0.7668, +0.028 [+0.021, +0.034] (DINO+CLIP +0.007), Qwen +0.013 [+0.007, +0.019] (unchanged); `_fbc` DINOv3+CLIP 0.7693, +0.030 [+0.024, +0.037].
  **Verdict changes**: with DINOv3 even the plain MLP beats the zero-shot VLM 2B, and the best learned model is DINOv3+CLIP, not Qwen (val AUC 0.8463 vs 0.8292).
  Plain -> `_fb`: DINOv3 +0.013 [+0.010, +0.016], DINOv3+CLIP +0.015 [+0.011, +0.018] (DINO v1 about +0.010). `_fbc` minus `_fb`: all +0.003 / +0.003 (bal CIs cross 0,
  AUC +0.003 [+0.001, +0.006] / +0.003 [+0.000, +0.005]), far +0.007 / +0.005, other_movie -0.037 / -0.044: the centering pattern is unchanged.
  **Place audit changes**: DINOv3 trained on the same 60 place movies beats place features, plain +0.021 [+0.011, +0.032], `_fb` +0.032 [+0.020, +0.043] balanced accuracy
  (DINO v1: -0.002 and +0.012, ties). Place features no longer tie the generic encoder at equal data.
  Task 11 with DINOv3 (detector-box slices): three keyframes +0.008 (cosine) to +0.014 balanced accuracy, AUC +0.011 to +0.012 for every DINOv3 scorer (DINO v1 +0.008 to +0.014,
  same); 50% resolution no change, 25% AUC -0.003 (`_fb`, DINOv3+CLIP `_fb`); all train shots AUC +0.002 / +0.003, balanced accuracy +0.000 / +0.003 (same as v1);
  DINOv3+CLIP full frame minus crop: AUC +0.003 plain, +0.002 `_fb`, balanced accuracy inside the noise (the full-frame CLIP gain of task 11 mostly vanishes once DINOv3 is in the pair).
- Step 3 task 13 (2026-12-04, `results/task14/v3/task13/further_*.md`, 13 tables). Method: `scripts/pipelines/v3_shadow.py` builds a symlink root (`results/task14/v3/root`) in which every DINO v1
  input is the DINOv3 file under the v1 name and every v1 DINO file that was not redone is absent; the further_* scripts run unchanged with `--root` on it. In these tables
  `dino` = DINOv3 and `dino_clip` = DINOv3+CLIP. Self-check in the builder: no link to a v1 DINO file, no link to a file a script writes (A1 `preds_lr_*`).
  First readings (cells from the generated tables): A1 DINOv3 `_fb` vs LR on cosine + histogram +0.047 [+0.040, +0.055], DINOv3+CLIP `_fb` +0.051 (v1 +0.035 to +0.046,
  same reading). C1 with the 4B (`further_c1_vlm4b.md`, ensemble preds in `results/task14/v3/ens/`): val AUC 4B + Qwen `_fb` + DINOv3+CLIP `_fb` 0.8551; test balanced accuracy 0.781,
  +0.014 [+0.010, +0.017] over DINOv3+CLIP `_fb` (now the val-best single model), +0.034 over the 4B (v1 ens3: 0.771). Remaining readings of A2 to D2 and the color lure: reports phase.
- Step 3 D3 for DINOv3 (2026-12-04, `results/task14/further_d3_dinov3_fb_d3.md`, `run_dinov3_keyframes.sh d3v3 d3v3_train`; all 8 region extractions pass check). Retrained, all test pairs,
  region minus moved mask (balanced accuracy / AUC): structure -0.010 [-0.015, -0.005] / -0.010 [-0.014, -0.007] (DINO v1 +0.003 / +0.005), person -0.004 [-0.009, +0.000] / -0.005
  [-0.009, -0.002] (v1 +0.008 / +0.010), nature -0.001 / -0.002, objects -0.003 / -0.001 (v1 about 0). **D3 reading changes for DINOv3**: removing structure (walls, floors,
  buildings) costs a retrained DINOv3 more than removing an equal area elsewhere, so structure holds more same-scene signal than an average region; the people advantage of
  DINO v1 is gone (pixel masks; the box-based 8b contrast for DINOv3 is still +0.008 AUC, `blackout_v3.md`). Pretrained: structure minus shift -0.009 (v1 +0.021), person -0.028 (v1 -0.018).
  Absolute retrained losses follow area as before: structure -0.041, person -0.026, nature -0.008, objects -0.006.
- D3 for CLIP full frame (2026-12-04, `results/task14/further_d3_clip_full_fb_d3.md`, no DINO, so this is the planned D3-families row). Retrained, all pairs, region minus moved mask
  (balanced accuracy / AUC): person +0.017 [+0.012, +0.023] / +0.019 [+0.014, +0.024], structure -0.000 / +0.002, nature -0.001 / +0.000, objects +0.003 / +0.001. CLIP full frame
  behaves like DINO v1 (people less informative than an equal area elsewhere, about twice the DINO v1 size), not like DINOv3.
- D3 for DINOv3+CLIP full `_fb` (2026-12-04, `results/task14/v3/d3/further_d3_dinov3_clip_full_fb_d3.md`, replaces the planned DINO+CLIP full row). Retrained, all pairs,
  region minus moved mask (balanced accuracy / AUC): structure -0.006 [-0.010, -0.001] / -0.009 [-0.012, -0.005], person -0.001 [-0.005, +0.003] / -0.002, nature -0.002 / -0.002,
  objects +0.001 / +0.000. Same as DINOv3 alone: structure above an average region, people no longer below it. D3 across families: DINO v1 and CLIP full show the people effect
  (+0.008, +0.017 balanced accuracy), DINOv3 and DINOv3+CLIP show a structure effect (-0.010, -0.006) and no people effect.
- Retrieval DINOv3 minus DINO v1, paired per anchor (2026-12-04, `scripts/evaluation/retrieval_compare.py` -> `results/task14/v3/retrieval_v3_vs_v1.md`; control row CLIP `_fb` minus itself = 0):
  mAP cosine +0.043 [+0.038, +0.050], `_fb` +0.045 [+0.039, +0.050], DINOv3+CLIP `_fb` +0.033 [+0.029, +0.037]; hit@1 +0.020, +0.021, +0.012 (all CIs above 0).
- User decisions 2026-12-04: (1) headline model = DINOv3+CLIP `_fb` (val AUC rule: 0.8463 vs Qwen `_fb` 0.8292 and DINOv3 `_fb` 0.8395; replaces the Qwen / DINO+CLIP tie);
  (2) poster hero chart = all scorers on three keyframes (after vlm2 and kf3eval), with the one-keyframe (img_1) result as bullet points. The report keeps img_1 as the
  controlled main table unless told otherwise.
- User decision 2026-12-04: poster becomes LANDSCAPE, 36 x 24 in (was 24 x 36 portrait). `build_poster.py` page size, grid (columns), figure widths and the one-page check
  change with it; `poster/README.md` and the speaker notes follow.
- Result kf3eval (2026-12-04; DINOv3 rows `results/task14/v3/eval/eval_kf3_{test,val}.csv`, pre-registered DINO v1 rows `results/task14/eval_kf3_{test,val}.csv`). Three keyframes
  for every headline scorer, test balanced accuracy / AUC: VLM 4B 0.7563 / 0.8404, DINOv3+CLIP `_fb` 0.7789 / 0.8563, DINOv3 `_fb` 0.7714 / 0.8506, Qwen `_fb` 0.7625 / 0.8414,
  CLIP full `_fb` 0.7365, DINOv3 cosine 0.7031, histogram 0.6880, ensemble (4B + Qwen + DINOv3+CLIP, refit on three keyframes) 0.7906 / 0.8695.
  Paired against the 4B on three keyframes: DINOv3+CLIP `_fb` +0.023 [+0.017, +0.029] (AUC +0.016), DINOv3 `_fb` +0.015 [+0.010, +0.021], Qwen `_fb` +0.006 [+0.000, +0.013]
  (AUC +0.001, tie), ensemble +0.034. With DINO v1 (pre-registered table): DINO+CLIP `_fb` +0.002 [-0.005, +0.009] (tie), DINO `_fb` -0.007 [-0.013, -0.000].
  **Verdict on three keyframes**: with DINOv3 the learned MLP beats the VLM 4B even when both see the same three frames; with DINO v1 it only tied.
  One against three keyframes (img_1 vs mean of three): VLM 4B +0.010 [+0.007, +0.012], histogram +0.008, CLIP full `_fb` +0.015, ensemble +0.010; MLPs +0.009 to +0.014 (task 11
  and `eval_kf3_dinov3*`). Val (descriptive, three keyframes): DINOv3+CLIP `_fb` AUC 0.8569 highest single model, consistent with the headline choice.
- Task 13 on DINOv3, remaining readings (2026-12-04, `results/task14/v3/task13/further_*.md`, cells quoted in `report/report.md` 5.1 to 5.4). A2: with only the product channel
  MLP DINOv3 `_fb` loses 0.009 balanced accuracy, only the difference 0.025 (product carries most, as v1). B1: per-movie AUC within -0.003 to +0.005 of pooled, no scale problem.
  B2: only scene length predicts hard movies (rho -0.434 test, -0.475 val, DINOv3+CLIP `_fb`); people share replicates (+0.326 / +0.351). B3: shared character on neighbor
  negatives raises false "same" for the VLM +0.303 and CLIP `_fb` +0.269, DINOv3 `_fb` +0.117; shared place_tag DINOv3 `_fb` +0.231, VLM +0.191. B4: grayscale costs a
  retrained DINOv3 `_fb` 0.016 (DINO v1 0.025). C1: both wrong on 0.424 of the pairs either gets wrong (4B and DINOv3+CLIP `_fb`). C2: DINOv3+CLIP `_fb` right on 50/54 items both
  annotators got right, agrees with the label on 1/12 where both contradict it. D2: people lower movie AUC more than the moved mask for CLIP, Qwen and DINOv3+CLIP (-0.010 to
  -0.026), not for DINOv3 alone. Color lure: DINOv3 scores track color less than DINO (rho 0.279 to 0.339 against 0.333 to 0.410); the histogram rejects 0.439 to 0.531 of each
  model's neighbor false-same errors.
- Write-up done (2026-12-04). Tables: `results/task14/v3/task14.md` (`scripts/reporting/task14_report.py`, 16 sections with readings in `task14_readings.md`), `eval_{before,after}_v3.md`,
  `eval_det_slices_v3.md`, story eval and learning curve (all regenerated by `run_dinov3_rerun.sh reports`). Report `report/report.md` rewritten on DINOv3 (Table 2 img_1 with DINO v1
  reference rows, Table 3 three keyframes, Table 4 retrieval); figures `make_figures.py --dino dinov3`. Poster rebuilt landscape (three columns, hero = all scorers on three
  keyframes, img_1 results as bullets, blackout and failure figures on DINOv3, limitations moved into column 1, 529 words, page exactly 24.00 in tall) and speaker notes rewritten.
  Checks: `check_task12.py` passes on the report, the speaker notes and the visible poster text; 62 poster and notes claims matched cell by cell to their CSVs; `check_task13.py`
  passes after task 14 got its own `## 14.` heading in tasks.md (as a `###` inside task 13 its log-only numbers, e.g. per-seed val AUCs, failed the task 13 check).
  Open for the user: `proposal_numbers.py` and the proposal doc still carry DINO v1 numbers; verify reference [15] (DINOv3, arXiv:2508.10104) before submission.

## Qwen3-VL-Embedding-8B pilot (2026-12-04, user request; `scripts/features/qwen8b_pilot.py`, table `results/qwen8b_pilot/compare.md`)

- Does not fit in bf16: weights 15.17 GiB (language-model linears 12.94, token embeddings 1.16, vision 1.07), card 15.92 GiB, desktop 0.89 GiB.
- Published quantized uploads checked (Hugging Face, about 50 repos): compressed-tensors FP8, W8A16 and W8A8 expand to bf16 on the first forward in transformers
  on ROCm (the FP8 kernel path exists only for CUDA SM89+, XPU and MPS), so they save no VRAM here; 4-bit and NVFP4 lose more than needed; MLX, OpenVINO and
  bitsandbytes are out. GGUF Q8_0 + f16 mmproj through llama.cpp is the only usable upload: `scripts/features/install_llamacpp.sh` (Vulkan backend, not HIP, which
  would link the system ROCm suspected in the freeze), client `qwen8b_pilot.py gguf`. Run 2026-12-04, see the GGUF bullet below.
- Own int8 version (W8A16): the 252 language-model linears in int8, symmetric absmax, one fp32 scale per group of input columns, round to nearest; forward
  dequantizes in fp32 and rounds once to bf16, activations stay bf16. Vision encoder and norms bf16 on the GPU; the token-embedding table stays in RAM (a row lookup,
  no layer runs off the GPU).
- Pilot set: 256 main val pairs (128 same, 128 different, seed 0), 510 frames. Reference: exact bf16 8B with 6 GiB of weights on the GPU and the rest streamed from
  RAM (`extract_features.py --gpu-gib`; it had never worked for Qwen, accelerate refused the embedder's `.to(cuda)`, fixed), 10.97 img/s at batch 32.
- Against the bf16 reference (batch 32), cosine mean / p1 / min: per-row scales 0.99575 / 0.99273 / 0.98728, group 128 0.99798 / 0.99579 / 0.99385, group 64
  0.99842 / 0.99748 / 0.99688, group 32 0.99872 / 0.99767 / 0.99725. bf16 noise floor (same model at batch 8) 0.99919 / 0.99731 / 0.99652. Pair-cosine max abs
  difference: group 32 0.0138, noise floor 0.0157. Pair AUC 0.8300 to 0.8322 in every row (no difference at 256 pairs).
- Chosen: group 32. Its tails sit inside the bf16 batch noise; only the mean is slightly off (1 - cos 0.00128 against 0.00081). GPTQ not tried (no room left
  above the noise floor); group 16 would need 1.6 GiB of fp32 scales.
- Speed and memory, group 32: 19.52 img/s at batch 32 (2B 52.6, so 0.371 of its speed), torch peak 10.12 GiB, reserved 11.08 under the 0.7 cap, card total
  12.1 GiB. Projected main extraction (183,305 frames): 2.61 h. Full run not started (needs the user's go).
- GGUF Q8_0 (2026-12-04, `gorse-io/Qwen3-VL-Embedding-8B-GGUF`, Q8_0 + f16 mmproj, llama.cpp b12457 Vulkan on the RX 9070 XT, `--pooling last`, same 510 frames and
  prompt): cosine to bf16 mean / p1 / min 0.99553 / 0.99018 / 0.98934, pair-cosine Spearman 0.9989, max abs difference 0.0257, pair AUC 0.8290, 8.94 img/s including
  HTTP and base64 (one client, 4 server slots), card total 12.0 GB. About the per-row int8 level, below own int8 group 32 (0.99872). Image grids match the transformers
  processor exactly (prompt lengths 166 x 265, 134 x 136, 126 x 80 frames in both), so the gap is weights and kernels (Q8_0 also rounds the token embeddings; f16 vision,
  Vulkan matmuls), not resizing. Image markers: mtmd adds them itself, adding them in the prompt (`--wrap-vision`) gives 0.97886. Build note: tag b12457 fails on the
  embedded chat UI (it downloads the newest UI bundle), so the script builds with `-DLLAMA_USE_PREBUILT_UI=OFF`; headers came from `pacman -S vulkan-headers spirv-headers`.
- Verdict: own int8 group 32 is closer to bf16 and 2.2 times faster than GGUF Q8_0 here, and runs in the same transformers pipeline as the 2B; use it for a full run.

## Qwen3-VL-Embedding-8B full run (2026-12-04, user's go; `scripts/pipelines/run_qwen8b.sh`, tables `results/qwen8b/qwen8b.md`)

- Extraction: own int8 weights, group 32 (`extract_features.py --int8-group 32 --splits <split>`, batch 32, 0.7 cap), 4096-d raw last-token states in
  `features/qwen8b/` (normalized at use time like the 2B). Train 108,188 frames in 5,420 s, val 37,687 in 1,871 s, test 37,430 in 1,887 s, 20 img/s steady;
  relative weight error mean 0.00554, max 0.00736. Card total 13.5 GB during extraction (pilot 12.1 GiB), nothing else on the GPU. All 318 movies, every value finite.
- MLPs at the frozen settings, 5 seeds, test never scored before the rule (`--eval-splits train val --save-model`): plain picks epoch 1 for every seed (per-seed val
  AUC 0.8324 to 0.8341), so the frozen lr overfits these features at once; `_fb` picks epochs 15 to 46 (0.8381 to 0.8390). Test predictions come from the saved
  val-chosen weights (`--score-saved`), no retraining.
- Rule (fixed in tasks.md before any 8B result): PASS, 8B `_fb` val AUC 0.8440 against 2B `_fb` 0.8292 + 0.005 (difference +0.0148); plain 8B 0.8353 against 0.8117.
- Test (64 movies, 33,268 main pairs): 8B `_fb` 0.762 / 0.842 (balanced accuracy / AUC), 2B `_fb` 0.751 / 0.828; paired 8B `_fb` minus 2B `_fb` +0.011 [+0.006, +0.015]
  (AUC +0.015 [+0.011, +0.018]), neighbor +0.005 [-0.000, +0.011] (AUC +0.011), far +0.016 [+0.011, +0.021]. Plain 8B 0.754 ties the 2B `_fb` (+0.003 [-0.001, +0.007]).
  Cosine without training: 8B 0.704 / 0.772 against 2B 0.670 / 0.728, so the features themselves are better, not only the MLP on top.
- Against the headline: DINOv3+CLIP `_fb` 0.767 / 0.845 on the same pairs; VLM 2B 0.739 / 0.816. The evaluation used the 2B `_fb` as reference, so the 8B has no paired
  CI against these yet (task 15).
- User decision 2026-12-04: the headline becomes two models, DINOv3+CLIP `_fb` and Qwen3-VL-Embedding-8B `_fb` (val AUC 0.8463 and 0.8440, inside the 0.005 tie margin;
  the old rule would give the tie to the simpler DINOv3+CLIP). Task 15 holds the follow-through: test evaluation with the 8B as reference, three keyframes for the 8B
  (task 14 item 4 scope "if it wins"), and the report, poster, notes and README rewritten on two headline models. Until then the report and poster still name one model.

## Task 15: two headline models (2026-12-05; `scripts/pipelines/run_qwen8b.sh refeval`, `scripts/pipelines/run_qwen8b_keyframes.sh`, tables at the end of `results/qwen8b/qwen8b.md`)

- 8B as reference (test, img_1, model minus 8B `_fb`, balanced accuracy / AUC): VLM 2B -0.023 [-0.029, -0.017] / -0.027 [-0.031, -0.022], VLM 4B -0.015 [-0.022, -0.009] /
  -0.011 [-0.015, -0.006], DINOv3+CLIP `_fb` +0.005 [-0.000, +0.010] / +0.003 [-0.001, +0.006] (tie; neighbor +0.006 [+0.001, +0.013]), DINOv3 `_fb` +0.001 [-0.005, +0.006].
- Three keyframes for the 8B: `img_0` and `img_2` extracted as `img_1` (own int8 g32, 0.7 cap, 12.9 GB card total, 20 images/s), `_fb` on the mean of three (5 seeds, best val AUC 0.850
  each). Test 0.775 / 0.855, +0.013 [+0.010, +0.015] over its img_1 (inside the +0.008 to +0.015 of the other scorers); minus VLM 4B +0.019 [+0.013, +0.025] / +0.014 [+0.009, +0.018];
  DINOv3+CLIP `_fb` minus 8B +0.004 [+0.000, +0.008] (unrounded lower bound 0.0002, under the 0.005 margin) / AUC +0.002 [-0.001, +0.005]: a tie on three keyframes too.
- Ensemble (user decision 2026-12-05): the reported ensemble swaps the 2B for the 8B (VLM 4B + Qwen 8B `_fb` + DINOv3+CLIP `_fb`, logistic regression on the VLM 4B's val pairs,
  `further_c1.py` unchanged on the symlink root `results/qwen8b/root`, where `qwen_fb` = 8B and `dino*` = DINOv3). Test img_1 0.783 / 0.862, three keyframes 0.793 / 0.872, +0.036 over
  the VLM 4B in both; over the 2B ensemble +0.002 (AUC CI clear of zero, balanced accuracy only on img_1). Error overlap with the 4B: 8B 0.449, DINOv3+CLIP 0.424.
- Write-up on two headline models: report (abstract, method, Tables 2 and 3, ensemble, findings, limitations, reproducibility, ref [9]), poster (hero chart with the 8B and the 8B
  ensemble, results bullets, Qwen 2B labels on the panels that still use it), speaker notes, README. Report Figure 2 adds the 8B (`make_figures.py --qwen8b`).
- Not run with the 8B (stated in the report): slices, blackouts, retrieval, task 13 analyses, human check. Those keep the 2B.

## Write-up without DINO v1 (2026-12-05, user request)

- Report, poster and speaker notes no longer show DINO v1 rows or DINOv3-versus-DINO comparisons. Kept on purpose, as method disclosure: the MLP settings and the fallbacks were
  tuned on validation with the starting DINO ViT-B/16 features (grid 0.8022 to 0.8031, fallback 0.8031 to 0.8132), and DINOv3 replaced it by the pre-set rule (0.840 against 0.817).
  DINO v1 results stay in `results/` (eval_*.md, task 13 files) for the record.
- Human check with DINOv3+CLIP `_fb` (from `results/task14/v3/task13/further_c2.md`, groups of the 75 items both annotators answered): 50/54 + 1/12 + 5/9 = 56/75 = 0.747 (DINO+CLIP v1 had the same 0.747).
- The retrieval failure reviews (task 9, 40 items; G2, 80 items) used the first retrieval run (DINO+CLIP v1); the report calls it "our first retrieval run".
- F1 boundary AP dropped (user, 2026-12-05).

## G2: blind retrieval review with controls (2026-12-05)

- The user labeled the 80-item sheet (`results/retrieval_review/labels.csv`, all answered), scored by `score_retrieval_review.py` -> `results/retrieval_review/scores.md`.
  Share answered same (unsure = not same): failure 0.575 [0.422, 0.715] (23/40), hit 0.950 [0.764, 0.991] (19/20), far 0.050 [0.009, 0.236] (1/20). Unsure: failure 0.225, far 0.100, hit 0.050.
- The controls validate the rater (true hits confirmed, random far shots rejected), so the failure share is not leniency. Corrected share of wrong top-1 shots a person
  calls the same scene: s = 0.583 [0.389, 0.778] (unsure dropped: 0.727 [0.548, 0.884]). Adjacent-scene failures 6/7 same, 2+ scenes away 17/33.
- Person-judged hit@1 of the model that made the sheet (DINO+CLIP v1 `_fb`, label hit@1 0.748): corrected 0.895 [0.846, 0.944], uncontrolled 0.893. The earlier uncontrolled
  estimate (about 0.87 from the task 9 review) holds up. The report quotes the shares and s only (no v1 hit@1), "our first retrieval run".

## Task 16: the 8B through everything the 2B went through (2026-12-05 to 2026-12-06; `scripts/pipelines/run_qwen8b_analyses.sh`, `run_qwen8b_analyses_gpu.sh`, `run_qwen8b_reports.sh`)

- Same frozen settings as the 2B runs, nothing tuned or chosen on test. Outputs in `results/qwen8b/` (`slices_8b.md`, `blackout_8b.md`, `eval_det_slices_8b.md`, `false_same_color_8b.md`, `human_check_8b.md`),
  `results/qwen8b/t16/` (centering, channels, learning curve, story, retrieval, all-train tables and readings) and `results/qwen8b/task13/` (A1, A3, A4, B1, B2, B3, C2, D1, D2). Task 13 reruns use symlink roots (`root13`, `rootd2`).
- VRAM: extraction at `--vram-frac 0.7`, 13.2 to 13.4 GB total; the all-train pilot at `--vram-frac 0.8` peaked at 9.2 GiB total (inside the owner's cap, no OOM).
- Findings (tables hold every number): the 8B fails where the other headline models fail; centering helps far negatives (+0.009) and costs other-movie accuracy (-0.033); the product channel carries it; learning curve +0.0065 and +0.0079 AUC per doubling;
  fresh pairs from all train shots +0.0029 AUC (+0.0024 balanced accuracy, lower bound 0.0002); less movie identity than the 2B (movie share 0.113 against 0.163; movie AUC `_fb` 0.660 against 0.694), carried by the people (D2 -0.013 [-0.024, -0.002]);
  person blackout after retraining: people cost less than the moved mask (AUC +0.009 [+0.004, +0.015] `_fb`), pretrained the other way (-0.009 [-0.015, -0.004]); retrieval mAP 0.351 / hit@1 0.731, above the 2B, below DINOv3+CLIP (-0.020, -0.030).
- Bookkeeping: `eval_blackout.py --tol 0.5` (Qwen bf16 batch noise), 8B blackout covers `person` and `person_shift` only (as for the 2B); the `qwen8b` archive group was re-uploaded by `pack_preds.sh`.
- Write-up (user, 2026-12-06): report and poster carry the 2B and the 8B side by side where they fit (report Sections 4.2 to 5.5, Table 4, Figures 3 and 4; poster blackout chart and failure curves). Poster page was full, so the
  human-check chart shows the 8B only (the 2B scored 0.760, the 8B 0.720 on the same 75 items). The blind rating of the 8B errors (`results/error_analysis_8b/recheck/sheet_recheck.html`) was done by the user later the same day: see below.
- 8B blind recheck (`score_recheck.py --model qwen8b_fb`, `--categories` is now optional because the 8B errors had no first by-eye pass; `results/error_analysis_8b/recheck/scores.md`, `derived_categories.csv`): scene answer contradicts the label on 23/42 answered errors against 2/24 controls (p < 0.001; the 2B had 16/40 against 2/23), missed same 15/23, false same 8/19; no-place 5/50 against 2/26; scene follows place 51/65; place matches label 40/69 (2B 47/63); categories true miss 19, unrelated in scene 17, returning place 7, close-up 5, label doubt 2 (2B 27, 10, 2, 9, 2). One rater, about 25 errors per type: tendencies. Report 5.4 carries it as text; Figure 5 stays on the 2B.
- Report additions (user, 2026-12-06): A3, A4 and D1 (8B, with DINOv3, 2B, CLIP comparisons from the same tables) in Sections 5.2 and 5.3; Section 4.2 now says the 8B cosine (0.704 [0.695, 0.712]) is above the histogram and the DINOv3 cosine. Poster has no room for them.
