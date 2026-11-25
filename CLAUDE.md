# CLAUDE.md

Project: CS670 course project (UMass Amherst), owner Khang. Same-scene detection on MovieNet keyframes.
Work through `tasks.md` top to bottom. Tick items as they finish and note results under each item.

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

Annotation JSON keys: `imdb_id`, `cast`, `scene`, `story`, `cinematic_style`.

- `scene`: list of `{id, shot: [start, end), frame: [f0, f1], place_tag, action_tag}`. The shot range is half-open and
  0-based, ranges are contiguous, and each labeled shot is in exactly one scene (the last shot of tt0047396 has no scene). `place_tag` and `action_tag` were null in the
  sample movie.
- `cast`: list of `{id, shot_idx, img_idx, body: {bbox: [x1,y1,x2,y2]}, pid, ...}`. Boxes are in 992x720 coordinates:
  rescale to the keyframe size (scale by keyframe height / 720). `shot_idx` max is 792 for tt0047396 while `scene.shot` covers 0..791,
  and the place features have 793 keys ('0000' to '0792'). So the movie has 793 shots, `shot_idx` is probably 0-based like
  the frames, and the last shot has no scene label. Verify against the frames before using, and skip shots outside
  every scene range. One annotated keyframe per shot, not always `img_1`.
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
  concatenation. Tune on validation movies only. Never tune on test.
- Extra baselines from the instructor: (1) zero-shot VLM, Qwen3-VL-2B-Instruct shown both frames and asked whether they come
  from the same scene (score = logit yes minus logit no, both frame orders, fixed test subsample); (2) Qwen3-VL-Embedding-2B
  features (2048-d) as another frozen feature family, if it runs. Skip either and say why if the GPU cannot run it.
- Cache features per movie so training never re-reads frames. Do a small pilot (10 movies) before full runs.
- Optional third family: the provided place features (2048-d), same pair MLP and cosine rule, as a check on whether features built for places beat generic ones. Report movie coverage if the zip is incomplete.
- Baselines: random, thresholded cosine similarity (DINO, CLIP, cutoff tuned on val), color histogram with the same
  rule, learned MLP on DINO, CLIP, concat.
- Report: balanced accuracy and ROC-AUC, bootstrap CIs by resampling movies, 5 seeds (the proposal says 3, the user chose 5), paired differences on identical
  pairs. Always give the breakdown, not just the overall number.
- Flag near-identical different-scene pairs with a feature that is not under test (color histograms). The cutoff is a
  sweep (0.60 to 0.95, step 0.05, columns `ni_<cutoff>` in `data/pair_hist.csv`), not one tuned number. Report with and
  without them at every cutoff, and never pick a cutoff by looking at test accuracy.
- Shot scale: use the share of the frame covered by the largest person box (large share means close-up). The official
  labels barely overlap with scene labels.
- Person blackout ablation: run an off-the-shelf person detector on `img_1` of every shot, use MovieNet boxes as a
  check. Add a control that blacks out a random region of the same size.

## Layout of what you create

```
scripts/        code (count_annotations.py, build_pairs.py already exist)
data/           pairs.csv, audit tables, flags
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