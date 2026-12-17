# Same-scene detection on MovieNet keyframes

Given two shots from one movie, can a model tell whether they belong to the same scene? We freeze a vision encoder, feed the pair through a small MLP,
and then spend most of the project asking where and why it breaks. CS670 course project, UMass Amherst.

<p align="center">
  <img src="poster/figures/p3_results.png" alt="Balanced accuracy of every scorer on three keyframes per shot" width="640">
</p>

*Test movies, three keyframes per shot, balanced accuracy with 95% bootstrap CIs (resampling movies) and ROC-AUC on the right. Chance is 0.50.*

## The result in four lines

- A 256-unit MLP on frozen **DINOv3 + CLIP** features reaches **0.767 balanced accuracy / 0.845 AUC** on the middle keyframe of 64 unseen test movies (33,268 pairs). A zero-shot Qwen3-VL-2B reaches 0.739 / 0.816, a color histogram 0.680 / 0.742.
- An MLP on **Qwen3-VL-Embedding-8B** features ties it (0.762 / 0.842). The two tie on validation too (AUC 0.8463 and 0.8440), so both are named headline models.
- Feeding all three keyframes of each shot lifts every scorer by roughly 0.01. A three-model ensemble reaches **0.793 / 0.872**.
- The errors are not random. Neighbor scenes, long scenes, strong color changes and cuts between different people inside one scene cause most of them, and a human check suggests that part of what looks like model error is label doubt.

## The task

A **shot** is represented by its middle keyframe (MovieNet, 240P). A **pair** is two shots of one movie. It is positive if both lie in the same annotated scene
and negative if they do not. Negatives come in three tiers: the *neighbor* scene (hardest), a *far* scene of the same movie, and a shot from *another movie* (reference only,
never trained on). Pairs are balanced 1:1, and splits are by whole movie (190 train, 64 val, 64 test), so a model never sees a test movie.

<p align="center">
  <img src="poster/figures/p2_pipeline.png" alt="Pipeline: frozen encoder, order-free pair feature, MLP, probability of same scene" width="760">
</p>

The pair feature `[f(a) * f(b), |f(a) - f(b)|]` does not depend on the order of the two shots. Encoders stay frozen: DINOv3 ViT-B/16, CLIP ViT-B/16,
Qwen3-VL-Embedding-2B and 8B. Hyperparameters were tuned on validation movies only and then frozen (hidden 256, dropout 0.5, lr 1e-4, weight decay 0.1).
The "`_fb`" setting adds fresh train pairs every epoch and feature noise 0.5 against overfitting. Baselines: random, cosine similarity, color histogram, and a zero-shot Qwen3-VL
that sees both frames and is asked whether they come from the same scene.

## Results

Test split, 64 movies, 5-seed ensembles, cutoff fitted on validation pairs only. Full tables with confidence intervals are in `results/task14/v3/task14.md` and `results/qwen8b/qwen8b.md`.

| Model (middle keyframe) | Balanced acc. | ROC-AUC |
|---|---|---|
| Random | 0.499 | 0.499 |
| Color histogram (HSV) | 0.680 | 0.742 |
| Cosine similarity, DINOv3 | 0.695 | 0.759 |
| Zero-shot Qwen3-VL-2B-Instruct | 0.739 | 0.816 |
| Zero-shot Qwen3-VL-4B-Instruct | 0.747 | 0.832 |
| MLP on CLIP, `_fb` | 0.700 | 0.773 |
| MLP on DINOv3, `_fb` | 0.763 | 0.840 |
| **MLP on DINOv3 + CLIP, `_fb`** | **0.767** | **0.845** |
| **MLP on Qwen3-VL-Embedding-8B, `_fb`** | **0.762** | **0.842** |

Paired on identical pairs, DINOv3 + CLIP is +0.028 [+0.021, +0.034] balanced accuracy ahead of the 2B zero-shot model and +0.020 [+0.014, +0.026] ahead of the 4B.
The two headline models are a statistical tie (+0.005 [-0.000, +0.010]). Even a plain MLP on DINOv3 (no fallbacks) beats the 2B zero-shot model (+0.011 [+0.004, +0.017]).

| Model (three keyframes per shot) | Balanced acc. | ROC-AUC |
|---|---|---|
| Color histogram | 0.688 | 0.755 |
| Zero-shot Qwen3-VL-4B-Instruct | 0.756 | 0.840 |
| MLP on DINOv3 + CLIP, `_fb` | 0.779 | 0.856 |
| MLP on Qwen3-VL-Embedding-8B, `_fb` | 0.775 | 0.855 |
| Ensemble: VLM 4B + DINOv3+CLIP + Qwen 8B, fitted on val | **0.793** | **0.872** |

## What we found

**Where it fails** (figures below, numbers from `results/eval.md` and the DINOv3 reruns in `results/task14/v3/`):

- *Neighbor scenes are the hardest negatives.* Adjacent scenes often share a location and lighting. Negatives from the same story segment cost the learned models and the VLM another 0.051 to 0.072.
- *Recall falls with distance inside a scene,* by about 0.2 across the gap bins, and by 0.09 to 0.13 as scenes get longer.
- *A strong color change is the largest single failure.* With a histogram similarity below 0.3, recall is 0.538 for Qwen and 0.392 for DINO. Grayscale frames do not rescue these pairs, so the cause is missing shared content, not a color bias.
- *Wide shot against close-up* is the lowest shot-scale cell for every model, measured with a Faster R-CNN person detector on all 183,305 shots.
- *The label is a story segment, not a place.* A shared place tag or a shared character makes two different scenes look alike, and a cut to a different person inside one scene looks like a new scene.

<p align="center">
  <img src="poster/figures/p5_failure_curves.png" alt="Recall against the number of shots between the two frames and against color similarity" width="640">
</p>

*Recall on same-scene pairs (test, three keyframes) against the number of shots between the two frames (left) and their color similarity (right).*

**What carries the signal:**

- *The frame around the people.* Blacking out people costs a pretrained model 0.089 to 0.126 balanced accuracy, but blacking out an equal area elsewhere costs the same. With an exact area-matched control
  (the same mask moved), retrained models lose *less* when people are removed than when the moved mask is removed. People carry movie identity; the rest of the frame carries the scene.
- *Not just color.* On pairs with people in both shots, a background-only color histogram scores 0.666 balanced accuracy against 0.694 for the whole frame, far below the 0.746 to 0.751 of the learned models.
- *More movies, not more shots.* Each doubling of train movies adds +0.005 to +0.010 AUC and the curve has not flattened at 190. Drawing all train shots for fresh pairs adds only +0.002 to +0.003.
- *The MLP learns agreement per feature dimension.* The product channel `f(a) * f(b)` carries almost all of it, and it beats a logistic regression on cosine plus color by +0.035 to +0.051.

<p align="center">
  <img src="poster/figures/p4_blackout.png" alt="Person blackout against a moved-mask control" width="640">
</p>

*AUC lost after retraining, when people are blacked out (blue) and when the same mask is moved elsewhere (hatched). The moved mask costs more for all four models.*

**Retrieval and humans.** On a whole-movie pool (6,400 anchors), DINOv3 + CLIP reaches mAP 0.371 and hit@1 0.760. Two annotators agree on 100 test pairs with kappa 0.757
and score 0.747 and 0.813 on the 75 pairs they both answered; the models land at 0.71 to 0.76 on the same items. In a blind review, a person calls 0.575 of the models' wrong
top-1 retrieval hits the same scene, against 0.050 for random far shots. Where both annotators contradict the label, the models side with the annotators.

<p align="center">
  <img src="poster/figures/p6_failure_examples.png" alt="Examples of pairs the models get wrong" width="760">
</p>

*Left: a same-scene pair missed after a change of framing and color. Middle: one scene that spans two places. Right: a wrong "same" on the next scene of the same street.*

The whole write-up, with every table and the reasoning behind each choice, is in [`docs/detailed_results.md`](docs/detailed_results.md).

## Repository layout

```
.
├── README.md                this page
├── requirements.txt         pinned Python packages (torch comes from AMD's ROCm index)
├── tasks.md                 the task list, ticked off, with results under each item
├── CLAUDE.md                working notes for the AI assistant used on this project (rules, bugs hit)
├── list.v1.txt              the 1,100 MovieNet ids
├── docs/                    long-form write-up of everything
├── scripts/                 all code, grouped by stage (see scripts/README.md)
│   ├── data/                pairs, per-pair color similarity and slice facts, audits
│   ├── features/            frozen feature extraction (DINO, DINOv3, CLIP, Qwen 2B/8B, place)
│   ├── models/              pair MLP, tuning, baselines, zero-shot VLM
│   ├── evaluation/          metrics, bootstrap, slices, retrieval, self-check
│   ├── blackout/            person detection, blackout and region masks
│   ├── analysis/            further analysis, human check, error analysis
│   ├── reporting/           figures, poster build, "every number traces to a table" checks
│   └── pipelines/           resumable shell drivers that chain the stages
├── data/                    pairs.csv and per-pair tables (small, tracked)
├── results/                 tables, readings and notes (results/README.md is the index)
└── poster/                  poster panels, print-size figures, speaker notes
```

Not in git: the MovieNet frames and annotations (hundreds of GB, restricted), the cached features, the raw prediction CSVs (about 1.8 GB, kept as release tarballs), logs and the written report.

## Setup

The code ran on Arch Linux with an AMD RX 9070 XT (16 GB, ROCm) and Python 3.12. It uses plain PyTorch calls, so a CUDA or CPU build should run it too, but we did not check the numbers on one.

```bash
conda create -n movienet python=3.12 && conda activate movienet
pip install torch==2.11.0 torchvision==0.26.0 --index-url https://repo.amd.com/rocm/whl/gfx120X-all/   # ROCm build, never the default PyPI wheel on this card
pip install -r requirements.txt
python -I -c "import torch; print(torch.__version__)"      # expect 2.11.0+rocm7.13.0
```

Models are loaded from local folders with `HF_HUB_OFFLINE=1` (the shell drivers read `MODELS`, default `/home/jerry/models`): `facebook/dino-vitb16`, DINOv3 ViT-B/16,
`openai/clip-vit-base-patch16`, Qwen3-VL-2B and 4B-Instruct, Qwen3-VL-Embedding-2B and 8B, a torchvision Faster R-CNN and SegFormer-B2. Download them once from Hugging Face, then point `MODELS` at the folder.
Always call the project interpreter by full path (`.../envs/movienet/bin/python -I ...`); a different system Python with its own ROCm froze the machine twice.

**Data.** Download MovieNet (annotations, 240P keyframes, split file) from the [MovieNet project page](https://movienet.github.io/) and unpack it at the repository root
(`annotation.v1/`, `frames/`, `movie1K.split.v1.json`, `list.v1.txt`). `data/pairs.csv` and the other per-pair tables are already in the repository, so you can skip the pair step.

## Reproduce

All commands run from the repository root. Each script prints its usage with `--help`; every shell driver is resumable.

```bash
PY=$HOME/miniconda3/envs/movienet/bin/python

# 1. Pairs (already in data/): --ann annotation.v1/annotation --frames frames --list list.v1.txt --split-json movie1K.split.v1.json
$PY -I scripts/data/build_pairs.py --help

# 2. Frozen features for every shot in data/pairs.csv (GPU, roughly 1 to 1.5 h for DINO + CLIP + Qwen 2B on the RX 9070 XT)
scripts/pipelines/run_extract_features.sh

# 3. Train the pair MLP, 5 seeds (seconds per run on the GPU)
$PY -I scripts/models/train_pair_mlp.py --pairs data/pairs.csv --features-root features --features dinov3 clip --name dinov3_clip \
    --seeds 0 1 2 3 4 --out-dir results --fresh-pairs --noise 0.5 --epochs 100

# 4. Evaluate against baselines on identical pairs, bootstrap over movies
$PY -I scripts/evaluation/evaluate.py --pairs data/pairs.csv --hist data/pair_hist.csv --slices data/pair_slices.csv \
    --models "dinov3_clip=results/preds_dinov3_clip_fb_?.csv" results/preds_base_hist.csv --split val --boot 100 --out /tmp/eval.csv
```

The later experiments each have a driver in `scripts/pipelines/` (blackout, retrieval, follow-ups, DINOv3 rerun, the 8B), listed with what they run in `scripts/README.md`.

**Checks that need no GPU.** `scripts/reporting/check_task13.py --root .` verifies that every number quoted in the further-analysis readings, `results/NOTES.md` and `tasks.md` appears in a generated table.
With the prediction archive restored (`scripts/pipelines/pack_preds.sh unpack`), `scripts/evaluation/selfcheck.py --pairs data/pairs.csv --features-root features --results results --train-shots data/train_shots.csv`
recomputes the headline cells with scikit-learn and compares them with the tables.

## Where to read more

| You want | Open |
|---|---|
| Every table and decision, in prose | [`docs/detailed_results.md`](docs/detailed_results.md) |
| An index of the result files | [`results/README.md`](results/README.md) |
| What every script does | [`scripts/README.md`](scripts/README.md) |
| Decisions, timings, surprises | [`results/NOTES.md`](results/NOTES.md) |
| The task list with results under each item | [`tasks.md`](tasks.md) |
| The poster and speaker notes | [`poster/`](poster/) |

## Vocabulary

| Term | Meaning |
|---|---|
| plain | the frozen first setting: 20 epochs, fixed train pairs |
| `_fb` | the final setting: fresh train pairs each epoch, feature noise 0.5 |
| `_fbc` | `_fb` plus per-movie feature centering; uses unlabeled test-movie shots, so it is an ablation only |
| tier | negative type: `neighbor`, `far`, `other_movie` |
| `vlm`, `vlm4b` | zero-shot Qwen3-VL-2B and 4B-Instruct |
| `_kf3` | the three keyframes of each shot instead of the middle one |
| seed ensemble | the mean logit over 5 seeds, the unit every table reports |

More names (blackout modes, run tags) are in section 7 of the long-form write-up.

## Limits worth knowing

- MovieNet scene labels mark story segments, so "same scene" is not "same place". Part of what counts as an error is arguably label noise (on 12 of the 66 test pairs where the two annotators agreed with each other, both contradicted the label).
- Test numbers were never used to pick a model, cutoff or setting. Many slice contrasts are still read without multiple-comparison correction and are descriptive.
- The provided place features cover 98 of the 318 labeled movies (the archive is truncated), so that comparison runs on fewer movies.
- DINOv3 replaced DINO v1 by a rule fixed before looking at test: its `_fb` validation AUC had to exceed DINO v1's by 0.005. The settings were tuned on DINO v1.
- The Qwen3-VL-Embedding-8B runs on our own int8 weights (cosine 0.99872 to the bf16 model on 510 frames) because bf16 does not fit a 16 GB card that also drives the desktop.

## Credits

Data: MovieNet (Huang et al., ECCV 2020). Models: DINOv3 (Meta AI), CLIP (OpenAI), Qwen3-VL and Qwen3-VL-Embedding (Alibaba Qwen team), Faster R-CNN (torchvision), SegFormer (NVIDIA).
MovieNet has its own license and the full movies are restricted; check it before redistributing frames or features.
