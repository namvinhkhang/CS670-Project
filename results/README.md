# results/

Tables, figures and notes. This folder is the output directory of the scripts in `../scripts/`, which is why the files are named
by what produced them. Scripts, the symlink "shadow roots" of `scripts/pipelines/v3_shadow.py` and the check scripts address these files by exact
path, so the layout is kept as the pipeline wrote it. Use this page as the index.

## Start here

| Question | Open |
|---|---|
| What are the final numbers? | `task14/v3/task14.md` (one keyframe, three keyframes, VLM 4B, paired differences, 16 tables with readings) and `qwen8b/qwen8b.md` (the Qwen3-VL-Embedding-8B model) |
| Where does it fail, and by how much? | `eval.md` (slices with a reading under every table, DINO v1 features), `eval_det_slices.md` (detector boxes), `task14/v3/eval/eval_det_slices_v3.md` (DINOv3) |
| Why does it work or fail? | `further_a1.md` to `further_d3.md`, each with a `## Readings` section |
| Do people carry the signal? | `blackout.md`, `blackout_b.md`, `blackout_q.md`, `task14/v3/blackout_v3.md`, `qwen8b/blackout_8b.md` |
| Does it work as retrieval? | `retrieval.md`, `retrieval_scene.md`, `task14/v3/retrieval_v3.md`, `qwen8b/t16/retrieval_8b.md` |
| What do humans say? | `human_check/scores.md`, `error_analysis.md`, `error_analysis/recheck/scores.md`, `retrieval_review/scores.md` |
| What was decided and why? | `../docs/detailed_results.md` (section 3, "What we did and why") |
| What does the data look like? | `data_audit.md` (no frames are included, see below) |

## Naming in the top level

| Pattern | Produced by | Holds |
|---|---|---|
| `eval_before*`, `eval_after*`, `eval_fbc*`, `eval_ba_*`, `eval_cfb_*` | `scripts/evaluation/evaluate.py`, `eval_report.py`, `eval_compare.py` | test and val metrics before the fallbacks (`plain`), with them (`_fb`) and with per-movie centering (`_fbc`); `eval_ba_<family>` is the paired difference after minus before, `eval_cfb_<family>` centered minus `_fb` |
| `further_<item>.{csv,md}` | `scripts/analysis/further_*.py` | the further analysis, one file set per item (A1 to D3) |
| `blackout*.{csv,md}`, `detector_vs_movienet.csv`, `clip_crop_area.csv` | `scripts/blackout/` | person-blackout ablation and its controls |
| `retrieval*.{csv,md}`, `retrieval_failures/`, `retrieval_review/` | `scripts/evaluation/retrieval*.py` | whole-movie retrieval and the review of its failures |
| `baselines.csv`, `vlm*.csv`, `vlm4b*.md` | `scripts/models/` | random, cosine, color histogram, zero-shot VLM 2B and 4B |
| `tuning_*.csv`, `task6_*summary.csv`, `learning_curve.csv` | `scripts/models/tune_*.py`, `check_task6.py` | validation grids, fallback screening, learning curve |
| `task11*.md`, `false_same_color*.md`, `ensemble*.md`, `slice_contrast.csv` | `scripts/reporting/task11_report.py` and others | follow-ups, color lure, ensembles, paired slice contrasts |
| `preds_*.csv`, `curves_*.csv`, `model_*.pt` | `scripts/models/train_pair_mlp.py` | per-pair scores, training curves and weights. **Not in git** (see below) |

## Subfolders

| Folder | Holds | In git |
|---|---|---|
| `task14/` | DINOv3 family, three keyframes, VLM 4B, D3 region masks; `task14/v3/` has every DINO v1 analysis rerun on DINOv3 | tables only |
| `qwen8b/` | Qwen3-VL-Embedding-8B: val rule, test tables, blackout, slices, `t16/` (the 8B through the 2B analyses), `task13/` | tables only |
| `qwen8b_pilot/` | int8 against bf16 and GGUF comparison for the 8B (`compare.md`) | table only |
| `task11/` | follow-ups: CLIP full frame, story slices, learning curve, three keyframes, lower resolution, all train shots | tables only |
| `task8/`, `task8b/`, `task8q/` | person blackout runs: first control, area-matched controls, Qwen | no, predictions only |
| `task9/`, `task13/` | retrieval retrains with saved weights, further-analysis retrains | no, predictions only |
| `human_check/`, `error_analysis/`, `error_analysis_8b/`, `retrieval_review/`, `retrieval_failures/` | labeling sheets, sampled errors, scores | yes (answer keys `key.csv` excluded) |
| `region_check/`, `pilot/` | by-eye sheet for the region masks, the 10-movie pilot | yes |

The `taskN` names are the project's task numbers: 6 tuning and fallbacks, 8 person blackout, 9 retrieval, 11 follow-ups, 13 further analysis,
14 DINOv3 and three keyframes, 15 and 16 the Qwen 8B.

## Readings

The hand-written readings sit under each table inside its markdown file (`## Readings`), and `scripts/reporting/check_task13.py` checks every number in them against the tables.
Some generators also accept `--readings <file>`; rerunning one without that file regenerates the table without its readings.

## Prediction files

Raw predictions, curves and weights (about 1.8 GB) are gitignored. They are stored as zstd tarballs in the `preds-archive` release of this repository (public, so anyone can download them; they hold scores only, no frames).
`scripts/pipelines/pack_preds.sh status` shows which groups changed, `unpack` restores a fresh clone (needs the `gh` CLI).

No MovieNet frames are tracked in this repository: the keyframes, labeling sheets, contact sheets and example grids stay local because of the MovieNet license.
