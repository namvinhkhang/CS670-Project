# scripts/

All code lives here, grouped by pipeline stage. Every script takes its paths as arguments and has its usage in the module docstring
(`python -I scripts/<stage>/<script>.py --help`). Run them from the repository root with the `movienet` interpreter and `-I`.

Modules import each other by bare name (`from evaluate import md`). Each script puts all stage folders on `sys.path` for that reason, so
file names are unique across folders. Keep it that way when you add one.

| Folder | What it does | Main entry points |
|---|---|---|
| `data/` | Build and audit the shot pairs and their per-pair facts (color similarity, gap, scene length, box share). | `build_pairs.py`, `pair_hist.py`, `build_slices.py`, `story_slices.py`, `build_retrieval_pool.py`, `audit.py` |
| `features/` | Frozen features per shot: DINO / DINOv3, CLIP, Qwen3-VL-Embedding (2B, and the 8B on our own int8 weights), place features. | `extract_features.py`, `int8_qwen.py`, `check_features.py`, `mean_keyframes.py` |
| `models/` | The pair MLP, its tuning, and the untrained and zero-shot baselines. | `train_pair_mlp.py`, `tune_pair_mlp.py`, `tune_fallbacks.py`, `baselines.py`, `vlm_baseline.py`, `make_baseline_preds.py`, `learning_curve.py` |
| `evaluation/` | Balanced accuracy and AUC with movie-level bootstrap, paired differences, slices, retrieval, the self-check. | `evaluate.py`, `eval_report.py`, `eval_compare.py`, `eval_det_slices.py`, `retrieval.py`, `selfcheck.py` |
| `blackout/` | Person detection, blackout and region masks, and their evaluation. | `detect_people.py`, `blackout.py`, `eval_blackout.py`, `blackout_report.py`, `segment_regions.py` |
| `analysis/` | Further analysis (items A1 to D3), the human check and the error analysis. | `further_a1.py` to `further_d3.py` (shared code in `further_common.py`), `score_human_check.py`, `error_sample.py`, `score_recheck.py` |
| `reporting/` | Figures, tables for the proposal and poster, and the checks that every quoted number exists in a results table. | `make_figures.py`, `make_poster_figures.py`, `build_poster.py`, `proposal_numbers.py`, `check_task12.py`, `check_task13.py` |
| `pipelines/` | Shell drivers that chain the steps above. Resumable, one GPU step per call. | see below |

## `pipelines/`

| Script | Was | Runs |
|---|---|---|
| `run_extract_features.sh` | `run_task4.sh` | DINO, CLIP, Qwen and place features for every shot in `data/pairs.csv` |
| `run_vlm_baseline.sh` | `run_task5b.sh` | zero-shot Qwen3-VL scoring of the pairs |
| `run_person_blackout.sh` | `run_task8.sh` | person blackout: masked extraction, pretrained and retrained MLPs |
| `run_blackout_area_matched.sh` | `run_task8b.sh` | area-matched controls, `largest` and `keep` modes, Qwen blackout |
| `run_retrieval.sh` | `run_task9.sh` | whole-movie retrieval pool, `_fb` retrain with saved weights, mAP and hit@1 |
| `run_followups.sh` | `run_task11.sh` | CLIP full frame, learning curve, three keyframes, lower resolution, all train shots |
| `run_further_analysis.sh` | `run_task13.sh` | GPU steps of the further analysis (channels, grayscale, region masks) |
| `run_dinov3_keyframes.sh` | `run_task14.sh` | three keyframes for the headline scorers, DINOv3 family |
| `run_dinov3_rerun.sh` | `run_task14b.sh` | everything DINO v1 went through, rerun with DINOv3 |
| `run_qwen8b.sh` | same | Qwen3-VL-Embedding-8B: extract, train, validation rule, test, reports |
| `run_qwen8b_keyframes.sh` | `run_task15.sh` | the 8B on three keyframes and the three-model ensemble |
| `run_qwen8b_analyses.sh` | `run_task16.sh` | the 8B through the CPU and training analyses |
| `run_qwen8b_analyses_gpu.sh` | `run_task16b.sh` | the 8B: pool and masked extraction, retrieval, blackout training |
| `run_qwen8b_reports.sh` | `run_task16c.sh` | the 8B: blackout evaluation, movie-identity check, all-train evaluation |
| `pack_preds.sh` | same | pack and upload the prediction tarballs (`status`, `pack`, `unpack`) |
| `v3_shadow.py` | same | symlink root that lets the older analysis scripts run on DINOv3 files unchanged |

"Was" is the file name before the repository was reorganized. The old names were replaced by the new ones inside `tasks.md`, `results/NOTES.md`, `CLAUDE.md` and the long-form write-up, so a name there always matches a file here.

Two small helpers sit next to their stage: `features/install_llamacpp.sh` (llama.cpp for the GGUF comparison of the 8B) and
`features/qwen8b_pilot.py` (the int8 against bf16 pilot).
