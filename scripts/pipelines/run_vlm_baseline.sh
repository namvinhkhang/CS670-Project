#!/usr/bin/env bash
# Task 5b at full size: every test pair plus 4,000 val pairs, then the evaluation. Resumable (scored pairs are skipped).
# About 45 min on the RX 9070 XT (13.8 pairs/s). Run: scripts/pipelines/run_vlm_baseline.sh   (background: nohup scripts/pipelines/run_vlm_baseline.sh > /dev/null 2>&1 &)
# Log: results/run_task5b.log. The 2,000-pair run is kept as data/vlm_subsample_2k.csv and results/vlm_baseline_2k.csv.
set -euo pipefail
cd "$(dirname "$0")/../.."
PY="${PY:-$HOME/miniconda3/envs/movienet/bin/python}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
if [ -f data/vlm_subsample.csv ] && [ "$(wc -l < data/vlm_subsample.csv)" -le 2501 ]; then  # old 2k subsample, keep it and redraw
  mv data/vlm_subsample.csv data/vlm_subsample_2k.csv; mv results/vlm_baseline.csv results/vlm_baseline_2k.csv
fi
{
  "$PY" -I scripts/models/vlm_baseline.py score --pairs data/pairs.csv --frames frames --model /home/jerry/models/Qwen3-VL-2B-Instruct \
      --subsample data/vlm_subsample.csv --scores results/vlm_scores.csv --n-test 0 --n-val 4000 2>&1 | grep -v -i "warn\|Loading weights"
  "$PY" -I scripts/models/vlm_baseline.py eval --pairs data/pairs.csv --hist data/pair_hist.csv --features-root features \
      --subsample data/vlm_subsample.csv --scores results/vlm_scores.csv --baselines results/baselines.csv --out results/vlm_baseline.csv
} 2>&1 | tee -a results/run_task5b.log
