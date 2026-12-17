#!/usr/bin/env bash
# Task 9 (retrieval): pool features, frozen _fb models with saved weights, retrieval scores. Resumable (finished movies are skipped).
#
# Usage:   scripts/pipelines/run_retrieval.sh [pool] [extract] [train] [retrieve]        (default: all four)
#   pool      data/retrieval_shots.csv: every scene-labeled shot of the 64 test movies (105,420)
#   extract   features_pool/{dino,clip,qwen}/<movie>.npy for the pool shots (about 6 + 6 + 35 min)
#   train     the four _fb models (dino, clip, dino+clip, qwen; frozen task 6 config, 5 seeds) into results/task9/ with model_*.pt (about 25 min)
#   retrieve  scripts/evaluation/retrieval.py -> results/retrieval.csv (per anchor), results/retrieval.md
# One GPU job at a time. Qwen batch 32 as in task 4.
set -euo pipefail
cd "$(dirname "$0")/../.."
PY="${PY:-$HOME/miniconda3/envs/movienet/bin/python}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
STEPS=("$@")
[ ${#STEPS[@]} -eq 0 ] && STEPS=(pool extract train retrieve)
has() { [[ " ${STEPS[*]} " == *" $1 "* ]]; }
OUT=results/task9
mkdir -p "$OUT"

if has pool; then
  "$PY" -I scripts/data/build_retrieval_pool.py --pairs data/pairs.csv --annotations annotation.v1/annotation --out data/retrieval_shots.csv
fi

if has extract; then
  declare -A PATHS=([dino]=/home/jerry/models/dino-vitb16 [clip]=/home/jerry/models/clip-vit-base-patch16 [qwen]=/home/jerry/models/Qwen3-VL-Embedding-2B)
  declare -A BS=([dino]=128 [clip]=128 [qwen]=32)
  for fam in dino clip qwen; do
    echo "=== extract $fam: $(date)"
    "$PY" -I scripts/features/extract_features.py --pairs data/retrieval_shots.csv --frames frames --model "$fam" --model-path "${PATHS[$fam]}" \
      --out-dir "features_pool/$fam" --batch-size "${BS[$fam]}" 2>&1 | grep -v -i "warn\|Loading weights\|output = func"
  done
fi

if has train; then
  COMMON=(--pairs data/pairs.csv --features-root features --hidden 256 --dropout 0.5 --lr 1e-4 --wd 0.1 --batch-size 256 --seeds 0 1 2 3 4
          --epochs 100 --noise 0.5 --fresh-pairs --save-model --out-dir "$OUT")
  for fam in dino clip "dino clip" qwen; do
    name="${fam// /_}_fb"
    echo "=== train $name: $(date)"
    # shellcheck disable=SC2086
    "$PY" -I scripts/models/train_pair_mlp.py "${COMMON[@]}" --features $fam --name "$name" 2>&1 | grep -v "^ep "
  done
fi

if has retrieve; then
  "$PY" -I scripts/evaluation/retrieval.py --pool data/retrieval_shots.csv --pool-features features_pool --models-dir "$OUT" \
    --out-csv results/retrieval.csv --out-md results/retrieval.md --readings results/retrieval_readings.md
fi
