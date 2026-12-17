#!/usr/bin/env bash
# Task 16, GPU extraction steps for the Qwen3-VL-Embedding-8B (own int8 g32). Same extractor call as run_qwen8b.sh, raised cap (0.7, batch 32:
# 13.5 GB total VRAM at 20 images/s in the task 14 pilot). Every step is resumable (finished movies are skipped), one GPU job at a time.
# Steps (each in its own background call, each under 2 h):
#   xpool                 features_pool/qwen8b for the 105,420 retrieval pool shots (about 1.5 h)
#   retrieve              retrieval.py on shots and on scenes, 8B in place of the 2B (CPU/GPU, minutes)
#   xperson_train | xperson_vt | xshift_train | xshift_vt   masked extraction, `person` and `person_shift` (train about 1.5 h, val+test about 1 h)
#   blackout              plain and `_fb` MLPs: trained on original and scored on both masks (pretrained), retrained on each mask
#   xall1 | xall2 | xall3 features_alltrain/qwen8b for all train shots (285,621, about 4 h, resumable chunks of at most 1 h 55 min each)
#   alltrain              link val/test caches, `_fb --pool-shots` (needs the raised cap, pilot with ALLTRAIN_SEEDS=0 first)
set -euo pipefail
cd "$(dirname "$0")/../.."
PY=/home/jerry/miniconda3/envs/movienet/bin/python
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
OUT=results/qwen8b/t16
mkdir -p "$OUT"
MP=/home/jerry/models/Qwen3-VL-Embedding-8B
X8=(--model qwen --model-path "$MP" --int8-group 32 --batch-size 32 --vram-frac 0.7)
declare -A SETTING=([plain]="--epochs 20" [fb]="--epochs 100 --noise 0.5 --fresh-pairs")

extract() {  # extract <pairs csv> <out dir> <extra flags...>
  local pairs=$1 dir=$2; shift 2
  echo "=== extract $dir: $(date)"
  timeout "${LIMIT_S:-86400}" "$PY" -I scripts/features/extract_features.py --pairs "$pairs" --frames frames "${X8[@]}" --out-dir "$dir" "$@" 2>&1 \
    | grep --line-buffered -v -i "warn\|Loading weights\|output = func"
}
masked() { extract data/pairs.csv "features_$1/qwen8b" --mask-boxes data/boxes --mask-mode "$1" --mask-score 0.5 --splits "${@:2}"; }

for step in "$@"; do
  case $step in
    xpool) extract data/retrieval_shots.csv features_pool/qwen8b ;;
    retrieve)
      for w in shot scene; do
        sfx=""; [ $w = scene ] && sfx="_scene"
        "$PY" -I scripts/evaluation/retrieval.py --pool data/retrieval_shots.csv --pool-features features_pool --dino dinov3 --qwen qwen8b \
          --models-dir results/task9 results/task14/v3/task9 results/qwen8b --anchor-sampling $w \
          --out-csv "$OUT/retrieval_8b$sfx.csv" --out-md "$OUT/retrieval_8b$sfx.md" | tail -3
      done ;;
    xperson_train) masked person train ;;
    xperson_vt) masked person val test ;;
    xshift_train) masked person_shift train ;;
    xshift_vt) masked person_shift val test ;;
    blackout)
      # as run_blackout_area_matched.sh train_and_score: pretrained on original, scored on both masks; then retrained on each mask
      on=(person=features_person person_shift=features_person_shift)
      for setting in plain fb; do
        name="qwen8b_${setting}_t16"
        if [ -f "$OUT/preds_${name}_on_person_shift_4.csv" ]; then echo "--- skip $name (done)"; else
          echo "=== $name: train on orig, score on masks: $(date)"
          # shellcheck disable=SC2086
          "$PY" -I scripts/models/train_pair_mlp.py --pairs data/pairs.csv --features-root features --features qwen8b --seeds 0 1 2 3 4 \
            ${SETTING[$setting]} --name "$name" --score-on "${on[@]}" --out-dir "$OUT" 2>&1 | grep -v "^ep "
        fi
        for m in person person_shift; do
          if [ -f "$OUT/preds_${name}_${m}_4.csv" ]; then echo "--- skip ${name}_$m (done)"; continue; fi
          echo "=== ${name}_$m: retrain on $m: $(date)"
          # shellcheck disable=SC2086
          "$PY" -I scripts/models/train_pair_mlp.py --pairs data/pairs.csv --features-root "features_$m" --features qwen8b --seeds 0 1 2 3 4 \
            ${SETTING[$setting]} --name "${name}_$m" --out-dir "$OUT" 2>&1 | grep -v "^ep "
        done
      done ;;
    xall[123]) LIMIT_S=6900 extract data/train_shots.csv features_alltrain/qwen8b || true ;;  # a chunk cut by the timeout is fine: the next one skips finished movies
    alltrain)
      train_ids=$(cut -d, -f1 data/train_shots.csv | tail -n +2 | sort -u)
      mkdir -p features_alltrain/qwen8b
      for f in features/qwen8b/tt*.npy; do  # val/test movies reuse the identical features/ caches (also the .shots.npy files)
        id=$(basename "$f" | cut -d. -f1)
        grep -qx "$id" <<< "$train_ids" || ln -sfn "../../$f" "features_alltrain/qwen8b/$(basename "$f")"
      done
      "$PY" -I scripts/features/check_features.py --features-dir features_alltrain/qwen8b --pairs data/pairs.csv --all | tail -3
      "$PY" -I scripts/models/train_pair_mlp.py --pairs data/pairs.csv --features-root features_alltrain --features qwen8b \
        --seeds ${ALLTRAIN_SEEDS:-0 1 2 3 4} ${SETTING[fb]} --pool-shots data/train_shots.csv --vram-frac "${ALLTRAIN_VRAM:-0.85}" \
        --name qwen8b_fb_all --out-dir "$OUT" 2>&1 | grep -v "^ep " ;;
    *) echo "unknown step $step"; exit 1 ;;
  esac
done
