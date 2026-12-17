#!/usr/bin/env bash
# Task 8 follow-up: area-matched controls, lighter blackouts, background-only, and Qwen. Resumable (extraction skips finished movies).
#
# Usage:   scripts/pipelines/run_blackout_area_matched.sh [extract] [train] [qwen]        (default: all three, in this order)
# Modes (scripts/blackout/blackout.py): person (already extracted in task 8), person_shift, largest, largest_shift, keep, keep_shift.
#   extract  DINO and CLIP features for the five new modes           -> features_<mode>/<family>
#   train    per family (dino, clip, dino+clip) and setting (plain, fb): train on orig and score on all six modes (pretrained), then
#            retrain on each mode                                    -> results/task8b/preds_<family>_<setting>_t8b[_on_<mode>|_<mode>]_<seed>.csv
#   qwen     Qwen3-VL-Embedding features for person and person_shift (about 1 h each), then the same train/score for Qwen only
#                                                                     -> results/task8q/preds_qwen_<setting>_t8q...
# One GPU job at a time, memory capped at 50% inside every script.
# Task 11 reuse: XFAMS (families to extract), XMODES (modes to extract), TFAMS (families to train) override the defaults, e.g.
#   XFAMS=clip_full XMODES="person person_shift largest largest_shift keep keep_shift" TFAMS=clip_full scripts/pipelines/run_blackout_area_matched.sh extract train
set -euo pipefail
cd "$(dirname "$0")/../.."
PY="${PY:-$HOME/miniconda3/envs/movienet/bin/python}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
STEPS=("$@")
[ ${#STEPS[@]} -eq 0 ] && STEPS=(extract train qwen)
has() { [[ " ${STEPS[*]} " == *" $1 "* ]]; }
declare -A PATHS=([dino]=/home/jerry/models/dino-vitb16 [clip]=/home/jerry/models/clip-vit-base-patch16 [clip_full]=/home/jerry/models/clip-vit-base-patch16)
NEW=(person_shift largest largest_shift keep keep_shift)
ALL=(person "${NEW[@]}")
COMMON=(--pairs data/pairs.csv --hidden 256 --dropout 0.5 --lr 1e-4 --wd 0.1 --batch-size 256 --seeds 0 1 2 3 4)
declare -A SETTING=([plain]="--epochs 20" [fb]="--epochs 100 --noise 0.5 --fresh-pairs")

# train_and_score <out-dir> <name stem> <modes...>  (family list in $FAMS, set by the caller)
train_and_score() {
  local out=$1 stem=$2; shift 2
  local modes=("$@")
  mkdir -p "$out"
  for setting in plain fb; do
    for fam in $FAMS; do
      local feats=${fam//,/ } name="${fam//,/_}_${setting}_${stem}" on=()
      for m in "${modes[@]}"; do on+=("$m=features_$m"); done
      # a stage is done when its last seed's last output exists (resumable: a crash does not redo finished stages)
      if [ -f "$out/preds_${name}_on_${modes[-1]}_4.csv" ]; then echo "--- skip $name (done)"; else
        echo "=== $name: train on orig, score on ${modes[*]}"
        # shellcheck disable=SC2086
        "$PY" -I scripts/models/train_pair_mlp.py "${COMMON[@]}" ${SETTING[$setting]} --features-root features --features $feats --name "$name" \
          --score-on "${on[@]}" --out-dir "$out"
      fi
      for m in "${modes[@]}"; do
        if [ -f "$out/preds_${name}_${m}_4.csv" ]; then echo "--- skip ${name}_$m (done)"; continue; fi
        echo "=== ${name}_$m: retrain on $m features"
        # shellcheck disable=SC2086
        "$PY" -I scripts/models/train_pair_mlp.py "${COMMON[@]}" ${SETTING[$setting]} --features-root "features_$m" --features $feats \
          --name "${name}_$m" --out-dir "$out"
      done
    done
  done
}

if has extract; then
  read -r -a XM <<< "${XMODES:-${NEW[*]}}"
  for mode in "${XM[@]}"; do
    for fam in ${XFAMS:-dino clip}; do
      echo "=== extract $fam $mode"
      "$PY" -I scripts/features/extract_features.py --pairs data/pairs.csv --frames frames --model "$fam" --model-path "${PATHS[$fam]}" \
        --out-dir "features_$mode/$fam" --mask-boxes data/boxes --mask-mode "$mode" --mask-score 0.5
    done
  done
fi

if has train; then
  FAMS="${TFAMS:-dino clip dino,clip}"
  train_and_score results/task8b t8b "${ALL[@]}"
fi

if has qwen; then
  for mode in person person_shift; do
    echo "=== extract qwen $mode"
    "$PY" -I scripts/features/extract_features.py --pairs data/pairs.csv --frames frames --model qwen \
      --model-path /home/jerry/models/Qwen3-VL-Embedding-2B --out-dir "features_$mode/qwen" --batch-size 32 \
      --mask-boxes data/boxes --mask-mode "$mode" --mask-score 0.5
  done
  FAMS="qwen"
  train_and_score results/task8q t8q person person_shift
fi
