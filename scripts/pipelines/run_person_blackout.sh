#!/usr/bin/env bash
# Task 8 after detection: blackout feature extraction, then pretrained and retrained MLPs. Resumable (extraction skips finished movies).
#
# Usage:   scripts/pipelines/run_person_blackout.sh [extract] [train] [eval]        (default: all three)
# Needs data/boxes (scripts/blackout/detect_people.py). One GPU job at a time, memory capped at 50% inside every script.
# Conditions: orig (no mask), person (detected people black), random (same-size black boxes at random places, the control).
#   features_person/<family>, features_random/<family>   written by extract
#   results/task8/preds_<family>_<setting>_t8_<seed>.csv            model trained on orig, scored on orig
#   results/task8/preds_<family>_<setting>_t8_on_person_<seed>.csv  the SAME model scored on person-blacked features (pretrained)
#   results/task8/preds_<family>_<setting>_t8_person_<seed>.csv     model retrained on person-blacked features (+ its own _on_ none)
# <setting> = plain (frozen task 6 config: 20 epochs, fixed pairs) or fb (the fallback winner: 100 epochs, fresh pairs, noise 0.5).
set -euo pipefail
cd "$(dirname "$0")/../.."
PY="${PY:-$HOME/miniconda3/envs/movienet/bin/python}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
STEPS=("$@")
[ ${#STEPS[@]} -eq 0 ] && STEPS=(extract train eval)
has() { [[ " ${STEPS[*]} " == *" $1 "* ]]; }
OUT=results/task8
mkdir -p "$OUT"
declare -A PATHS=([dino]=/home/jerry/models/dino-vitb16 [clip]=/home/jerry/models/clip-vit-base-patch16)

if has extract; then
  for mode in person random; do
    for fam in dino clip; do
      echo "=== extract $fam $mode"
      "$PY" -I scripts/features/extract_features.py --pairs data/pairs.csv --frames frames --model "$fam" --model-path "${PATHS[$fam]}" \
        --out-dir "features_$mode/$fam" --mask-boxes data/boxes --mask-mode "$mode" --mask-score 0.5
    done
  done
fi

COMMON=(--pairs data/pairs.csv --hidden 256 --dropout 0.5 --lr 1e-4 --wd 0.1 --batch-size 256 --seeds 0 1 2 3 4)
declare -A SETTING=([plain]="--epochs 20" [fb]="--epochs 100 --noise 0.5 --fresh-pairs")
if has train; then
  for setting in plain fb; do
    for fam in dino clip "dino clip"; do
      name="${fam// /_}_${setting}_t8"
      echo "=== $name: train on orig, score on orig, person, random"
      # shellcheck disable=SC2086
      "$PY" -I scripts/models/train_pair_mlp.py "${COMMON[@]}" ${SETTING[$setting]} --features-root features --features $fam --name "$name" \
        --score-on person=features_person random=features_random --out-dir "$OUT"
      for mode in person random; do
        echo "=== ${name}_$mode: retrain on $mode-blacked features"
        # shellcheck disable=SC2086
        "$PY" -I scripts/models/train_pair_mlp.py "${COMMON[@]}" ${SETTING[$setting]} --features-root "features_$mode" --features $fam \
          --name "${name}_$mode" --out-dir "$OUT"
      done
    done
  done
fi
