#!/usr/bin/env bash
# Task 13 GPU steps (the CPU analyses are scripts/further_*.py). Resumable: a training run is skipped when its last seed exists,
# extraction skips finished movies. One GPU job at a time, memory capped at 50% inside every Python script.
#
# Usage:   scripts/pipelines/run_further_analysis.sh a2 | gray | b4 | seg | d3x | d3     (one step per background call, each under two hours)
#   a2    A2 channel ablation: MLP on only f(a)*f(b) or only |f(a)-f(b)|, DINO, DINO+CLIP, Qwen, plain and _fb, 5 seeds
#   gray  B4 extraction: DINO and CLIP (full frame) on grayscale frames of every pair shot -> features_gray/<family>
#   b4    B4 scoring: cosine on gray features, the _fb MLP trained on color frames and scored on gray ones (pretrained),
#         and the _fb MLP retrained on gray frames
#   seg   D3 region maps: SegFormer-B2 ADE20K on every pair shot -> data/regions/<movie>.npz (person, structure, nature, objects)
#   d3x   D3 extraction: DINO with one region type blacked out, and with the same mask moved (area-matched control)
#         -> features_seg_<group>[_shift]/dino, 8 conditions
#   d3    D3 scoring: the DINO _fb MLP trained on original frames and scored on all 8 conditions (pretrained), and retrained on each
set -euo pipefail
cd "$(dirname "$0")/../.."
PY="${PY:-$HOME/miniconda3/envs/movienet/bin/python}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
STEPS=("$@")
has() { [[ " ${STEPS[*]} " == *" $1 "* ]]; }
OUT=results/task13
mkdir -p "$OUT"
# trainer defaults are the frozen task 6 setting (hidden 256, dropout 0.5, lr 1e-4, wd 0.1, batch 256)
COMMON=(--pairs data/pairs.csv --seeds 0 1 2 3 4 --out-dir "$OUT")
declare -A SETTING=([plain]="--epochs 20" [fb]="--epochs 100 --noise 0.5 --fresh-pairs")

# train <features root> <name> <setting> <extra args (quoted as one)> <families...>: 5 seeds, skipped when the last seed exists
train() {
  local root=$1 name=$2 setting=$3 extra=$4; shift 4
  if [ -f "$OUT/preds_${name}_4.csv" ]; then echo "--- skip $name (done)"; return; fi
  echo "=== train $name ($setting $extra): $(date)"
  # shellcheck disable=SC2086
  "$PY" -I scripts/models/train_pair_mlp.py "${COMMON[@]}" --features-root "$root" ${SETTING[$setting]} $extra --features "$@" --name "$name"
}

if has a2; then
  for ch in product diff; do
    for setting in plain fb; do
      sfx=$([ "$setting" = fb ] && echo _fb || echo "")
      train features "dino${sfx}_$ch" "$setting" "--channels $ch" dino
      train features "dino_clip${sfx}_$ch" "$setting" "--channels $ch" dino clip
      train features "qwen${sfx}_$ch" "$setting" "--channels $ch" qwen
    done
  done
fi

if has gray; then
  for fam in dino clip_full; do
    echo "=== extract $fam gray: $(date)"
    "$PY" -I scripts/features/extract_features.py --pairs data/pairs.csv --frames frames --model "$fam" \
      --model-path "/home/jerry/models/$([ "$fam" = dino ] && echo dino-vitb16 || echo clip-vit-base-patch16)" \
      --out-dir "features_gray/$fam" --gray 2>&1 | grep -v -i "warn\|Loading weights"
    "$PY" -I scripts/features/check_features.py --features-dir "features_gray/$fam" --pairs data/pairs.csv --all | tail -3
  done
fi

if has b4; then
  "$PY" -I scripts/models/make_baseline_preds.py --pairs data/pairs.csv --hist data/pair_hist.csv --features-root features_gray \
    --cos-families dino clip_full --out-dir "$OUT/gray"
  for fam in dino clip_full; do
    train features "${fam}_fb_t13" fb "--score-on gray=features_gray" "$fam"  # color-trained, also scored on gray frames
    train features_gray "${fam}_fb_gray" fb "" "$fam"                         # retrained on gray frames
  done
fi

D3_GROUPS=(person structure nature objects)
if has seg; then
  echo "=== segment: $(date)"
  MIOPEN_FIND_MODE=FAST "$PY" -I scripts/blackout/segment_regions.py --pairs data/pairs.csv --frames frames --model /home/jerry/models/segformer-b2-ade \
    --out-dir data/regions 2>&1 | grep -v -i "warn\|Loading weights"
fi

if has d3x; then
  for g in "${D3_GROUPS[@]}"; do
    for shift in "" _shift; do
      echo "=== extract dino seg_$g$shift: $(date)"
      "$PY" -I scripts/features/extract_features.py --pairs data/pairs.csv --frames frames --model dino --model-path /home/jerry/models/dino-vitb16 \
        --out-dir "features_seg_$g$shift/dino" --mask-regions data/regions --region "$g" ${shift:+--region-shift} 2>&1 | grep -v -i "warn\|Loading weights"
      "$PY" -I scripts/features/check_features.py --features-dir "features_seg_$g$shift/dino" --pairs data/pairs.csv --all | tail -2
    done
  done
fi

if has d3; then
  on=()
  for g in "${D3_GROUPS[@]}"; do on+=("seg_$g=features_seg_$g" "seg_${g}_shift=features_seg_${g}_shift"); done
  train features dino_fb_d3 fb "--score-on ${on[*]}" dino  # trained on original frames, scored on every condition
  for g in "${D3_GROUPS[@]}"; do
    for shift in "" _shift; do train "features_seg_$g$shift" "dino_fb_d3_seg_$g$shift" fb "" dino; done  # retrained per condition
  done
fi
