#!/usr/bin/env bash
# Task 11 follow-ups. Resumable (extraction skips finished movies, training skips finished models).
#
# Usage:   scripts/pipelines/run_followups.sh [clip] [clip_blackout] [clip_eval]
#   clip           CLIP on the full frame (no center crop, squashed to 224x224 like DINO) -> features/clip_full, cosine score files
#                  for clip and clip_full, then MLPs (plain and _fb, 5 seeds) for clip_full and dino+clip_full -> results/task11/
#   clip_blackout  the six task 8b blackout modes for clip_full (extract + pretrained/retrained MLPs), via run_blackout_area_matched.sh -> results/task8b/
#   clip_eval      paired test comparisons full frame minus crop (evaluate.py, detector-box slices) -> results/task11/eval_clipfull_*.csv
# One GPU job at a time, memory capped at 50% inside every script.
set -euo pipefail
cd "$(dirname "$0")/../.."
PY="${PY:-$HOME/miniconda3/envs/movienet/bin/python}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
STEPS=("$@")
[ ${#STEPS[@]} -eq 0 ] && STEPS=(clip clip_blackout clip_eval)
has() { [[ " ${STEPS[*]} " == *" $1 "* ]]; }
OUT=results/task11
mkdir -p "$OUT"
# trainer defaults are the frozen task 6 setting (hidden 256, dropout 0.5, lr 1e-4, wd 0.1, batch 256)
COMMON=(--pairs data/pairs.csv --features-root features --seeds 0 1 2 3 4 --out-dir "$OUT")
declare -A SETTING=([plain]="--epochs 20" [fb]="--epochs 100 --noise 0.5 --fresh-pairs")
MODES="person person_shift largest largest_shift keep keep_shift"

# train <name> <setting> <families...>: 5 seeds, skipped when the last seed's predictions exist
train() {
  local name=$1 setting=$2; shift 2
  if [ -f "$OUT/preds_${name}_4.csv" ]; then echo "--- skip $name (done)"; return; fi
  echo "=== train $name ($setting): $(date)"
  # shellcheck disable=SC2086
  "$PY" -I scripts/models/train_pair_mlp.py "${COMMON[@]}" ${SETTING[$setting]} --features "$@" --name "$name"
}

if has clip; then
  echo "=== extract clip_full: $(date)"
  "$PY" -I scripts/features/extract_features.py --pairs data/pairs.csv --frames frames --model clip_full \
    --model-path /home/jerry/models/clip-vit-base-patch16 --out-dir features/clip_full 2>&1 | grep -v -i "warn\|Loading weights"
  "$PY" -I scripts/features/check_features.py --features-dir features/clip_full --pairs data/pairs.csv --all | tail -3
  "$PY" -I scripts/models/make_baseline_preds.py --pairs data/pairs.csv --hist data/pair_hist.csv --features-root features \
    --cos-families clip clip_full --out-dir "$OUT"
  train clip_full plain clip_full
  train clip_full_fb fb clip_full
  train dino_clip_full plain dino clip_full
  train dino_clip_full_fb fb dino clip_full
fi

if has clip_blackout; then
  XFAMS=clip_full XMODES="$MODES" TFAMS=clip_full scripts/pipelines/run_blackout_area_matched.sh extract train
fi

if has clip_eval; then
  # one run per comparison so each paired difference is full frame minus its own crop version (same pairs, same resamples)
  declare -A FULL=([cos]="$OUT/preds_base_clip_full_cos.csv" [plain]="$OUT/preds_clip_full_?.csv" [fb]="$OUT/preds_clip_full_fb_?.csv"
                   [dc_plain]="$OUT/preds_dino_clip_full_?.csv" [dc_fb]="$OUT/preds_dino_clip_full_fb_?.csv")
  declare -A CROP=([cos]="$OUT/preds_base_clip_cos.csv" [plain]="results/preds_clip_?.csv" [fb]="results/preds_clip_fb_?.csv"
                   [dc_plain]="results/preds_dino_clip_?.csv" [dc_fb]="results/preds_dino_clip_fb_?.csv")
  for k in cos plain fb dc_plain dc_fb; do
    out="$OUT/eval_clipfull_${k}_test.csv"
    if [ -f "$out" ]; then echo "--- skip $out (done)"; continue; fi
    echo "=== eval $k: $(date)"
    "$PY" -I scripts/evaluation/evaluate.py --pairs data/pairs.csv --hist data/pair_hist.csv --slices data/pair_slices_det.csv \
      --models "crop=${CROP[$k]}" "full=${FULL[$k]}" --ref crop --diff-all --out "$out"
  done
fi

# lcurve: learning curve, DINO, DINO+CLIP, Qwen, plain and _fb, on 25% and 50% of the 190 train movies (nested subsets, 3 subset
# seeds, 5 training seeds each; 100% = the task 6 runs) -> results/task11/preds_<fam>[_fb]_lc<pct>s<subset>_*.csv. Run it by name.
if has lcurve; then
  for fam in dino "dino clip" qwen; do
    for setting in plain fb; do
      for pct in 25 50; do
        for sub in 0 1 2; do
          suffix=""; [ "$setting" = fb ] && suffix="_fb"
          name="${fam// /_}${suffix}_lc${pct}s${sub}"
          frac=$(awk "BEGIN{print $pct/100}")
          if [ -f "$OUT/preds_${name}_4.csv" ]; then echo "--- skip $name (done)"; continue; fi
          echo "=== train $name: $(date)"
          # shellcheck disable=SC2086
          "$PY" -I scripts/models/train_pair_mlp.py "${COMMON[@]}" ${SETTING[$setting]} --features $fam --name "$name" \
            --train-frac "$frac" --subset-seed "$sub"
        done
      done
    done
  done
fi

# kf: all 3 keyframes per shot. DINO and CLIP on img_0 and img_2 (features_kf0/, features_kf2/), mean of the three normalized keyframe
# features (features_kf3/), MLPs plain and _fb for dino and dino+clip, cosine, then paired test comparisons against img_1 only.
# lowres: DINO and CLIP on frames shrunk to 0.5 and 0.25 first (features_lr50/, features_lr25/), the same models and comparisons.
# Run them by name (scripts/pipelines/run_followups.sh kf lowres).
train_on() {  # train_on <features root> <name> <setting> <families...>  (argparse keeps the last --features-root)
  local root=$1 name=$2 setting=$3; shift 3
  if [ -f "$OUT/preds_${name}_4.csv" ]; then echo "--- skip $name (done)"; return; fi
  echo "=== train $name ($setting, $root): $(date)"
  # shellcheck disable=SC2086
  "$PY" -I scripts/models/train_pair_mlp.py "${COMMON[@]}" ${SETTING[$setting]} --features-root "$root" --features "$@" --name "$name"
}
extract_variant() {  # extract_variant <family> <out root> <extra extract_features args...>
  local fam=$1 root=$2; shift 2
  echo "=== extract $fam -> $root ($*): $(date)"
  "$PY" -I scripts/features/extract_features.py --pairs data/pairs.csv --frames frames --model "$fam" \
    --model-path "/home/jerry/models/$([ "$fam" = dino ] && echo dino-vitb16 || echo clip-vit-base-patch16)" --out-dir "$root/$fam" "$@" \
    2>&1 | grep -v -i "warn\|Loading weights"
}
# eval_variant <tag> <ref spec> <name=spec>...: evaluate.py on test, paired differences against the ref (img_1, full resolution)
eval_variant() {
  local tag=$1 ref=$2 s; shift 2
  # quote globs at the call site: unquoted, bash expands the ref glob and ref silently becomes seed 0 only
  for s in "$@"; do [[ $s == *=* ]] || { echo "eval_variant $tag: '$s' is not name=spec (unquoted glob?)" >&2; exit 1; }; done
  local out="$OUT/eval_${tag}_test.csv"
  if [ -f "$out" ]; then echo "--- skip $out (done)"; return; fi
  echo "=== eval $tag: $(date)"
  "$PY" -I scripts/evaluation/evaluate.py --pairs data/pairs.csv --hist data/pair_hist.csv --slices data/pair_slices_det.csv \
    --models "ref=$ref" "$@" --ref ref --diff-all --out "$out"
}

if has kf; then
  for fam in dino clip; do
    extract_variant "$fam" features_kf0 --keyframe 0
    extract_variant "$fam" features_kf2 --keyframe 2
    "$PY" -I scripts/features/mean_keyframes.py --dirs "features_kf0/$fam" "features/$fam" "features_kf2/$fam" --out "features_kf3/$fam"
  done
  "$PY" -I scripts/models/make_baseline_preds.py --pairs data/pairs.csv --hist data/pair_hist.csv --features-root features_kf3 \
    --cos-families dino clip --out-dir "$OUT/kf3"
  train_on features_kf3 dino_kf3 plain dino
  train_on features_kf3 dino_kf3_fb fb dino
  train_on features_kf3 dino_clip_kf3 plain dino clip
  train_on features_kf3 dino_clip_kf3_fb fb dino clip
  eval_variant kf3_cos "results/preds_base_dino_cos.csv" "kf3=$OUT/kf3/preds_base_dino_cos.csv"
  eval_variant kf3_dino "results/preds_dino_?.csv" "kf3=$OUT/preds_dino_kf3_?.csv"
  eval_variant kf3_dino_fb "results/preds_dino_fb_?.csv" "kf3=$OUT/preds_dino_kf3_fb_?.csv"
  eval_variant kf3_dino_clip "results/preds_dino_clip_?.csv" "kf3=$OUT/preds_dino_clip_kf3_?.csv"
  eval_variant kf3_dino_clip_fb "results/preds_dino_clip_fb_?.csv" "kf3=$OUT/preds_dino_clip_kf3_fb_?.csv"
fi

if has lowres; then
  for pct in 50 25; do
    for fam in dino clip; do
      extract_variant "$fam" "features_lr$pct" --downscale "$(awk "BEGIN{print $pct/100}")"
    done
    "$PY" -I scripts/models/make_baseline_preds.py --pairs data/pairs.csv --hist data/pair_hist.csv --features-root "features_lr$pct" \
      --cos-families dino --out-dir "$OUT/lr$pct"
    train_on "features_lr$pct" "dino_lr$pct" plain dino
    train_on "features_lr$pct" "dino_lr${pct}_fb" fb dino
    train_on "features_lr$pct" "dino_clip_lr$pct" plain dino clip
    train_on "features_lr$pct" "dino_clip_lr${pct}_fb" fb dino clip
  done
  eval_variant lr_cos "results/preds_base_dino_cos.csv" "lr50=$OUT/lr50/preds_base_dino_cos.csv" "lr25=$OUT/lr25/preds_base_dino_cos.csv"
  eval_variant lr_dino "results/preds_dino_?.csv" "lr50=$OUT/preds_dino_lr50_?.csv" "lr25=$OUT/preds_dino_lr25_?.csv"
  eval_variant lr_dino_fb "results/preds_dino_fb_?.csv" "lr50=$OUT/preds_dino_lr50_fb_?.csv" "lr25=$OUT/preds_dino_lr25_fb_?.csv"
  eval_variant lr_dino_clip "results/preds_dino_clip_?.csv" "lr50=$OUT/preds_dino_clip_lr50_?.csv" "lr25=$OUT/preds_dino_clip_lr25_?.csv"
  eval_variant lr_dino_clip_fb "results/preds_dino_clip_fb_?.csv" "lr50=$OUT/preds_dino_clip_lr50_fb_?.csv" "lr25=$OUT/preds_dino_clip_lr25_fb_?.csv"
fi

# alltrain: features for EVERY labeled, non-dark shot of the train movies (data/train_shots.csv from build_retrieval_pool.py
# --split train --drop-dark), so fallback (b) fresh pairs also draw shots that are in no pairs.csv row. Train movies are extracted
# into features_alltrain/<fam>/, val and test movies are symlinks to the features/ caches (identical eval features). Then _fb MLPs
# with --pool-shots, compared paired with the task 6 _fb runs. alltrain_qwen: the same for Qwen (about 2 h of extraction, own step).
link_eval_movies() {  # link_eval_movies <family>: val/test caches of features/ into features_alltrain/
  local fam=$1 f
  local train_ids; train_ids=$(cut -d, -f1 data/train_shots.csv | tail -n +2 | sort -u)
  for f in features/"$fam"/tt*.npy; do
    grep -qx "$(basename "$f" | cut -d. -f1)" <<< "$train_ids" || ln -sfn "../../$f" "features_alltrain/$fam/$(basename "$f")"
  done
  "$PY" -I scripts/features/check_features.py --features-dir "features_alltrain/$fam" --pairs data/pairs.csv --all | tail -3
}
alltrain_fam() {  # alltrain_fam <family> <model path> <batch size>
  local fam=$1
  echo "=== extract $fam -> features_alltrain (all train shots): $(date)"
  "$PY" -I scripts/features/extract_features.py --pairs data/train_shots.csv --frames frames --model "$fam" --model-path "$2" \
    --out-dir "features_alltrain/$fam" --batch-size "$3" 2>&1 | grep -v -i "warn\|Loading weights\|output = func"
  link_eval_movies "$fam"
}
POOL=(--pool-shots data/train_shots.csv)  # passed after the families: argparse ends the --features list at the next option
if has alltrain; then
  alltrain_fam dino /home/jerry/models/dino-vitb16 128
  alltrain_fam clip /home/jerry/models/clip-vit-base-patch16 128
  train_on features_alltrain dino_fb_all fb dino "${POOL[@]}"
  train_on features_alltrain dino_clip_fb_all fb dino clip "${POOL[@]}"
  eval_variant alltrain_dino_fb "results/preds_dino_fb_?.csv" "all=$OUT/preds_dino_fb_all_?.csv"
  eval_variant alltrain_dino_clip_fb "results/preds_dino_clip_fb_?.csv" "all=$OUT/preds_dino_clip_fb_all_?.csv"
fi
if has alltrain_qwen; then
  alltrain_fam qwen /home/jerry/models/Qwen3-VL-Embedding-2B 32
  train_on features_alltrain qwen_fb_all fb qwen "${POOL[@]}"
  eval_variant alltrain_qwen_fb "results/preds_qwen_fb_?.csv" "all=$OUT/preds_qwen_fb_all_?.csv"
fi

# kf_qwen0, kf_qwen2: Qwen3-VL-Embedding on img_0 / img_2 into features_kf0/qwen, features_kf2/qwen (about 1.2 h each, one background
# call each). kf_qwen: mean of the three Qwen keyframes (features_kf3/qwen), MLPs plain and _fb, paired test comparisons against img_1.
qwen_keyframe() {  # qwen_keyframe <0|2>
  echo "=== extract qwen -> features_kf$1 (--keyframe $1): $(date)"
  "$PY" -I scripts/features/extract_features.py --pairs data/pairs.csv --frames frames --model qwen --model-path /home/jerry/models/Qwen3-VL-Embedding-2B \
    --out-dir "features_kf$1/qwen" --batch-size 32 --keyframe "$1" 2>&1 | grep -v -i "warn\|Loading weights\|output = func"
}
if has kf_qwen0; then qwen_keyframe 0; fi
if has kf_qwen2; then qwen_keyframe 2; fi
if has kf_qwen; then
  "$PY" -I scripts/features/mean_keyframes.py --dirs features_kf0/qwen features/qwen features_kf2/qwen --out features_kf3/qwen
  train_on features_kf3 qwen_kf3 plain qwen
  train_on features_kf3 qwen_kf3_fb fb qwen
  eval_variant kf3_qwen "results/preds_qwen_?.csv" "kf3=$OUT/preds_qwen_kf3_?.csv"
  eval_variant kf3_qwen_fb "results/preds_qwen_fb_?.csv" "kf3=$OUT/preds_qwen_kf3_fb_?.csv"
fi
