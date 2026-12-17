#!/usr/bin/env bash
# Task 14: three keyframes for the headline comparison, and DINOv3 as an extra feature family.
# Usage:   scripts/pipelines/run_dinov3_keyframes.sh kf3x | vlm0 | vlm2 | kf3eval | dinov3 | d3clip | d3clip_train | d3dinoclip_train | d3v3 | d3v3_train
#          (one step per background call, each under two hours)
#   kf3x     CLIP full frame on keyframes 0 and 2, mean of three keyframes, `_fb` MLP; histogram on the mean of three keyframe histograms (CPU)
#   vlm0     Qwen3-VL-4B zero-shot on the keyframe-0 frames of both shots (same 37,268 pairs, prompt and score as the img_1 run)
#   vlm2     the same on keyframe 2
#   kf3eval  VLM score = mean of its three keyframe scores; combiner refit on val; headline table on three keyframes; one vs three per scorer
#   dinov3   DINOv3 ViT-B/16 features (img_1), cosine baseline, `_fb` MLPs on DINOv3 and DINOv3+CLIP, compared with DINO v1
#   d3clip           task 13 D3 for CLIP full frame: 8 region-masked extractions (task 13 SegFormer maps reused), about 80 min
#   d3clip_train     CLIP full `_fb`: trained on original frames and scored on every condition, then retrained per condition (9 models), report
#   d3dinoclip_train the same for DINO+CLIP full (needs d3clip; DINO masked features exist from task 13)
#   d3v3, d3v3_train D3 for DINOv3 (needs dinov3): ONLY if DINOv3 replaces DINO v1 after the val rule and the user says so
# Resumable: extraction skips finished movies, training skips finished models, VLM scoring skips scored pairs, evals skip existing files.
# MLP and cosine three-keyframe runs for DINO, DINO+CLIP and Qwen exist from task 11 (results/task11/*kf3*).
set -euo pipefail
cd "$(dirname "$0")/../.."
PY="${PY:-$HOME/miniconda3/envs/movienet/bin/python}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
STEPS=("$@")
has() { [[ " ${STEPS[*]} " == *" $1 "* ]]; }
OUT=results/task14
mkdir -p "$OUT"
COMMON=(--pairs data/pairs.csv --features-root features --seeds 0 1 2 3 4 --out-dir "$OUT")
declare -A SETTING=([plain]="--epochs 20" [fb]="--epochs 100 --noise 0.5 --fresh-pairs")

train_on() {  # train_on <features root> <name> <setting> <extra trainer args> <families...>  (argparse keeps the last --features-root)
  local root=$1 name=$2 setting=$3 extra=$4; shift 4
  if [ -f "$OUT/preds_${name}_4.csv" ]; then echo "--- skip $name (done)"; return; fi
  echo "=== train $name ($setting, $root): $(date)"
  # shellcheck disable=SC2086
  "$PY" -I scripts/models/train_pair_mlp.py "${COMMON[@]}" ${SETTING[$setting]} $extra --features-root "$root" --features "$@" --name "$name"
}
extract() {  # extract <model> <model dir under /home/jerry/models> <out dir> <extra extract_features args...>
  local model=$1 mdir=$2 out=$3; shift 3
  echo "=== extract $model -> $out ($*): $(date)"
  "$PY" -I scripts/features/extract_features.py --pairs data/pairs.csv --frames frames --model "$model" --model-path "/home/jerry/models/$mdir" \
    --out-dir "$out" "$@" 2>&1 | grep -v -i "warn\|Loading weights"
  "$PY" -I scripts/features/check_features.py --features-dir "$out" --pairs data/pairs.csv --all | tail -2
}
evaluate() {  # evaluate <out csv> <ref name> <name=spec>...  (test, paired differences against ref on every slice)
  local out=$1 ref=$2; shift 2
  for s in "$@"; do [[ $s == *=* ]] || { echo "evaluate: '$s' is not name=spec (unquoted glob?)" >&2; exit 1; }; done
  if [ -f "$out" ]; then echo "--- skip $out (done)"; return; fi
  echo "=== eval $out: $(date)"
  "$PY" -I scripts/evaluation/evaluate.py --pairs data/pairs.csv --hist data/pair_hist.csv --slices data/pair_slices_det.csv \
    --models "$@" --ref "$ref" --diff-all --out "$out"
}
D3_GROUPS=(person structure nature objects)  # region groups of segment_regions.py, as in run_further_analysis.sh
d3_extract() {  # d3_extract <model> <model dir>: one masked extraction per group and its moved-mask control, into features_seg_<g>[_shift]/<model>
  for g in "${D3_GROUPS[@]}"; do
    for shift in "" _shift; do
      extract "$1" "$2" "features_seg_$g$shift/$1" --mask-regions data/regions --region "$g" ${shift:+--region-shift}
    done
  done
}
d3_train() {  # d3_train <name> <families...>: as run_further_analysis.sh d3 (trained on original frames and scored on every condition, then retrained per condition)
  local name=$1; shift
  local on=() g shift
  for g in "${D3_GROUPS[@]}"; do on+=("seg_$g=features_seg_$g" "seg_${g}_shift=features_seg_${g}_shift"); done
  train_on features "$name" fb "--score-on ${on[*]}" "$@"
  for g in "${D3_GROUPS[@]}"; do
    for shift in "" _shift; do train_on "features_seg_$g$shift" "${name}_seg_$g$shift" fb "" "$@"; done
  done
}
d3_report() {  # d3_report <name> <label>
  [ -f "$OUT/further_d3_$1.md" ] || "$PY" -I scripts/analysis/further_d3.py --root . --preds "$OUT/preds_$1" --label "$2" --out "$OUT/further_d3_$1.md"
}
vlm() {  # vlm <keyframe>: the 4B at the raised cap (13.0 GB total VRAM measured on 2026-12-03; no other GPU job beside it)
  echo "=== vlm4b keyframe $1: $(date)"
  "$PY" -I scripts/models/vlm_baseline.py score --pairs data/pairs.csv --subsample data/vlm_subsample.csv --frames frames \
    --model /home/jerry/models/Qwen3-VL-4B-Instruct --vram-frac 0.75 --keyframe "$1" --scores "$OUT/vlm4b_scores_kf$1.csv" \
    2>&1 | grep -v -i "warn\|Loading weights"
}

if has kf3x; then
  extract clip_full clip-vit-base-patch16 features_kf0/clip_full --keyframe 0
  extract clip_full clip-vit-base-patch16 features_kf2/clip_full --keyframe 2
  "$PY" -I scripts/features/mean_keyframes.py --dirs features_kf0/clip_full features/clip_full features_kf2/clip_full --out features_kf3/clip_full
  train_on features_kf3 clip_full_kf3_fb fb "" clip_full
  if [ ! -f data/pair_hist_kf3.csv ]; then
    echo "=== histogram, three keyframes: $(date)"
    "$PY" -I scripts/data/pair_hist.py --pairs data/pairs.csv --frames frames --out data/pair_hist_kf3.csv --keyframes 0 1 2
  fi
fi

if has vlm0; then vlm 0; fi
if has vlm2; then vlm 2; fi

if has kf3eval; then
  # VLM: mean over the three same-index keyframe pairs; histogram: mean histogram per shot (the cosine file it also writes is the task 11 one)
  "$PY" -I scripts/models/make_baseline_preds.py --pairs data/pairs.csv --hist data/pair_hist_kf3.csv --features-root features_kf3 \
    --vlm results/vlm4b_scores.csv "$OUT/vlm4b_scores_kf0.csv" "$OUT/vlm4b_scores_kf2.csv" --vlm-name vlm4b_kf3 --out-dir "$OUT"
  "$PY" -I scripts/analysis/further_c1.py --root . --vlm vlm4b --suffix _kf3 --out "$OUT/further_c1_vlm4b_kf3.md" --preds-dir "$OUT"
  KF3=("hist_kf3=$OUT/preds_base_hist.csv" "dino_cos_kf3=results/task11/kf3/preds_base_dino_cos.csv"
       "vlm4b_kf3=$OUT/preds_base_vlm4b_kf3.csv" "clip_full_fb_kf3=$OUT/preds_clip_full_kf3_fb_?.csv"
       "dino_fb_kf3=results/task11/preds_dino_kf3_fb_?.csv" "dino_clip_fb_kf3=results/task11/preds_dino_clip_kf3_fb_?.csv"
       "qwen_fb_kf3=results/task11/preds_qwen_kf3_fb_?.csv" "ens3_vlm4b_kf3=$OUT/preds_ens_ens3_vlm4b_kf3.csv")
  evaluate "$OUT/eval_kf3_test.csv" vlm4b_kf3 "${KF3[@]}"
  [ -f "$OUT/eval_kf3_val.csv" ] || "$PY" -I scripts/evaluation/evaluate.py --pairs data/pairs.csv --hist data/pair_hist.csv \
    --slices data/pair_slices_det.csv --models "${KF3[@]}" --split val --boot 0 --out "$OUT/eval_kf3_val.csv"
  # one keyframe against three, per scorer not covered by task 11 (identical pairs)
  evaluate "$OUT/eval_kf_hist_test.csv" one "one=results/preds_base_hist.csv" "three=$OUT/preds_base_hist.csv"
  evaluate "$OUT/eval_kf_clip_full_fb_test.csv" one "one=results/task11/preds_clip_full_fb_?.csv" "three=$OUT/preds_clip_full_kf3_fb_?.csv"
  evaluate "$OUT/eval_kf_vlm4b_test.csv" one "one=results/preds_base_vlm4b.csv" "three=$OUT/preds_base_vlm4b_kf3.csv"
  evaluate "$OUT/eval_kf_ens3_test.csv" one "one=results/preds_ens_ens3_vlm4b.csv" "three=$OUT/preds_ens_ens3_vlm4b_kf3.csv"
fi

if has dinov3; then
  extract dinov3 dinov3-vitb16 features/dinov3
  "$PY" -I scripts/models/make_baseline_preds.py --pairs data/pairs.csv --hist data/pair_hist.csv --features-root features \
    --cos-families dinov3 --out-dir "$OUT"
  train_on features dinov3_fb fb "" dinov3
  train_on features dinov3_clip_fb fb "" dinov3 clip
  evaluate "$OUT/eval_dinov3_cos_test.csv" v1 "v1=results/preds_base_dino_cos.csv" "v3=$OUT/preds_base_dinov3_cos.csv"
  evaluate "$OUT/eval_dinov3_fb_test.csv" v1 "v1=results/preds_dino_fb_?.csv" "v3=$OUT/preds_dinov3_fb_?.csv"
  evaluate "$OUT/eval_dinov3_clip_fb_test.csv" v1 "v1=results/preds_dino_clip_fb_?.csv" "v3=$OUT/preds_dinov3_clip_fb_?.csv"
  [ -f "$OUT/eval_dinov3_val.csv" ] || "$PY" -I scripts/evaluation/evaluate.py --pairs data/pairs.csv --hist data/pair_hist.csv \
    --slices data/pair_slices_det.csv --models "dino_cos=results/preds_base_dino_cos.csv" "dinov3_cos=$OUT/preds_base_dinov3_cos.csv" \
    "dino_fb=results/preds_dino_fb_?.csv" "dinov3_fb=$OUT/preds_dinov3_fb_?.csv" "dino_clip_fb=results/preds_dino_clip_fb_?.csv" \
    "dinov3_clip_fb=$OUT/preds_dinov3_clip_fb_?.csv" --split val --boot 0 --out "$OUT/eval_dinov3_val.csv"
fi

if has d3clip; then d3_extract clip_full clip-vit-base-patch16; fi
if has d3clip_train; then d3_train clip_full_fb_d3 clip_full; d3_report clip_full_fb_d3 "CLIP full frame \`_fb\`"; fi
if has d3dinoclip_train; then d3_train dino_clip_full_fb_d3 dino clip_full; d3_report dino_clip_full_fb_d3 "DINO+CLIP full \`_fb\`"; fi
if has d3v3; then d3_extract dinov3 dinov3-vitb16; fi
if has d3v3_train; then d3_train dinov3_fb_d3 dinov3; d3_report dinov3_fb_d3 "DINOv3 \`_fb\`"; fi
