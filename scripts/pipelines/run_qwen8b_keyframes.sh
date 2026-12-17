#!/usr/bin/env bash
# Task 15 item 2: Qwen3-VL-Embedding-8B (own int8 g32 weights) on three keyframes, as the 2B in task 11 (`run_followups.sh kf_qwen*`):
# img_0 and img_2 extracted like img_1 (`run_qwen8b.sh` extract), mean of the three L2-normalized keyframe features (mean_keyframes.py),
# `_fb` MLP (frozen task 6 setting) on the mean, then the task 14 three-keyframe table with the 8B added (reference VLM 4B on three keyframes),
# and the same set with the 8B as reference. The 8B val rule passed before (results/qwen8b/decision.txt), so test is scored.
# Steps (one GPU step per background call, each under 2 h, extraction resumable per movie):
#   x0train x0val x0test x2train x2val x2test   extract keyframe 0 / 2 for one split (train about 1.5 h, val and test about 0.5 h)
#   mean     features_kf3/qwen8b = mean of features_kf0/qwen8b, features/qwen8b, features_kf2/qwen8b
#   train    `_fb` MLP on features_kf3, 5 seeds -> results/qwen8b/preds_qwen8b_kf3_fb_?.csv
#   eval     three-keyframe test table (ref VLM 4B and ref 8B, paired CIs) and val diagnostics -> results/qwen8b/eval_kf3_*.csv
#   ens      user decision 2026-12-05: the reported ensemble uses the 8B in place of the 2B. further_c1.py unchanged on a symlink root
#            (results/qwen8b/root = the DINOv3 shadow root with qwen_fb -> 8B), img_1 and three keyframes, then evaluate.py on the new
#            ensembles -> results/qwen8b/ens/, eval_ens8b_{img1,kf3}_test.csv (paired against the VLM 4B and the 2B ensemble)
set -euo pipefail
cd "$(dirname "$0")/../.."
PY=/home/jerry/miniconda3/envs/movienet/bin/python
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
OUT=results/qwen8b T=results/task14 E=results/task14/v3/task11 V3=results/task14/v3
grep -q '^PASS' "$OUT/decision.txt" || { echo "8B val rule has not passed: stop"; exit 1; }

extract() {  # extract <keyframe> <split>: the same call as run_qwen8b.sh extract, on another keyframe
  echo "=== extract qwen8b keyframe $1, $2: $(date)"
  "$PY" -I scripts/features/extract_features.py --pairs data/pairs.csv --frames frames --model qwen --model-path /home/jerry/models/Qwen3-VL-Embedding-8B \
    --int8-group 32 --batch-size 32 --vram-frac 0.7 --keyframe "$1" --out-dir "features_kf$1/qwen8b" --splits "$2" \
    2>&1 | grep --line-buffered -v -i "warn\|Loading weights\|output = func"
}
ev() {  # ev <out csv> <split> <ref> <extra flags, one string>: the task 14 three-keyframe set plus the 8B
  [ -f "$1" ] && { echo "--- skip $1 (done)"; return; }
  # shellcheck disable=SC2086
  "$PY" -I scripts/evaluation/evaluate.py --pairs data/pairs.csv --hist data/pair_hist.csv --slices data/pair_slices_det.csv --split "$2" --ref "$3" $4 --out "$1" \
    --models "qwen8b_fb_kf3=$OUT/preds_qwen8b_kf3_fb_?.csv" "vlm4b_kf3=$T/preds_base_vlm4b_kf3.csv" \
    "dinov3_clip_fb_kf3=$E/preds_dinov3_clip_kf3_fb_?.csv" "dinov3_fb_kf3=$E/preds_dinov3_kf3_fb_?.csv" \
    "qwen_fb_kf3=results/task11/preds_qwen_kf3_fb_?.csv" "clip_full_fb_kf3=$T/preds_clip_full_kf3_fb_?.csv" \
    "dinov3_cos_kf3=$E/kf3/preds_base_dinov3_cos.csv" "hist_kf3=$T/preds_base_hist.csv" "ens3_vlm4b_kf3=$V3/ens/preds_ens_ens3_vlm4b_kf3.csv" \
    2>&1 | grep "wrote"
}

for step in "$@"; do
  case $step in
    x[02]train|x[02]val|x[02]test) extract "${step:1:1}" "${step:2}" ;;
    mean) "$PY" -I scripts/features/mean_keyframes.py --dirs features_kf0/qwen8b features/qwen8b features_kf2/qwen8b --out features_kf3/qwen8b ;;
    train)
      if [ -f "$OUT/preds_qwen8b_kf3_fb_4.csv" ]; then echo "--- skip qwen8b_kf3_fb (done)"; continue; fi
      "$PY" -I scripts/models/train_pair_mlp.py --pairs data/pairs.csv --features-root features_kf3 --features qwen8b --seeds 0 1 2 3 4 \
        --out-dir "$OUT" --epochs 100 --noise 0.5 --fresh-pairs --name qwen8b_kf3_fb 2>&1 | grep -v "^ep " ;;
    eval)
      ev "$OUT/eval_kf3_test.csv" test vlm4b_kf3 --diff-all
      ev "$OUT/eval_kf3_test_ref8b.csv" test qwen8b_fb_kf3 --diff-all
      ev "$OUT/eval_kf3_val.csv" val vlm4b_kf3 "--boot 0"
      # one against three keyframes for the 8B (as results/task14/v3/eval/eval_kf3_*.csv for the other scorers)
      o="$OUT/eval_kf_qwen8b_fb_test.csv"
      [ -f "$o" ] || "$PY" -I scripts/evaluation/evaluate.py --pairs data/pairs.csv --hist data/pair_hist.csv --slices data/pair_slices_det.csv --ref one --diff-all \
        --out "$o" --models "one=$OUT/preds_qwen8b_fb_?.csv" "three=$OUT/preds_qwen8b_kf3_fb_?.csv" 2>&1 | grep "wrote"
      # val diagnostics of the ensembles with the 8B (written by the ens step), on the VLM 4B's val pairs
      for k in img1 kf3; do
        sfx=""; [ $k = kf3 ] && sfx=_kf3
        o="$OUT/eval_ens8b_${k}_val.csv"
        [ -f "$OUT/ens/preds_ens_ens3_vlm4b$sfx.csv" ] && [ ! -f "$o" ] && "$PY" -I scripts/evaluation/evaluate.py --pairs data/pairs.csv --hist data/pair_hist.csv \
          --slices data/pair_slices_det.csv --split val --boot 0 --ref ens3_8b --out "$o" \
          --models "ens3_8b=$OUT/ens/preds_ens_ens3_vlm4b$sfx.csv" "ens3_2b=$V3/ens/preds_ens_ens3_vlm4b$sfx.csv" 2>&1 | grep "wrote"
      done ;;
    ens)
      R=$OUT/root
      "$PY" -I scripts/pipelines/v3_shadow.py --root . --out "$V3/root"
      rm -rf "$R" && cp -a "$V3/root" "$R"  # links only (absolute targets); the four qwen_fb sets below now point at the 8B
      for i in 0 1 2 3 4; do
        ln -sfn "$PWD/$OUT/preds_qwen8b_fb_$i.csv" "$R/results/preds_qwen_fb_$i.csv"
        ln -sfn "$PWD/$OUT/preds_qwen8b_kf3_fb_$i.csv" "$R/results/task11/preds_qwen_kf3_fb_$i.csv"
      done
      mkdir -p "$OUT/ens"
      "$PY" -I scripts/analysis/further_c1.py --root "$R" --vlm vlm4b --preds-dir "$OUT/ens" --out "$OUT/ens/further_c1_vlm4b_8b.md" 2>&1 | tail -1
      "$PY" -I scripts/analysis/further_c1.py --root "$R" --vlm vlm4b --suffix _kf3 --preds-dir "$OUT/ens" --out "$OUT/ens/further_c1_vlm4b_kf3_8b.md" 2>&1 | tail -1
      for f in "$OUT/ens/further_c1_vlm4b_8b.md" "$OUT/ens/further_c1_vlm4b_kf3_8b.md"; do  # the C1 tables say qwen_fb / dino_clip_fb: name what they are here
        note='**Task 15 note:** run on `results/qwen8b/root`, where `qwen_fb` is MLP Qwen3-VL-Embedding-8B `_fb` and `dino_clip_fb` / `dino_fb` are DINOv3+CLIP / DINOv3 `_fb` (`scripts/pipelines/run_qwen8b_keyframes.sh ens`).'
        { head -n 1 "$f"; printf '\n%s\n' "$note"; tail -n +2 "$f"; } > "$f.tmp" && mv "$f.tmp" "$f"
      done
      for k in img1 kf3; do
        sfx=""; [ $k = kf3 ] && sfx=_kf3
        o="$OUT/eval_ens8b_${k}_test.csv"
        [ -f "$o" ] && { echo "--- skip $o (done)"; continue; }
        vlm=results/preds_base_vlm4b.csv; [ $k = kf3 ] && vlm=$T/preds_base_vlm4b_kf3.csv
        "$PY" -I scripts/evaluation/evaluate.py --pairs data/pairs.csv --hist data/pair_hist.csv --slices data/pair_slices_det.csv --ref ens3_8b --diff-all --out "$o" \
          --models "ens3_8b=$OUT/ens/preds_ens_ens3_vlm4b$sfx.csv" "ens3_2b=$V3/ens/preds_ens_ens3_vlm4b$sfx.csv" "vlm4b=$vlm" 2>&1 | grep "wrote"
      done ;;
    *) echo "unknown step $step"; exit 1 ;;
  esac
done
