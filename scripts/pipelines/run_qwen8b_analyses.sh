#!/usr/bin/env bash
# Task 16: the Qwen3-VL-Embedding-8B `_fb` (own int8 g32 features, features/qwen8b) through the analyses the 2B went through.
# Same frozen settings as the 2B runs, nothing tuned on test. Outputs in results/qwen8b/t16/. Resumable (a step skips runs whose last seed exists).
# Steps (one GPU step per background call, each under 2 h):
#   center   `_fbc` (per-movie centering, transductive ablation), as run_dinov3_rerun.sh main
#   a2       channel ablation `--channels product|diff`, plain and `_fb`, as run_further_analysis.sh a2
#   t13      (CPU) task 13 A1 / B1 / B3 / C2 with the 8B in place of the 2B, on a symlink root (results/qwen8b/root13), outputs results/qwen8b/task13/
#   lcurve   learning curve, 25% and 50% of the train movies x 3 subset seeds, plain and `_fb`, as run_followups.sh lcurve
# Trainer jobs keep the default 50% cap (the 8B `_fb` runs fit it); steps that need more pass --vram-frac and are piloted first.
set -euo pipefail
cd "$(dirname "$0")/../.."
PY=/home/jerry/miniconda3/envs/movienet/bin/python
OUT=results/qwen8b/t16
mkdir -p "$OUT"
COMMON=(--pairs data/pairs.csv --features-root features --features qwen8b --seeds 0 1 2 3 4 --out-dir "$OUT")
declare -A SETTING=([plain]="--epochs 20" [fb]="--epochs 100 --noise 0.5 --fresh-pairs")

train() {  # train <name> <setting> <extra flags, one string>: skips when the last seed's predictions exist
  if [ -f "$OUT/preds_${1}_4.csv" ]; then echo "--- skip $1 (done)"; return; fi
  echo "=== train $1: $(date)"
  # shellcheck disable=SC2086
  "$PY" -I scripts/models/train_pair_mlp.py "${COMMON[@]}" ${SETTING[$2]} $3 --name "$1" 2>&1 | grep -v "^ep "
}

for step in "$@"; do
  case $step in
    center) train qwen8b_fbc fb "--center" ;;
    a2) for ch in product diff; do train "qwen8b_$ch" plain "--channels $ch"; train "qwen8b_fb_$ch" fb "--channels $ch"; done ;;
    lcurve)
      for setting in plain fb; do
        for pct in 25 50; do
          for sub in 0 1 2; do
            sfx=""; [ $setting = fb ] && sfx="_fb"
            train "qwen8b${sfx}_lc${pct}s${sub}" $setting "--train-frac $(awk "BEGIN{print $pct/100}") --subset-seed $sub"
          done
        done
      done ;;
    t13)
      # root13 = the DINOv3 shadow root (dino = DINOv3, `qwen_fb` = 8B, see run_qwen8b_keyframes.sh ens) with the other 2B Qwen inputs also pointed at the 8B,
      # so every `qwen*` row of the task 13 tables is the 8B (plain, _fb, _fbc, cosine)
      R=results/qwen8b/root13 O=results/qwen8b/task13
      rm -rf "$R" && cp -a results/qwen8b/root "$R" && mkdir -p "$O"
      for i in 0 1 2 3 4; do
        ln -sfn "$PWD/results/qwen8b/preds_qwen8b_$i.csv" "$R/results/preds_qwen_$i.csv"
        ln -sfn "$PWD/results/qwen8b/preds_qwen8b_fb_$i.csv" "$R/results/preds_qwen_fb_$i.csv"
        ln -sfn "$PWD/$OUT/preds_qwen8b_fbc_$i.csv" "$R/results/preds_qwen_fbc_$i.csv"
      done
      ln -sfn "$PWD/results/qwen8b/preds_base_qwen8b_cos.csv" "$R/results/task13/preds_base_qwen_cos.csv"
      for id in a1 b1 b3 c2; do
        [ -f "$O/further_$id.md" ] && { echo "--- skip $id (done)"; continue; }
        echo "=== further_$id: $(date)"
        "$PY" -I "scripts/analysis/further_$id.py" --root "$R" --out "$O/further_$id.md" 2>&1 | tail -2
      done ;;
    t13b)
      # A3, A4, B2, D1 on the same root13 (CPU): `qwen*` = the 8B; A3 reads the 8B features directly (family qwen8b, 4096-d)
      R=results/qwen8b/root13 O=results/qwen8b/task13
      [ -d "$R" ] || { echo "run the t13 step first"; exit 1; }
      [ -f "$O/further_a3.md" ] || "$PY" -I scripts/analysis/further_a3.py --root "$R" --out "$O/further_a3.md" --families dino clip clip_full qwen8b place 2>&1 | tail -3
      [ -f "$O/further_a4.md" ] || "$PY" -I scripts/analysis/further_a4.py --root "$R" --out "$O/further_a4.md" 2>&1 | tail -2
      [ -f "$O/further_b2.md" ] || "$PY" -I scripts/analysis/further_b2.py --root "$R" --stats data/shot_stats --meta meta.v1.zip --out "$O/further_b2.md" 2>&1 | tail -2
      [ -f "$O/further_d1.md" ] || "$PY" -I scripts/analysis/further_d1.py --root "$R" --stats data/shot_stats --out "$O/further_d1.md" 2>&1 | tail -2 ;;
    slices)
      # paired slice contrasts with detector boxes (as run_dinov3_rerun.sh reports): 8B `_fb` with the VLM 4B and DINOv3+CLIP `_fb`, MovieNet-box and detector-box slices
      M=("qwen8b=results/qwen8b/preds_qwen8b_fb_?.csv" "vlm4b=results/preds_base_vlm4b.csv" "dinov3_clip=results/task14/preds_dinov3_clip_fb_?.csv")
      for kind in "mb data/pair_slices.csv" "det data/pair_slices_det.csv"; do
        set -- $kind
        [ -f "$OUT/eval_slices_$1_test.csv" ] || "$PY" -I scripts/evaluation/evaluate.py --pairs data/pairs.csv --hist data/pair_hist.csv --slices "$2" \
          --models "${M[@]}" --split test --ref vlm4b --out "$OUT/eval_slices_$1_test.csv" 2>&1 | grep wrote
      done
      [ -f "$OUT/det_contrast_8b.csv" ] || "$PY" -I scripts/evaluation/eval_slice_contrast.py --pairs data/pairs.csv --hist data/pair_hist.csv \
        --slices data/pair_slices_det.csv --models "${M[@]}" --out "$OUT/det_contrast_8b.csv" 2>&1 | tail -1
      "$PY" -I scripts/evaluation/eval_det_slices.py --movienet "$OUT/eval_slices_mb_test.csv" --detector "$OUT/eval_slices_det_test.csv" --contrast "$OUT/det_contrast_8b.csv" \
        ${READINGS:+--readings "$READINGS"} --models "qwen8b=MLP Qwen 8B" "dinov3_clip=MLP DINOv3+CLIP" "vlm4b=zero-shot VLM 4B" --out results/qwen8b/eval_det_slices_8b.md ;;
    *) echo "unknown step $step"; exit 1 ;;
  esac
done
