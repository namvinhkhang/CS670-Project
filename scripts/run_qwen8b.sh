#!/usr/bin/env bash
# Task 14 item 4: Qwen3-VL-Embedding-8B (own int8 weights, group 32, scripts/int8_qwen.py) as a frozen feature family, against the 2B.
# Rule, written in tasks.md before any 8B result: the 8B counts as better if its `_fb` val AUC (5-seed ensemble, evaluate.py --split val)
# is above the 2B `_fb` val AUC + 0.005. Test features are extracted and scored only after the rule passed.
# Steps (one GPU step per background call, each under 2 h, all resumable):
#   xtrain   extract the train shots (108,188 frames, about 1.5 h)
#   xval     extract the val shots (37,687 frames, about 0.5 h)
#   train    plain and `_fb` MLPs, 5 seeds each, test never scored, best-epoch weights saved
#   decide   val evaluation and the rule -> results/qwen8b/decision.txt (PASS or FAIL)
#   xtest    extract the test shots (37,430 frames, about 0.5 h), only after PASS
#   score    rescore every pair with the saved val-chosen weights (no retraining) and write the cosine baselines, only after PASS
#   testeval evaluate.py on test with paired differences against the 2B `_fb`, only after PASS
set -euo pipefail
cd "$(dirname "$0")/.."
PY=/home/jerry/miniconda3/envs/movienet/bin/python
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
OUT=results/qwen8b
mkdir -p "$OUT"
COMMON=(--pairs data/pairs.csv --features-root features --features qwen8b --seeds 0 1 2 3 4 --out-dir "$OUT")
declare -A SETTING=([plain]="--epochs 20" [fb]="--epochs 100 --noise 0.5 --fresh-pairs")  # the frozen task 6 settings, as for the 2B
EVAL=(--pairs data/pairs.csv --hist data/pair_hist.csv --slices data/pair_slices_det.csv)
MARGIN=0.005

extract() {  # extract <split>: own int8 8B, 0.7 cap (pilot: 12.1 GiB card total)
  echo "=== extract $1: $(date)"
  "$PY" -I scripts/extract_features.py --pairs data/pairs.csv --frames frames --model qwen --model-path /home/jerry/models/Qwen3-VL-Embedding-8B \
    --int8-group 32 --batch-size 32 --vram-frac 0.7 --out-dir features/qwen8b --splits "$1" 2>&1 | grep --line-buffered -v -i "warn\|Loading weights\|output = func"
}
passed() { grep -q '^PASS' "$OUT/decision.txt" 2>/dev/null || { echo "the val rule has not passed ($OUT/decision.txt): no test step"; exit 1; }; }

for step in "$@"; do
  case $step in
    xtrain) extract train ;;
    xval) extract val ;;
    train)
      for s in plain fb; do
        name=qwen8b; [ "$s" = fb ] && name=qwen8b_fb
        if [ -f "$OUT/model_${name}_4.pt" ]; then echo "--- skip $name (done)"; continue; fi
        echo "=== train $name: $(date)"
        # shellcheck disable=SC2086
        "$PY" -I scripts/train_pair_mlp.py "${COMMON[@]}" ${SETTING[$s]} --eval-splits train val --save-model --name "$name"
      done ;;
    decide)
      "$PY" -I scripts/evaluate.py "${EVAL[@]}" --models "qwen=results/preds_qwen_?.csv" "qwen_fb=results/preds_qwen_fb_?.csv" \
        "qwen8b=$OUT/preds_qwen8b_?.csv" "qwen8b_fb=$OUT/preds_qwen8b_fb_?.csv" --split val --boot 0 --out "$OUT/eval_val.csv"
      "$PY" -I - "$OUT/eval_val.csv" "$MARGIN" "$OUT/decision.txt" <<'EOF'
import sys
import pandas as pd

ev, margin, out = pd.read_csv(sys.argv[1]), float(sys.argv[2]), sys.argv[3]
auc = ev[ev.slice == "all"].set_index("model").auc
verdict = "PASS" if auc["qwen8b_fb"] > auc["qwen_fb"] + margin else "FAIL"
text = (f"{verdict}: 8B _fb val AUC {auc['qwen8b_fb']:.4f} vs 2B _fb {auc['qwen_fb']:.4f} + {margin} "
        f"(difference {auc['qwen8b_fb'] - auc['qwen_fb']:+.4f}); plain 8B {auc['qwen8b']:.4f} vs 2B {auc['qwen']:.4f}\n")
open(out, "w").write(text)
print(text, end="")
EOF
      ;;
    xtest) passed; extract test ;;
    score)
      passed
      for name in qwen8b qwen8b_fb; do
        "$PY" -I scripts/train_pair_mlp.py "${COMMON[@]}" --score-saved --name "$name"
      done
      "$PY" -I scripts/make_baseline_preds.py --pairs data/pairs.csv --hist data/pair_hist.csv --features-root features \
        --cos-families qwen qwen8b --out-dir "$OUT" ;;
    testeval)
      passed
      "$PY" -I scripts/evaluate.py "${EVAL[@]}" --models "qwen_fb=results/preds_qwen_fb_?.csv" "qwen8b_fb=$OUT/preds_qwen8b_fb_?.csv" \
        "qwen=results/preds_qwen_?.csv" "qwen8b=$OUT/preds_qwen8b_?.csv" "qwen_cos=$OUT/preds_base_qwen_cos.csv" \
        "qwen8b_cos=$OUT/preds_base_qwen8b_cos.csv" "vlm=results/preds_base_vlm.csv" "dinov3_clip_fb=results/task14/preds_dinov3_clip_fb_?.csv" \
        --ref qwen_fb --diff-all --out "$OUT/eval_test.csv" ;;
    *) echo "unknown step $step"; exit 1 ;;
  esac
done
