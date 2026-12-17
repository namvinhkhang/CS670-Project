#!/usr/bin/env bash
# Task 16, CPU/analysis steps after the 8B blackout trainings (run_qwen8b_analyses_gpu.sh blackout). Resumable.
#   eval   eval_blackout.py (--tol 0.5: Qwen bf16 embeddings move with batch composition) + blackout_report.py -> results/qwen8b/blackout_8b.{csv,md}
#   d2     task 13 D2 (movie identity under blackout) on a symlink root where the Qwen inputs are the 8B -> results/qwen8b/task13/further_d2.md
set -euo pipefail
cd "$(dirname "$0")/../.."
PY=/home/jerry/miniconda3/envs/movienet/bin/python
OUT=results/qwen8b/t16
for step in "$@"; do
  case $step in
    eval)
      "$PY" -I scripts/blackout/eval_blackout.py --pairs data/pairs.csv --slices data/pair_slices_det.csv --dir "$OUT" --tag t16 \
        --modes person person_shift --controls person:person_shift --tol 0.5 --out results/qwen8b/blackout_8b.csv 2>&1 | tail -3
      "$PY" -I scripts/blackout/blackout_report.py --csv results/qwen8b/blackout_8b.csv --boxes-dir data/boxes --pairs data/pairs.csv \
        --modes person person_shift --controls person:person_shift ${READINGS:+--readings "$READINGS"} \
        --title "Task 16: Qwen3-VL-Embedding-8B person blackout with area-matched control (test)" --out results/qwen8b/blackout_8b.md 2>&1 | tail -2 ;;
    d2)
      # rootd2 = the 8B root (DINOv3 shadow) with every Qwen input of D2 (cosine features, masked features, t8q predictions) pointed at the 8B
      R=results/qwen8b/rootd2
      rm -rf "$R" && cp -a results/qwen8b/root "$R"
      for d in features features_person features_person_shift; do ln -sfn "$PWD/$d/qwen8b" "$R/$d/qwen"; done
      rm -f "$R/results/task8q"; mkdir "$R/results/task8q"
      for f in "$OUT"/preds_qwen8b_fb_t16*.csv; do
        b=$(basename "$f"); ln -sfn "$PWD/$f" "$R/results/task8q/${b/qwen8b_fb_t16/qwen_fb_t8q}"
      done
      "$PY" -I scripts/analysis/further_d2.py --root "$R" --out results/qwen8b/task13/further_d2.md ${READINGS:+--readings "$READINGS"} 2>&1 | tail -2 ;;
    alltrain)
      # 8B `_fb` on fresh pairs from all train shots against the 8B `_fb` of task 15, paired on identical test pairs (as run_followups.sh eval_variant)
      [ -f "$OUT/eval_alltrain_test.csv" ] || "$PY" -I scripts/evaluation/evaluate.py --pairs data/pairs.csv --hist data/pair_hist.csv --slices data/pair_slices_det.csv \
        --models "ref=results/qwen8b/preds_qwen8b_fb_?.csv" "all=$OUT/preds_qwen8b_fb_all_?.csv" --ref ref --diff-all --out "$OUT/eval_alltrain_test.csv" 2>&1 | tail -1
      "$PY" -I - "$OUT/eval_alltrain_test.csv" <<'PYEOF'
import sys
import pandas as pd
d = pd.read_csv(sys.argv[1])
print(d[(d.slice == "all") & (d.kind != "two")].dropna(axis=1, how="all").to_string()[:1500])
PYEOF
      ;;
    *) echo "unknown step $step"; exit 1 ;;
  esac
done
