#!/usr/bin/env bash
# Run task 4 (feature extraction) end to end. Resumable: finished movies are skipped, so rerunning is safe and cheap.
#
# Usage (from anywhere):
#   scripts/pipelines/run_extract_features.sh                 # dino, clip, qwen, place, then the checks
#   scripts/pipelines/run_extract_features.sh qwen check      # only the listed steps (dino clip qwen place check)
# Long run in the background, survives closing the terminal, log in features/run_task4.log:
#   nohup scripts/pipelines/run_extract_features.sh > /dev/null 2>&1 &     then   tail -f features/run_task4.log
#
# Rough times on the RX 9070 XT: dino 10 min, clip 10 min, qwen 45 to 70 min, place under a minute.
# Override with env vars if needed: PY (python), MODELS (model folder), BATCH_QWEN (default 32, 64 also fits).
set -euo pipefail
cd "$(dirname "$0")/../.."

PY="${PY:-$HOME/miniconda3/envs/movienet/bin/python}"
MODELS="${MODELS:-/home/jerry/models}"
BATCH_QWEN="${BATCH_QWEN:-32}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1  # models are local, never download
mkdir -p features
LOG=features/run_task4.log

STEPS=("$@")
[ ${#STEPS[@]} -eq 0 ] && STEPS=(dino clip qwen place check)
COMMON=(--pairs data/pairs.csv --frames frames)

# Two extractions writing the same movies would race, so refuse to start one while another is running.
# The [s] keeps pgrep from matching its own command line. check and place do not write there, so they skip this.
for step in "${STEPS[@]}"; do
  if [[ "$step" =~ ^(dino|clip|qwen)$ ]] && pgrep -f "[s]cripts/features/extract_features.py" > /dev/null; then
    echo "An extract_features.py process is already running (see: pgrep -af extract_features). Wait for it or stop it first." >&2
    exit 1
  fi
done

extract() {  # extract <name> <model dir> <batch size> [extra args]
  local name=$1 dir=$2 bs=$3; shift 3
  echo "== $name: $(date)" | tee -a "$LOG"
  "$PY" -I scripts/features/extract_features.py "${COMMON[@]}" --model "$name" --model-path "$MODELS/$dir" \
    --out-dir "features/$name" --batch-size "$bs" "$@" 2>&1 | grep -v -i "warn\|Loading weights\|output = func" | tee -a "$LOG"
}

for step in "${STEPS[@]}"; do
  case "$step" in
    dino)  extract dino dino-vitb16 128 ;;
    clip)  extract clip clip-vit-base-patch16 128 ;;
    qwen)  extract qwen Qwen3-VL-Embedding-2B "$BATCH_QWEN" --workers 6 ;;
    place) echo "== place: $(date)" | tee -a "$LOG"
           "$PY" -I scripts/data/extract_place_features.py --pairs data/pairs.csv --place-dir place_feature/place_feat \
             --out-dir features/place 2>&1 | tee -a "$LOG" ;;
    check) # --all makes a missing movie a failure; place features legitimately cover only some movies
           fail=0
           for name in dino clip qwen; do
             echo "== check $name" | tee -a "$LOG"
             "$PY" -I scripts/features/check_features.py --features-dir "features/$name" --pairs data/pairs.csv --all 2>&1 | tail -3 \
               | tee -a "$LOG" || fail=1
           done
           echo "== check place" | tee -a "$LOG"
           "$PY" -I scripts/features/check_features.py --features-dir features/place --pairs data/pairs.csv 2>&1 | tail -3 | tee -a "$LOG" || fail=1
           [ "$fail" -eq 0 ] || { echo "SOME CHECKS FAILED" | tee -a "$LOG"; exit 1; } ;;
    *) echo "unknown step '$step' (use dino clip qwen place check)" >&2; exit 2 ;;
  esac
done
echo "== done: $(date)" | tee -a "$LOG"
