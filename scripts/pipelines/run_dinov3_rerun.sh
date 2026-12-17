#!/usr/bin/env bash
# Task 14 step 3 (user decision 2026-12-03): redo everything DINO v1 went through with DINOv3 in place of DINO v1 and DINOv3+CLIP in place
# of DINO+CLIP. Settings frozen (task 6 MLP, `_fb` = 100 epochs + fresh pairs + noise 0.5); no new grid, no new fallback screening.
# Outputs: results/task14/v3/<task>/ (names as the DINO v1 runs with dino -> dinov3), features_<variant>/dinov3.
#
# Usage:   scripts/pipelines/run_dinov3_rerun.sh main | bx | bt_fb | bt_plain | x | t | all | lc | evals | t13 | kf3eval | reports   (one step per background call, each under two hours)
#   main      task 6/7 plain and `_fbc` MLPs, place-movie runs (task 7 audit), task 11 DINOv3+CLIP full frame, task 13 A2 channel ablation
#   bx        task 8/8b blackout extraction, 7 masking modes (person, random and the five 8b modes)
#   bt_fb     blackout MLPs `_fb`: trained on original frames and scored on every mode, then retrained per mode (dinov3, dinov3+clip)
#   bt_plain  the same for the plain setting
#   x         extractions for task 11 (keyframes 0 and 2, 50% and 25% resolution), task 13 B4 (gray) and task 9 (retrieval pool)
#   t         MLPs on those features: three keyframes, low resolution, gray (B4), retrieval `_fb` models with weights
#   all       task 11 all train shots: extraction of every non-dark train shot, `_fb` with --pool-shots
#   lc        task 11 learning curve (25% and 50% of train movies, 3 subsets, plain and `_fb`)
# D3 for DINOv3 is `run_dinov3_keyframes.sh d3v3 d3v3_train`; DINOv3+CLIP full D3 is the `d3v3clip_train` step below (needs d3clip and d3v3).
# Resumable: extraction skips finished movies, training skips models whose last seed exists.
set -euo pipefail
cd "$(dirname "$0")/../.."
PY="${PY:-$HOME/miniconda3/envs/movienet/bin/python}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
STEPS=("$@")
has() { [[ " ${STEPS[*]} " == *" $1 "* ]]; }
V3=results/task14/v3
MP=/home/jerry/models/dinov3-vitb16
declare -A SETTING=([plain]="--epochs 20" [fb]="--epochs 100 --noise 0.5 --fresh-pairs" [fbc]="--epochs 100 --noise 0.5 --fresh-pairs --center")

train() {  # train <out dir> <features root> <name> <setting> <extra args, one string> <families...>  (skipped when the last seed exists)
  local out=$1 root=$2 name=$3 setting=$4 extra=$5; shift 5
  mkdir -p "$out"
  if [ -f "$out/preds_${name}_4.csv" ]; then echo "--- skip $name (done)"; return; fi
  echo "=== train $name ($setting, $root, $extra): $(date)"
  # shellcheck disable=SC2086
  "$PY" -I scripts/models/train_pair_mlp.py --pairs data/pairs.csv --seeds 0 1 2 3 4 --out-dir "$out" --features-root "$root" \
    ${SETTING[$setting]} --features "$@" --name "$name" $extra 2>&1 | grep -v "^ep "
}
extract() {  # extract <out dir> <pairs csv> <extra extract_features args...>
  local out=$1 pairs=$2; shift 2
  echo "=== extract dinov3 -> $out ($*): $(date)"
  "$PY" -I scripts/features/extract_features.py --pairs "$pairs" --frames frames --model dinov3 --model-path "$MP" --out-dir "$out" "$@" \
    2>&1 | grep -v -i "warn\|Loading weights"
  "$PY" -I scripts/features/check_features.py --features-dir "$out" --pairs "$pairs" --all | tail -2
}

if has main; then
  train "$V3/main" features dinov3 plain "" dinov3
  train "$V3/main" features dinov3_clip plain "" dinov3 clip
  train "$V3/main" features dinov3_fbc fbc "" dinov3
  train "$V3/main" features dinov3_clip_fbc fbc "" dinov3 clip
  # place-movie audit: DINOv3 on the 98 place-feature movies only (links, as features_placemovies/dino)
  mkdir -p features_placemovies/dinov3
  for f in features_placemovies/dino/*.npy; do ln -sfn "$PWD/features/dinov3/$(basename "$f")" "features_placemovies/dinov3/$(basename "$f")"; done
  train "$V3/main" features_placemovies dinov3_pm plain "" dinov3
  train "$V3/main" features_placemovies dinov3_pm_fb fb "" dinov3
  # task 11: DINOv3 + CLIP on the full frame
  train "$V3/task11" features dinov3_clip_full plain "" dinov3 clip_full
  train "$V3/task11" features dinov3_clip_full_fb fb "" dinov3 clip_full
  # task 13 A2: product only or |difference| only
  for ch in product diff; do
    for setting in plain fb; do
      sfx=$([ "$setting" = fb ] && echo _fb || echo "")
      train "$V3/task13" features "dinov3${sfx}_$ch" "$setting" "--channels $ch" dinov3
      train "$V3/task13" features "dinov3_clip${sfx}_$ch" "$setting" "--channels $ch" dinov3 clip
    done
  done
fi

MODES=(person random person_shift largest largest_shift keep keep_shift)  # task 8 (person, random) and task 8b (the rest)
if has bx; then
  for m in "${MODES[@]}"; do extract "features_$m/dinov3" data/pairs.csv --mask-boxes data/boxes --mask-mode "$m" --mask-score 0.5; done
fi
blackout_train() {  # blackout_train <setting>: as run_blackout_area_matched.sh train_and_score, all 7 modes, tag t8v3
  local setting=$1 fam name on=() m
  for m in "${MODES[@]}"; do on+=("$m=features_$m"); done
  for fam in dinov3 "dinov3 clip"; do
    name="${fam// /_}_${setting}_t8v3"
    if [ -f "$V3/blackout/preds_${name}_on_${MODES[-1]}_4.csv" ]; then echo "--- skip $name (done)"; else
      train "$V3/blackout" features "$name" "$setting" "--score-on ${on[*]}" $fam
    fi
    for m in "${MODES[@]}"; do train "$V3/blackout" "features_$m" "${name}_$m" "$setting" "" $fam; done
  done
}
if has bt_fb; then blackout_train fb; fi
if has bt_plain; then blackout_train plain; fi

if has x; then
  extract features_kf0/dinov3 data/pairs.csv --keyframe 0
  extract features_kf2/dinov3 data/pairs.csv --keyframe 2
  extract features_lr50/dinov3 data/pairs.csv --downscale 0.5
  extract features_lr25/dinov3 data/pairs.csv --downscale 0.25
  extract features_gray/dinov3 data/pairs.csv --gray
  extract features_pool/dinov3 data/retrieval_shots.csv
fi

if has t; then
  "$PY" -I scripts/features/mean_keyframes.py --dirs features_kf0/dinov3 features/dinov3 features_kf2/dinov3 --out features_kf3/dinov3
  for root in features_kf3 features_lr50 features_lr25 features_gray; do
    [ -f "$V3/task11/${root#features_}/preds_base_dinov3_cos.csv" ] || "$PY" -I scripts/models/make_baseline_preds.py --pairs data/pairs.csv \
      --hist data/pair_hist.csv --features-root "$root" --cos-families dinov3 --out-dir "$V3/task11/${root#features_}"
  done
  train "$V3/task11" features_kf3 dinov3_kf3 plain "" dinov3
  train "$V3/task11" features_kf3 dinov3_kf3_fb fb "" dinov3
  train "$V3/task11" features_kf3 dinov3_clip_kf3 plain "" dinov3 clip
  train "$V3/task11" features_kf3 dinov3_clip_kf3_fb fb "" dinov3 clip
  for pct in 50 25; do
    train "$V3/task11" "features_lr$pct" "dinov3_lr$pct" plain "" dinov3
    train "$V3/task11" "features_lr$pct" "dinov3_lr${pct}_fb" fb "" dinov3
    train "$V3/task11" "features_lr$pct" "dinov3_clip_lr$pct" plain "" dinov3 clip
    train "$V3/task11" "features_lr$pct" "dinov3_clip_lr${pct}_fb" fb "" dinov3 clip
  done
  train "$V3/task13" features dinov3_fb_t13 fb "--score-on gray=features_gray" dinov3  # B4: color-trained, also scored on gray
  train "$V3/task13" features_gray dinov3_fb_gray fb "" dinov3                       # B4: retrained on gray
  train "$V3/task9" features dinov3_fb fb "--save-model" dinov3
  train "$V3/task9" features dinov3_clip_fb fb "--save-model" dinov3 clip
fi

if has all; then
  extract features_alltrain/dinov3 data/train_shots.csv
  train_ids=$(cut -d, -f1 data/train_shots.csv | tail -n +2 | sort -u)
  for f in features/dinov3/tt*.npy; do  # val and test movies: links to the pair-shot caches, as run_followups.sh link_eval_movies
    grep -qx "$(basename "$f" | cut -d. -f1)" <<< "$train_ids" || ln -sfn "../../$f" "features_alltrain/dinov3/$(basename "$f")"
  done
  "$PY" -I scripts/features/check_features.py --features-dir features_alltrain/dinov3 --pairs data/pairs.csv --all | tail -2
  train "$V3/task11" features_alltrain dinov3_fb_all fb "--pool-shots data/train_shots.csv" dinov3
  train "$V3/task11" features_alltrain dinov3_clip_fb_all fb "--pool-shots data/train_shots.csv" dinov3 clip
fi

if has lc; then
  for fam in dinov3 "dinov3 clip"; do
    for setting in plain fb; do
      for pct in 25 50; do
        for sub in 0 1 2; do
          sfx=$([ "$setting" = fb ] && echo _fb || echo "")
          train "$V3/task11" features "${fam// /_}${sfx}_lc${pct}s${sub}" "$setting" \
            "--train-frac $(awk "BEGIN{print $pct/100}") --subset-seed $sub" $fam
        done
      done
    done
  done
fi

if has d3v3clip_train; then  # DINOv3 + CLIP full frame D3 (replaces DINO+CLIP full); needs run_dinov3_keyframes.sh d3clip and d3v3
  G=(person structure nature objects)
  on=(); for g in "${G[@]}"; do on+=("seg_$g=features_seg_$g" "seg_${g}_shift=features_seg_${g}_shift"); done
  train "$V3/d3" features dinov3_clip_full_fb_d3 fb "--score-on ${on[*]}" dinov3 clip_full
  for g in "${G[@]}"; do for s in "" _shift; do train "$V3/d3" "features_seg_$g$s" "dinov3_clip_full_fb_d3_seg_$g$s" fb "" dinov3 clip_full; done; done
  [ -f "$V3/d3/further_d3_dinov3_clip_full_fb_d3.md" ] || "$PY" -I scripts/analysis/further_d3.py --root . --preds "$V3/d3/preds_dinov3_clip_full_fb_d3" \
    --label "DINOv3+CLIP full \`_fb\`" --out "$V3/d3/further_d3_dinov3_clip_full_fb_d3.md"
fi

# evals (CPU): the task 7, 7b, audit and task 11 evaluate.py tables with DINOv3 in place of DINO v1 -> results/task14/v3/eval/eval_*.csv.
# The call (evaluate.py, slices data/pair_slices.csv = MovieNet boxes as in eval_before/after) reproduces results/eval_after_test.csv
# byte for byte when given the DINO v1 files (checked 2026-12-04).
ev() {  # ev <out name> <split> <slices csv> <ref> <extra flags, one string> <name=spec>...
  local out="$V3/eval/eval_$1.csv" split=$2 sl=$3 ref=$4 extra=$5 s; shift 5
  for s in "$@"; do [[ $s == *=* ]] || { echo "ev $out: '$s' is not name=spec (unquoted glob?)" >&2; exit 1; }; done
  mkdir -p "$V3/eval"
  if [ -f "$out" ]; then echo "--- skip $out (done)"; return; fi
  echo "=== eval $out: $(date)"
  # shellcheck disable=SC2086
  "$PY" -I scripts/evaluation/evaluate.py --pairs data/pairs.csv --hist data/pair_hist.csv --slices "$sl" --models "$@" --split "$split" \
    --ref "$ref" $extra --out "$out" 2>&1 | grep "wrote"
}
# model lists of the evals and reports steps (DINOv3 in place of DINO v1; CLIP, Qwen, place and the baselines as in task 7)
T=results/task14
MB=data/pair_slices.csv DET=data/pair_slices_det.csv
base=("dinov3_cos=$T/preds_base_dinov3_cos.csv" "hist=results/preds_base_hist.csv" "vlm=results/preds_base_vlm.csv")
plain=("dinov3=$V3/main/preds_dinov3_?.csv" "clip=results/preds_clip_?.csv" "dinov3_clip=$V3/main/preds_dinov3_clip_?.csv"
       "qwen=results/preds_qwen_?.csv" "place=results/preds_place_?.csv" "${base[@]}")
fb=("dinov3=$T/preds_dinov3_fb_?.csv" "clip=results/preds_clip_fb_?.csv" "dinov3_clip=$T/preds_dinov3_clip_fb_?.csv"
    "qwen=results/preds_qwen_fb_?.csv" "place=results/preds_place_fb_?.csv" "${base[@]}")
fbc=("dinov3=$V3/main/preds_dinov3_fbc_?.csv" "clip=results/preds_clip_fbc_?.csv" "dinov3_clip=$V3/main/preds_dinov3_clip_fbc_?.csv"
     "qwen=results/preds_qwen_fbc_?.csv" "place=results/preds_place_fbc_?.csv" "${base[@]}")
if has evals; then
  ev before_test test $MB dinov3 "" "${plain[@]}"
  ev before_test_vs_vlm test $MB vlm "" "${plain[@]}"
  ev before_val val $MB dinov3 "--boot 0" "${plain[@]}"
  ev before_val_vs_vlm val $MB vlm "--boot 0" "${plain[@]}"
  ev after_test test $MB dinov3 "" "${fb[@]}"
  ev after_test_vs_vlm test $MB vlm "" "${fb[@]}"
  ev after_val val $MB dinov3 "--boot 0" "${fb[@]}"
  ev after_det_test test $DET dinov3 "" "${fb[@]}"
  ev fbc_test_vs_vlm test $MB vlm "" "${fbc[@]}"
  ev fbc_val val $MB vlm "--boot 0" "${fbc[@]}"
  for f in dinov3 dinov3_clip; do  # plain against _fb, _fb against _fbc, every slice
    p=$([ $f = dinov3 ] && echo "$T/preds_dinov3_fb_?.csv" || echo "$T/preds_dinov3_clip_fb_?.csv")
    ev "ba_${f}_test" test $MB before "--diff-all" "before=$V3/main/preds_${f}_?.csv" "after=$p"
    ev "cfb_${f}_test" test $MB fb "--diff-all" "fb=$p" "fbc=$V3/main/preds_${f}_fbc_?.csv"
  done
  # task 7 audit: DINOv3 trained on the 60 place movies against place features (identical pairs)
  ev place_data_plain_test test $MB place "" "dinov3=$V3/main/preds_dinov3_?.csv" "dinov3_pm=$V3/main/preds_dinov3_pm_?.csv" "place=results/preds_place_?.csv"
  ev place_data_fb_test test $MB place_fb "" "dinov3_fb=$T/preds_dinov3_fb_?.csv" "dinov3_pm_fb=$V3/main/preds_dinov3_pm_fb_?.csv" "place_fb=results/preds_place_fb_?.csv"
  # task 11 (detector-box slices, every slice, as run_followups.sh eval_variant)
  E=$V3/task11
  ev kf3_cos test $DET ref --diff-all "ref=$T/preds_base_dinov3_cos.csv" "kf3=$E/kf3/preds_base_dinov3_cos.csv"
  ev lr_cos test $DET ref --diff-all "ref=$T/preds_base_dinov3_cos.csv" "lr50=$E/lr50/preds_base_dinov3_cos.csv" "lr25=$E/lr25/preds_base_dinov3_cos.csv"
  for f in dinov3 dinov3_clip; do
    for s in "" _fb; do
      ref=$([ "$s" = _fb ] && echo "$T/preds_${f}_fb_?.csv" || echo "$V3/main/preds_${f}_?.csv")
      ev "kf3_$f$s" test $DET ref --diff-all "ref=$ref" "kf3=$E/preds_${f}_kf3${s}_?.csv"
      ev "lr_$f$s" test $DET ref --diff-all "ref=$ref" "lr50=$E/preds_${f}_lr50${s}_?.csv" "lr25=$E/preds_${f}_lr25${s}_?.csv"
    done
    ev "alltrain_${f}_fb" test $DET ref --diff-all "ref=$T/preds_${f}_fb_?.csv" "all=$E/preds_${f}_fb_all_?.csv"
  done
  ev clipfull_dc_plain test $DET crop --diff-all "crop=$V3/main/preds_dinov3_clip_?.csv" "full=$E/preds_dinov3_clip_full_?.csv"
  ev clipfull_dc_fb test $DET crop --diff-all "crop=$T/preds_dinov3_clip_fb_?.csv" "full=$E/preds_dinov3_clip_full_fb_?.csv"
  # task 11 story segments (`_fb` set, as results/task11/eval_story_test.csv): slice table and same-story minus different-story contrasts
  ev story_test test data/pair_slices_story.csv dinov3 "" "${fb[@]}"
  [ -f "$V3/eval/story_contrast.csv" ] || "$PY" -I scripts/evaluation/eval_slice_contrast.py --pairs data/pairs.csv --hist data/pair_hist.csv \
    --slices data/pair_slices_story.csv --set story --models "${fb[@]}" --out "$V3/eval/story_contrast.csv" 2>&1 | tail -1
fi

# t13 (CPU): task 13 analyses with DINOv3, run unchanged on a symlink shadow root in which every DINO v1 input is the DINOv3 file
# (scripts/pipelines/v3_shadow.py; in these tables `dino` = DINOv3, `dino_clip` = DINOv3+CLIP). Outputs results/task14/v3/task13/further_*.md (+ .csv).
if has t13; then
  R=$V3/root O=$V3/task13
  "$PY" -I scripts/pipelines/v3_shadow.py --root . --out "$R"
  for id in a1 a2 a3 a4 b1 b3 b4 c1 c2 d2; do
    [ -f "$O/further_$id.md" ] && { echo "--- skip $id (done)"; continue; }
    echo "=== further_$id: $(date)"
    "$PY" -I "scripts/analysis/further_$id.py" --root "$R" --out "$O/further_$id.md" 2>&1 | tail -2
  done
  [ -f "$O/further_b2.md" ] || "$PY" -I scripts/analysis/further_b2.py --root "$R" --stats data/shot_stats --meta meta.v1.zip --out "$O/further_b2.md" 2>&1 | tail -2
  mkdir -p "$V3/ens"
  [ -f "$O/further_c1_vlm4b.md" ] || "$PY" -I scripts/analysis/further_c1.py --root "$R" --vlm vlm4b --preds-dir "$V3/ens" --out "$O/further_c1_vlm4b.md" 2>&1 | tail -2
  # color lure: the 17 models of B3's list (MODEL_SPECS without the extra cosines), read through the shadow
  mapfile -t SPECS < <("$PY" -I -c "import sys; sys.path[:0] = ['scripts/analysis', 'scripts/evaluation']; from further_common import MODEL_SPECS as M
for k, v in M.items():
    if not k.endswith('_cos') or k == 'dino_cos': print(f'{k}=$R/{v}')")
  [ -f "$O/false_same_color.md" ] || "$PY" -I scripts/evaluation/false_same_color.py --pairs data/pairs.csv --hist data/pair_hist.csv --models "${SPECS[@]}" \
    --recheck-dir results/error_analysis/recheck --out "$O/false_same_color.md" 2>&1 | tail -2
fi

# kf3eval (CPU, after run_dinov3_keyframes.sh kf3eval, which writes the VLM 4B three-keyframe and histogram preds into results/task14/):
# the three-keyframe headline table with DINOv3 in place of DINO v1, and the combiner refit on the shadow root (dino = DINOv3 there).
if has kf3eval; then
  T=results/task14 E=$V3/task11
  "$PY" -I scripts/pipelines/v3_shadow.py --root . --out "$V3/root"
  mkdir -p "$V3/ens"
  [ -f "$V3/task13/further_c1_vlm4b_kf3.md" ] || "$PY" -I scripts/analysis/further_c1.py --root "$V3/root" --vlm vlm4b --suffix _kf3 \
    --preds-dir "$V3/ens" --out "$V3/task13/further_c1_vlm4b_kf3.md" 2>&1 | tail -2
  KF3=("hist_kf3=$T/preds_base_hist.csv" "dinov3_cos_kf3=$E/kf3/preds_base_dinov3_cos.csv" "vlm4b_kf3=$T/preds_base_vlm4b_kf3.csv"
       "clip_full_fb_kf3=$T/preds_clip_full_kf3_fb_?.csv" "dinov3_fb_kf3=$E/preds_dinov3_kf3_fb_?.csv" "dinov3_clip_fb_kf3=$E/preds_dinov3_clip_kf3_fb_?.csv"
       "qwen_fb_kf3=results/task11/preds_qwen_kf3_fb_?.csv" "ens3_vlm4b_kf3=$V3/ens/preds_ens_ens3_vlm4b_kf3.csv")
  ev kf3_test test data/pair_slices_det.csv vlm4b_kf3 --diff-all "${KF3[@]}"
  ev kf3_val val data/pair_slices_det.csv vlm4b_kf3 "--boot 0" "${KF3[@]}"
  ev kf_ens3_test test data/pair_slices_det.csv one --diff-all "one=$V3/ens/preds_ens_ens3_vlm4b.csv" "three=$V3/ens/preds_ens_ens3_vlm4b_kf3.csv"
fi

# reports (CPU, after evals and t13): the markdown files the write-up cites. Img_1 `_fb` set against the VLM 4B, detector-box slice
# contrasts, eval_report.py tables with readings (results/task14/v3/eval/readings_*.md), detector slices, learning curve on the shadow root,
# and task14_report.py (results/task14/v3/task14.md, readings in task14_readings.md). Markdown is always rewritten (readings may change).
if has reports; then
  E=$V3/eval
  ev after_test_vs_vlm4b test $MB vlm4b "" "${fb[@]}" "vlm4b=results/preds_base_vlm4b.csv"
  [ -f "$E/det_contrast.csv" ] || "$PY" -I scripts/evaluation/eval_slice_contrast.py --pairs data/pairs.csv --hist data/pair_hist.csv \
    --slices $DET --models "${fb[@]}" --out "$E/det_contrast.csv" 2>&1 | tail -1
  L=("dinov3_cos=DINOv3 cosine" "hist=histogram" "vlm=zero-shot VLM" "dinov3=MLP DINOv3" "clip=MLP CLIP" "dinov3_clip=MLP DINOv3+CLIP"
     "qwen=MLP Qwen emb." "place=MLP place (98 movies)")
  for w in before after; do
    "$PY" -I scripts/evaluation/eval_report.py --eval "$E/eval_${w}_test.csv" --eval-vs-vlm "$E/eval_${w}_test_vs_vlm.csv" --readings "$E/readings_$w.md" \
      --title "Task 14: evaluation $w the fallbacks with DINOv3 (test)" --models "${L[@]}" --ref-label "MLP DINOv3" --out "$E/eval_${w}_v3.md"
  done
  "$PY" -I scripts/evaluation/eval_det_slices.py --movienet "$E/eval_after_test.csv" --detector "$E/eval_after_det_test.csv" --contrast "$E/det_contrast.csv" \
    --readings "$E/readings_det.md" --models "dinov3=MLP DINOv3" "clip=MLP CLIP" "dinov3_clip=MLP DINOv3+CLIP" "qwen=MLP Qwen emb." "vlm=zero-shot VLM" \
    --out "$E/eval_det_slices_v3.md"
  "$PY" -I scripts/pipelines/v3_shadow.py --root . --out "$V3/root"
  [ -f "$V3/learning_curve.csv" ] || "$PY" -I scripts/models/learning_curve.py --pairs data/pairs.csv --lc-dir "$V3/root/results/task11" \
    --full-dir "$V3/root/results" --out "$V3/learning_curve.csv" 2>&1 | tail -1
  "$PY" -I scripts/reporting/task14_report.py --root . --readings "$V3/task14_readings.md" --out "$V3/task14.md"
fi
