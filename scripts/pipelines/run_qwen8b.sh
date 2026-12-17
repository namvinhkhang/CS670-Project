#!/usr/bin/env bash
# Task 14 item 4: Qwen3-VL-Embedding-8B (own int8 weights, group 32, scripts/features/int8_qwen.py) as a frozen feature family, against the 2B.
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
#   refeval  task 15: test and val evaluation with the 8B `_fb` as reference (paired CIs against the VLMs, DINOv3+CLIP `_fb` and the rest)
#   report   val and test tables -> results/qwen8b/qwen8b.md (the cells NOTES and the README quote)
set -euo pipefail
cd "$(dirname "$0")/../.."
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
  "$PY" -I scripts/features/extract_features.py --pairs data/pairs.csv --frames frames --model qwen --model-path /home/jerry/models/Qwen3-VL-Embedding-8B \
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
        "$PY" -I scripts/models/train_pair_mlp.py "${COMMON[@]}" ${SETTING[$s]} --eval-splits train val --save-model --name "$name"
      done ;;
    decide)
      "$PY" -I scripts/evaluation/evaluate.py "${EVAL[@]}" --models "qwen=results/preds_qwen_?.csv" "qwen_fb=results/preds_qwen_fb_?.csv" \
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
        "$PY" -I scripts/models/train_pair_mlp.py "${COMMON[@]}" --score-saved --name "$name"
      done
      "$PY" -I scripts/models/make_baseline_preds.py --pairs data/pairs.csv --hist data/pair_hist.csv --features-root features \
        --cos-families qwen qwen8b --out-dir "$OUT" ;;
    testeval)
      passed
      "$PY" -I scripts/evaluation/evaluate.py "${EVAL[@]}" --models "qwen_fb=results/preds_qwen_fb_?.csv" "qwen8b_fb=$OUT/preds_qwen8b_fb_?.csv" \
        "qwen=results/preds_qwen_?.csv" "qwen8b=$OUT/preds_qwen8b_?.csv" "qwen_cos=$OUT/preds_base_qwen_cos.csv" \
        "qwen8b_cos=$OUT/preds_base_qwen8b_cos.csv" "vlm=results/preds_base_vlm.csv" "dinov3_clip_fb=results/task14/preds_dinov3_clip_fb_?.csv" \
        --ref qwen_fb --diff-all --out "$OUT/eval_test.csv" ;;
    refeval)  # task 15: the 8B `_fb` as reference, paired CIs against the VLMs and the other headline scorers; val diagnostics with the same set
      passed
      REF=("qwen8b_fb=$OUT/preds_qwen8b_fb_?.csv" "vlm=results/preds_base_vlm.csv" "vlm4b=results/preds_base_vlm4b.csv"
           "dinov3_clip_fb=results/task14/preds_dinov3_clip_fb_?.csv" "dinov3_fb=results/task14/preds_dinov3_fb_?.csv"
           "qwen_fb=results/preds_qwen_fb_?.csv" "qwen8b=$OUT/preds_qwen8b_?.csv" "qwen8b_cos=$OUT/preds_base_qwen8b_cos.csv"
           "dinov3_cos=results/task14/preds_base_dinov3_cos.csv")
      "$PY" -I scripts/evaluation/evaluate.py "${EVAL[@]}" --models "${REF[@]}" --ref qwen8b_fb --diff-all --out "$OUT/eval_test_ref8b.csv"
      "$PY" -I scripts/evaluation/evaluate.py "${EVAL[@]}" --models "${REF[@]}" --ref qwen8b_fb --split val --boot 0 --out "$OUT/eval_val_ref8b.csv" ;;
    report)
      "$PY" -I - "$OUT" <<'EOF'
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, "scripts/evaluation")  # -I drops the cwd; run_qwen8b.sh runs from the project root
from evaluate import md

out = Path(sys.argv[1])
LABEL = {"qwen_cos": "Qwen 2B cosine", "qwen8b_cos": "Qwen 8B cosine", "vlm": "zero-shot VLM 2B", "qwen": "MLP Qwen 2B",
         "qwen8b": "MLP Qwen 8B", "qwen_fb": "MLP Qwen 2B `_fb`", "qwen8b_fb": "MLP Qwen 8B `_fb`", "dinov3_clip_fb": "MLP DINOv3+CLIP `_fb`"}
TIERS = ["all", "neighbor", "far", "other_movie"]


def ci(r: pd.Series, m: str, sign: str = "") -> str:
    return "" if pd.isna(r[m]) else f"{r[m]:{sign}.3f} [{r[m + '_lo']:{sign}.3f}, {r[m + '_hi']:{sign}.3f}]"


def table(ev: pd.DataFrame, models: list[str], cell, tiers: list[str]) -> str:
    rows = {LABEL.get(m, m): [cell(ev.loc[(m, t)]) if (m, t) in ev.index else "" for t in tiers] for m in models}
    df = pd.DataFrame(rows, index=tiers).T
    df.index.name = "model"
    return md(df)


val = pd.read_csv(out / "eval_val.csv").set_index(["model", "slice"])
test = pd.read_csv(out / "eval_test.csv").set_index(["model", "slice"])
mods = [m for m in LABEL if m in test.index.get_level_values(0)]
diffs = [m for m in dict.fromkeys(test.index.get_level_values(0)) if m.startswith("diff_")]
parts = [
    "# Qwen3-VL-Embedding-8B (own int8 weights) against the 2B",
    "Task 14 item 4, `scripts/pipelines/run_qwen8b.sh`. 5-seed mean logits, cutoff = max balanced accuracy on val pairs. Rule fixed before any result: the 8B counts "
    "as better if its `_fb` val AUC is above the 2B `_fb` val AUC + 0.005.",
    "## Rule (val)", (out / "decision.txt").read_text().strip(),
    "## Val, balanced accuracy / ROC-AUC (no CIs, diagnostics)",
    table(val, [m for m in ("qwen", "qwen_fb", "qwen8b", "qwen8b_fb") if m in val.index.get_level_values(0)],
          lambda r: f"{r['bal']:.3f} / {r['auc']:.3f}", TIERS[:3]),
    "## Test, balanced accuracy [95% CI, movies resampled]", table(test, mods, lambda r: ci(r, "bal"), TIERS),
    "## Test, ROC-AUC [95% CI]", table(test, mods, lambda r: ci(r, "auc"), TIERS[:3]),
    "## Test, paired differences against MLP Qwen 2B `_fb` (identical pairs), balanced accuracy",
    table(test, diffs, lambda r: ci(r, "bal", "+"), TIERS[:3]),
    "## Test, paired differences against MLP Qwen 2B `_fb`, ROC-AUC", table(test, diffs, lambda r: ci(r, "auc", "+"), TIERS[:3]),
]
ref = out / "eval_test_ref8b.csv"
if ref.exists():  # task 15 (refeval step): the 8B `_fb` as reference
    rt = pd.read_csv(ref).set_index(["model", "slice"])
    rv = pd.read_csv(out / "eval_val_ref8b.csv").set_index(["model", "slice"])
    LABEL.update({"vlm4b": "zero-shot VLM 4B", "dinov3_fb": "MLP DINOv3 `_fb`", "dinov3_cos": "DINOv3 cosine"})
    rmods = [m for m in dict.fromkeys(rt.index.get_level_values(0)) if not m.startswith("diff_")]
    rdiffs = [m for m in dict.fromkeys(rt.index.get_level_values(0)) if m.startswith("diff_")]
    parts += [
        "# Task 15: the 8B `_fb` as reference (`run_qwen8b.sh refeval`)",
        "## Val, balanced accuracy / ROC-AUC (no CIs, diagnostics; VLM rows on their val subsample)",
        table(rv, rmods, lambda r: f"{r['bal']:.3f} / {r['auc']:.3f}", TIERS[:3]),
        "## Test, balanced accuracy [95% CI]", table(rt, rmods, lambda r: ci(r, "bal"), TIERS),
        "## Test, ROC-AUC [95% CI]", table(rt, rmods, lambda r: ci(r, "auc"), TIERS[:3]),
        "## Test, paired differences: model minus MLP Qwen 8B `_fb` (identical pairs), balanced accuracy",
        table(rt, rdiffs, lambda r: ci(r, "bal", "+"), TIERS[:3]),
        "## Test, paired differences: model minus MLP Qwen 8B `_fb`, ROC-AUC", table(rt, rdiffs, lambda r: ci(r, "auc", "+"), TIERS[:3]),
    ]
kf = out / "eval_kf3_test.csv"
if kf.exists():  # task 15 (run_qwen8b_keyframes.sh eval): the 8B on three keyframes, in the task 14 three-keyframe set
    kt = pd.read_csv(kf).set_index(["model", "slice"])
    kv = pd.read_csv(out / "eval_kf3_val.csv").set_index(["model", "slice"])
    k8 = pd.read_csv(out / "eval_kf3_test_ref8b.csv").set_index(["model", "slice"])
    names = {"qwen8b_fb_kf3": "MLP Qwen 8B `_fb`", "vlm4b_kf3": "zero-shot VLM 4B", "dinov3_clip_fb_kf3": "MLP DINOv3+CLIP `_fb`",
             "dinov3_fb_kf3": "MLP DINOv3 `_fb`", "qwen_fb_kf3": "MLP Qwen 2B `_fb`", "clip_full_fb_kf3": "MLP CLIP full `_fb`",
             "dinov3_cos_kf3": "DINOv3 cosine", "hist_kf3": "histogram", "ens3_vlm4b_kf3": "ensemble (VLM 4B + Qwen 2B `_fb` + DINOv3+CLIP `_fb`)"}
    LABEL.update(names)
    kmods = [m for m in names if (m, "all") in kt.index]
    kd = [m for m in dict.fromkeys(kt.index.get_level_values(0)) if m.startswith("diff_")]
    kd8 = [m for m in dict.fromkeys(k8.index.get_level_values(0)) if m.startswith("diff_")]
    parts += [
        "# Task 15: three keyframes per shot, the 8B added (`run_qwen8b_keyframes.sh`)",
        "Every scorer on all three keyframes (feature models: mean of the three normalized features; VLM 4B and histogram: mean score). Same rules.",
        "## Val, balanced accuracy / ROC-AUC (diagnostics)", table(kv, kmods, lambda r: f"{r['bal']:.3f} / {r['auc']:.3f}", TIERS[:3]),
        "## Test, balanced accuracy [95% CI]", table(kt, kmods, lambda r: ci(r, "bal"), TIERS),
        "## Test, ROC-AUC [95% CI]", table(kt, kmods, lambda r: ci(r, "auc"), TIERS[:3]),
        "## Test, paired differences: model minus VLM 4B (three keyframes), balanced accuracy", table(kt, kd, lambda r: ci(r, "bal", "+"), TIERS[:3]),
        "## Test, paired differences: model minus VLM 4B, ROC-AUC", table(kt, kd, lambda r: ci(r, "auc", "+"), TIERS[:3]),
        "## Test, paired differences: model minus MLP Qwen 8B `_fb` (three keyframes), balanced accuracy", table(k8, kd8, lambda r: ci(r, "bal", "+"), TIERS[:3]),
        "## Test, paired differences: model minus MLP Qwen 8B `_fb`, ROC-AUC", table(k8, kd8, lambda r: ci(r, "auc", "+"), TIERS[:3]),
    ]
for k, title in (("img1", "one keyframe (img_1)"), ("kf3", "three keyframes")):
    f = out / f"eval_ens8b_{k}_test.csv"
    if not f.exists():
        continue  # task 15 ens step (run_qwen8b_keyframes.sh ens): the reported ensemble with the 8B in place of the 2B (user, 2026-12-05)
    et = pd.read_csv(f).set_index(["model", "slice"])
    LABEL.update({"ens3_8b": "ensemble VLM 4B + Qwen 8B `_fb` + DINOv3+CLIP `_fb`", "ens3_2b": "ensemble VLM 4B + Qwen 2B `_fb` + DINOv3+CLIP `_fb`"})
    emods = [m for m in ("ens3_8b", "ens3_2b", "vlm4b") if (m, "all") in et.index]
    ed = [m for m in dict.fromkeys(et.index.get_level_values(0)) if m.startswith("diff_")]
    parts += [
        f"# Task 15: ensemble with the 8B, {title} (logistic regression on the VLM 4B's val pairs, `results/qwen8b/ens/`)",
        "## Test, balanced accuracy [95% CI]", table(et, emods, lambda r: ci(r, "bal"), TIERS[:3]),
        "## Test, ROC-AUC [95% CI]", table(et, emods, lambda r: ci(r, "auc"), TIERS[:3]),
        "## Test, paired differences: model minus the 8B ensemble, balanced accuracy / ROC-AUC",
        table(et, ed, lambda r: f"{ci(r, 'bal', '+')} / {ci(r, 'auc', '+')}", TIERS[:3]),
    ]
    vf = out / f"eval_ens8b_{k}_val.csv"
    if vf.exists():
        ev_ = pd.read_csv(vf).set_index(["model", "slice"])
        parts += [f"## Val, {title}, balanced accuracy / ROC-AUC (diagnostics, the VLM 4B's val pairs)",
                  table(ev_, ["ens3_8b", "ens3_2b"], lambda r: f"{r['bal']:.3f} / {r['auc']:.3f}", TIERS[:3])]
gain = out / "eval_kf_qwen8b_fb_test.csv"
if gain.exists():  # task 15: one against three keyframes for the 8B `_fb` (run_qwen8b_keyframes.sh eval)
    gt = pd.read_csv(gain).set_index(["model", "slice"])
    LABEL.update({"one": "8B `_fb`, img_1", "three": "8B `_fb`, three keyframes", "diff_three_minus_one": "three minus one (paired)"})
    parts += ["# Task 15: MLP Qwen 8B `_fb`, one against three keyframes (test)",
              table(gt, ["one", "three", "diff_three_minus_one"],
                    lambda r: f"{ci(r, 'bal', '+' if r.name[0].startswith('diff') else '')} / {ci(r, 'auc', '+' if r.name[0].startswith('diff') else '')}", TIERS[:3])]
(out / "qwen8b.md").write_text("\n\n".join(parts) + "\n")
print(f"wrote {out / 'qwen8b.md'}")
EOF
      ;;
    *) echo "unknown step $step"; exit 1 ;;
  esac
done
