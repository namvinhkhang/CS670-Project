#!/usr/bin/env python3
"""Zero-shot VLM baseline: Qwen3-VL-2B-Instruct is shown both keyframes and asked if they come from the same scene.

Usage (GPU, offline):
  HF_HUB_OFFLINE=1 python3 -I scripts/models/vlm_baseline.py score --pairs data/pairs.csv --frames frames \
      --model /home/jerry/models/Qwen3-VL-2B-Instruct --subsample data/vlm_subsample.csv --scores results/vlm_scores.csv
  python3 -I scripts/models/vlm_baseline.py eval --pairs data/pairs.csv --hist data/pair_hist.csv --features-root features \
      --subsample data/vlm_subsample.csv --scores results/vlm_scores.csv --baselines results/baselines.csv \
      --out results/vlm_baseline.csv

`score`: draws a FIXED balanced subsample of the main set (seed 0, written once to --subsample and then reused): per split
half positives, a quarter neighbor negatives, a quarter far negatives (the tier mix of the main set is about 50/50).
Default sizes: 2,000 test pairs and 500 val pairs (val only picks the cutoff); `--n-test 0` keeps every test pair. Each pair is scored as
logit("Yes") - logit("No") at the first answer token, in both frame orders, and the two scores are averaged.
Resumable: pairs already in --scores are skipped; scores are appended after every batch. Writes pairs/second to
<scores>.timing.json (steady, after the first batch).
`eval`: VLM cutoff from the val subsample (max balanced accuracy), then accuracy and ROC-AUC per tier on the test
subsample, next to random, histogram, DINO, CLIP and Qwen-embedding cosine on the SAME pairs (their cutoffs are the full
val ones from results/baselines.csv, subset all). Learned models are added the same way in task 7 via pair_id.
"""
import argparse
import csv
import importlib.util
import json
import time
from pathlib import Path

import numpy as np

PROMPT = "Do these two movie frames come from the same scene? Answer Yes or No."


def draw_subsample(rows: list[dict], sizes: dict[str, int], seed: int) -> list[tuple[int, str, int, str]]:
    """(pair_id, split, label, tier) for a balanced subsample: n/2 positives, n/4 neighbor, n/4 far per split."""
    rng = np.random.default_rng(seed)
    out = []
    for split, n in sizes.items():
        if n == 0:  # 0 means every main-set pair of the split
            out += [(i, split, int(r["label"]), r["tier"]) for i, r in enumerate(rows) if r["main"] == "1" and r["split"] == split]
            continue
        for tier, k in (("same_scene", n // 2), ("neighbor", n // 4), ("far", n // 4)):
            ids = [i for i, r in enumerate(rows) if r["main"] == "1" and r["split"] == split and r["tier"] == tier]
            pick = sorted(rng.choice(ids, size=k, replace=False).tolist())
            out += [(i, split, int(rows[i]["label"]), tier) for i in pick]
    return out


def run_score(a: argparse.Namespace) -> None:
    import torch
    from PIL import Image
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    rows = list(csv.DictReader(open(a.pairs)))
    sub_path = Path(a.subsample)
    if not sub_path.exists():
        sub = draw_subsample(rows, {"val": a.n_val, "test": a.n_test}, a.seed)
        with open(sub_path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["pair_id", "split", "label", "tier"])
            w.writerows(sub)
    sub = [(int(r["pair_id"]), r["split"]) for r in csv.DictReader(open(sub_path))]
    if a.limit:  # smoke test: first few per split
        sub = [x for sp in ("val", "test") for x in [y for y in sub if y[1] == sp][: a.limit]]

    scores_path = Path(a.scores)
    done = {int(r["pair_id"]) for r in csv.DictReader(open(scores_path))} if scores_path.exists() else set()
    todo = [x for x in sub if x[0] not in done]
    todo.sort(key=lambda x: x[1] != "val")  # val first: it is what picks the cutoff
    print(f"{len(sub)} pairs in subsample, {len(done)} done, {len(todo)} to do", flush=True)
    if not todo:
        return

    # 0.5 = the project default; the user allowed more (2026-12-03) as long as total VRAM stays well below 16 GB (4B: 0.75)
    torch.cuda.set_per_process_memory_fraction(a.vram_frac)
    if a.gpu_gib:  # model larger than the cap (4B, 8B): keep the 50% cap, offload the last decoder layers to CPU RAM
        # accelerate moves the CPU-placed layers' weights to the GPU one layer at a time during each forward
        model = Qwen3VLForConditionalGeneration.from_pretrained(
            a.model, dtype=torch.bfloat16, attn_implementation="sdpa", device_map="auto",
            max_memory={0: f"{a.gpu_gib}GiB", "cpu": "24GiB"}).eval()
        placed = list(model.hf_device_map.values())
        assert model.hf_device_map.get("model.visual", 0) == 0, "vision tower must sit on the GPU (patch-embed workaround)"
        print(f"device map: {placed.count(0)} modules on GPU, {placed.count('cpu')} on CPU", flush=True)
    else:
        model = Qwen3VLForConditionalGeneration.from_pretrained(
            a.model, dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda").eval()
    # same MIOpen Conv3d crash as in task 4: run the patch embedding as the equivalent linear layer
    spec = importlib.util.spec_from_file_location("extract_features", Path(__file__).resolve().parents[1] / "features" / "extract_features.py")
    ef = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ef)
    ef.patch_embed_as_linear(model.model.visual.patch_embed)
    processor = AutoProcessor.from_pretrained(a.model)
    processor.tokenizer.padding_side = "left"  # last position is then the answer position for every row
    tok = processor.tokenizer
    yes_id, no_id = tok.encode("Yes", add_special_tokens=False)[0], tok.encode("No", add_special_tokens=False)[0]
    text = processor.apply_chat_template(
        [{"role": "user", "content": [{"type": "image"}, {"type": "image"}, {"type": "text", "text": PROMPT}]}],
        add_generation_prompt=True, tokenize=False)

    @torch.no_grad()
    def score_batch(image_pairs: list[tuple[Image.Image, Image.Image]]) -> np.ndarray:
        """Yes-minus-No logit for each (first frame, second frame) in the batch."""
        inputs = processor(text=[text] * len(image_pairs), images=[im for p in image_pairs for im in p],
                           return_tensors="pt", padding=True).to("cuda")
        logits = model(**inputs, logits_to_keep=1).logits[:, -1].float()  # only the next-token logits are needed
        return (logits[:, yes_id] - logits[:, no_id]).cpu().numpy()

    def load(path: str) -> Image.Image:
        assert path.endswith("_img_1.jpg"), path
        return Image.open(Path(a.frames) / f"{path[:-5]}{a.keyframe}.jpg").convert("RGB")  # same keyframe index on both shots

    new_file = not scores_path.exists()
    t_start, t_after_first, n_after_first = time.time(), None, 0
    with open(scores_path, "a", newline="") as f:
        w = csv.writer(f)
        if new_file:
            w.writerow(["pair_id", "split", "score_ab", "score_ba", "score"])
        for k in range(0, len(todo), a.batch_pairs):
            chunk = todo[k:k + a.batch_pairs]
            imgs = [(load(rows[i]["path_a"]), load(rows[i]["path_b"])) for i, _ in chunk]
            s = score_batch(imgs + [(b, x) for x, b in imgs])  # both frame orders in one batch
            ab, ba = s[:len(chunk)], s[len(chunk):]
            for (i, sp), x, y in zip(chunk, ab, ba):
                w.writerow([i, sp, f"{x:.4f}", f"{y:.4f}", f"{(x + y) / 2:.4f}"])
            f.flush()
            if t_after_first is None:  # the first batch pays the GPU warmup
                t_after_first = time.time()
            else:
                n_after_first += len(chunk)
            if (k // a.batch_pairs) % 10 == 0:
                print(f"  {k + len(chunk)}/{len(todo)} pairs, {time.time() - t_start:.0f}s", flush=True)
    steady = time.time() - t_after_first
    stats = {"prompt": PROMPT, "model": str(a.model), "pairs": len(todo), "total_s": round(time.time() - t_start, 1),
             "pairs_per_s_steady": round(n_after_first / steady, 2) if steady > 0 and n_after_first else None,
             "batch_pairs": a.batch_pairs, "peak_gib": round(torch.cuda.max_memory_allocated() / 2**30, 1)}
    Path(str(scores_path) + ".timing.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats), flush=True)


def run_eval(a: argparse.Namespace) -> None:
    spec = importlib.util.spec_from_file_location("baselines", Path(__file__).with_name("baselines.py"))
    bl = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bl)  # reuse the cosine and cutoff code from task 5 so every score is computed the same way

    rows = list(csv.DictReader(open(a.pairs)))
    hist = [float(r["hist_sim"]) for r in csv.DictReader(open(a.hist))]
    sub = list(csv.DictReader(open(a.subsample)))
    vlm = {int(r["pair_id"]): float(r["score"]) for r in csv.DictReader(open(a.scores))}
    assert all(int(r["pair_id"]) in vlm for r in sub), "scores missing for part of the subsample, run `score` first"
    fixed_cut = {(r["score"], r["tier"]): float(r["val_cutoff"]) for r in csv.DictReader(open(a.baselines))
                 if r["subset"] == "all" and r["split"] == "val"}

    ids = np.array([int(r["pair_id"]) for r in sub])
    split = np.array([r["split"] for r in sub])
    label = np.array([int(r["label"]) for r in sub])
    tier = np.array([r["tier"] for r in sub])
    sub_rows = [rows[i] for i in ids]
    scores = {"vlm": np.array([vlm[i] for i in ids]), "random": np.random.default_rng(0).random(len(ids)),
              "hist": np.array([hist[i] for i in ids])}
    for name in ("dino", "clip", "qwen"):
        scores[name] = bl.cosine_scores(sub_rows, Path(a.features_root) / name)

    out = []
    for name, sc in scores.items():
        v = split == "val"
        cut = fixed_cut[(name, "all")] if name != "vlm" else bl.val_cutoff(sc[v], label[v])
        for t in ("all", "neighbor", "far"):
            m = (split == "test") & ((label == 1) | (t == "all") | (tier == t))  # all positives plus that tier's negatives
            bal, auc = bl.metrics(sc[m], label[m], cut)
            out.append([name, t, int((m & (label == 1)).sum()), int((m & (label == 0)).sum()),
                        f"{cut:.4f}", f"{bal:.4f}", f"{auc:.4f}"])
    with open(a.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["score", "tier", "n_pos", "n_neg", "cutoff", "bal_acc", "auc"])
        w.writerows(out)
    in_sub = set(ids.tolist())
    pairs_ab_ba = np.array([(float(r["score_ab"]), float(r["score_ba"])) for r in csv.DictReader(open(a.scores))
                            if int(r["pair_id"]) in in_sub])
    vlm_cut = float([r[4] for r in out if r[0] == "vlm"][0])
    print(f"VLM: corr(score_ab, score_ba) = {np.corrcoef(pairs_ab_ba.T)[0, 1]:.3f}, "
          f"share of test pairs predicted same at the val cutoff = {(scores['vlm'][split == 'test'] >= vlm_cut).mean():.3f}")
    for r in out:
        print(f"{r[0]:7s}{r[1]:10s}{r[2]:>6d}{r[3]:>6d} cutoff {r[4]:>8s} bal_acc {r[5]} auc {r[6]}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["score", "eval"])
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--subsample", required=True)
    ap.add_argument("--scores", required=True)
    ap.add_argument("--frames")
    ap.add_argument("--model")
    ap.add_argument("--n-test", type=int, default=2000)
    ap.add_argument("--n-val", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batch-pairs", type=int, default=8, help="pairs per batch (each is scored in 2 orders)")
    ap.add_argument("--limit", type=int, default=0, help="smoke test: only the first N pairs of each split")
    ap.add_argument("--gpu-gib", type=float, default=0, help="GPU weight budget in GiB; 0 = whole model on the GPU")
    ap.add_argument("--vram-frac", type=float, default=0.5, help="per-process GPU memory cap (fraction of 16 GiB)")
    ap.add_argument("--keyframe", type=int, default=1, choices=[0, 1, 2], help="task 14: score img_<k> of both shots instead of the middle one")
    ap.add_argument("--hist")
    ap.add_argument("--features-root")
    ap.add_argument("--baselines")
    ap.add_argument("--out")
    a = ap.parse_args()
    run_score(a) if a.mode == "score" else run_eval(a)


if __name__ == "__main__":
    main()
