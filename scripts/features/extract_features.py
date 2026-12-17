#!/usr/bin/env python3
"""Extract frozen image features for the shots that appear in data/pairs.csv, one .npy per movie.

Usage:
  HF_HUB_OFFLINE=1 python3 -I scripts/features/extract_features.py --pairs data/pairs.csv --frames frames \
      --model dino --model-path /home/jerry/models/dino-vitb16 --out-dir features/dino [--limit 5] [--batch-size 128]

Models and what is saved (raw, NOT normalized: L2-normalize at use time, `f / np.linalg.norm(f, axis=1, keepdims=True)`):
  dino  ViT-B/16, CLS token of the last layer (768-d). The HF processor resizes the whole frame to 224x224 (no crop).
  dinov3  DINOv3 ViT-B/16 (LVD-1689M), CLS token after the final norm (768-d, register tokens dropped), same 224x224 resize, task 14.
  clip  ViT-B/16, projected image embedding (512-d). The processor resizes the short side to 224 and center-crops, so the
        left and right sides of a wide frame are cut.
  clip_full  the same CLIP model on the whole frame resized to 224x224 (no crop, squashed like dino), task 11.
  qwen  Qwen3-VL-Embedding-2B via its bundled Qwen3VLEmbedder, last-token embedding (2048-d), full frame, bf16.
        With --int8-group 32 and the Embedding-8B path: the 8B (4096-d) as own int8 weights (int8_qwen.py), task 14 item 4.
Per movie: <out-dir>/<imdb_id>.npy (float32 [n, d]) and <imdb_id>.shots.npy (int32 [n], the shot id of each row, sorted).
With --mask-boxes the frame is blacked out (people, or same-size random boxes) before the model sees it (scripts/blackout/blackout.py).
Task 11: --keyframe 0|2 reads img_0 / img_2 instead of the middle keyframe; --downscale F shrinks the frame by F (box filter, like a
lower-resolution capture) before the model's own resize, so the model sees the same input size with less detail.
Only the middle keyframe (img_1) of shots used by pairs.csv is extracted (including shots of the partner movie in
other_movie rows). Resumable: a movie with both files is skipped, files are written atomically. <out-dir>/timing.json
records images per second, measured after the first batch so the one-off GPU warmup is not counted.
"""
import argparse
import csv
import importlib.util
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset


def shots_per_movie(pairs_csv: str, splits: list[str] | None = None) -> dict[str, list[int]]:
    """All (movie, shot) used by any pair (of `splits`, default all), parsed from the frame paths `<imdb>/shot_XXXX_img_1.jpg`.
    Partner movies of other_movie pairs are always in the pair's own split (checked 2026-12-04), so a split filter never leaves a
    movie half extracted."""
    shots: dict[str, set[int]] = defaultdict(set)
    for r in csv.DictReader(open(pairs_csv)):
        if splits and r["split"] not in splits:
            continue
        for key in ("path_a", "path_b"):
            movie, name = r[key].split("/")
            shots[movie].add(int(name[5:9]))
    return {m: sorted(s) for m, s in sorted(shots.items())}


class FrameDataset(Dataset):
    """Loads one keyframe and applies `prepare` (a tensor transform, or identity so the model gets a PIL image)."""

    def __init__(self, items: list[tuple[str, int]], frames: str, prepare: Callable[[Image.Image], Any],
                 masker: Callable[[str, int, Image.Image], Image.Image] | None = None, keyframe: int = 1,
                 downscale: float = 1.0, gray: bool = False) -> None:
        self.items, self.frames, self.prepare, self.masker = items, frames, prepare, masker
        self.keyframe, self.downscale, self.gray = keyframe, downscale, gray

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int) -> tuple[tuple[str, int], Any]:
        movie, shot = self.items[i]
        img = Image.open(os.path.join(self.frames, movie, f"shot_{shot:04d}_img_{self.keyframe}.jpg")).convert("RGB")
        if self.masker:  # task 8 person / random-region blackout, applied before the model's own resize
            img = self.masker(movie, shot, img)
        if self.downscale < 1.0:  # task 11 resolution test: average pixels down, the processor then resizes back up
            img = img.resize((max(1, round(img.width * self.downscale)), max(1, round(img.height * self.downscale))), Image.BOX)
        if self.gray:  # task 13 B4: drop color, keep luminance, three equal channels for the RGB model
            img = img.convert("L").convert("RGB")
        return self.items[i], self.prepare(img)


def patch_embed_as_linear(pe: torch.nn.Module) -> None:
    """Run Qwen's patch-embedding Conv3d as the matmul it is (kernel == stride, so each patch is an independent linear map).

    On this ROCm build the Conv3d goes through MIOpen, which crashed at batch 32 ("invalid argument") and re-tuned for every
    new image size (frame widths differ per movie), cutting throughput about 5x. A plain linear layer gives the same numbers
    with no MIOpen and no per-shape tuning.
    """
    w = pe.proj.weight.detach().reshape(pe.embed_dim, -1)  # [embed, in_channels * temporal * patch * patch]
    b = pe.proj.bias.detach()
    pe.forward = lambda x: torch.nn.functional.linear(x.reshape(-1, w.shape[1]).to(w.dtype), w, b)


def build_encoder(name: str, path: str, device: str, gpu_gib: float = 0.0, int8_group: int = 0) -> tuple[Callable[[Image.Image], Any], Callable[[list], np.ndarray], Callable]:
    """Return (prepare, encode, collate): per-image preprocessing, batch -> float32 numpy [b, d], and the collate fn."""
    if name in ("dino", "dinov3", "clip", "clip_full"):
        from transformers import AutoImageProcessor, AutoModel, CLIPModel, ViTModel

        # clip_full: exact 224x224 resize and no center crop, so CLIP sees the frame edges that the crop drops
        extra = {"do_center_crop": False, "size": {"height": 224, "width": 224}} if name == "clip_full" else {}
        proc = AutoImageProcessor.from_pretrained(path, **extra)
        prepare = lambda im: proc(images=[im], return_tensors="pt")["pixel_values"][0]
        if name == "dino":
            model = ViTModel.from_pretrained(path, add_pooling_layer=False).to(device).eval()
            run = lambda x: model(pixel_values=x).last_hidden_state[:, 0]
        elif name == "dinov3":  # pooler_output = normed CLS (token 0; the 4 register tokens follow it)
            model = AutoModel.from_pretrained(path, attn_implementation="sdpa").to(device).eval()
            run = lambda x: model(pixel_values=x).pooler_output
        else:
            model = CLIPModel.from_pretrained(path).to(device).eval()
            run = lambda x: model.visual_projection(model.vision_model(pixel_values=x).pooler_output)

        @torch.inference_mode()
        def encode(x: torch.Tensor) -> np.ndarray:
            return run(x.to(device)).float().cpu().numpy()

        return prepare, encode, torch.utils.data.default_collate

    # qwen: the embedder lives in the model snapshot; normalize=False keeps the raw last-token state (it normalizes in
    # bf16 by default, which leaves norms slightly off 1)
    if int8_group:  # Qwen3-VL-Embedding-8B as own int8 weights, every layer on the GPU (scripts/features/int8_qwen.py, pilot in NOTES)
        sys.path[:0] = [str(d) for d in Path(__file__).resolve().parents[1].iterdir() if d.is_dir()]
        from int8_qwen import build

        emb, errs = build(path, int8_group, device)
        print(f"int8 group {int8_group}: relative weight error mean {np.mean(errs):.5f}, max {np.max(errs):.5f}", flush=True)
    else:
        spec = importlib.util.spec_from_file_location("qwen3_vl_embedding", Path(path) / "scripts" / "qwen3_vl_embedding.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        extra = {}
        if gpu_gib:  # Qwen3-VL-Embedding-8B (16.3 GB) does not fit: keep gpu_gib GiB of weights on the GPU, the last layers in RAM
            extra = {"device_map": "auto", "max_memory": {0: f"{gpu_gib}GiB", "cpu": "24GiB"}}
            # the bundled embedder calls .to(cuda) after loading, which accelerate refuses for an offloaded model; the model is
            # already placed, so make .to a no-op on the loaded instance (accelerate wraps .to per instance, a class patch is shadowed)
            load = mod.Qwen3VLForEmbedding.from_pretrained

            def load_placed(*args: Any, **kwargs: Any) -> torch.nn.Module:
                model = load(*args, **kwargs)
                model.to = lambda *a, **k: model
                return model

            mod.Qwen3VLForEmbedding.from_pretrained = load_placed
        emb = mod.Qwen3VLEmbedder(model_name_or_path=path, dtype=torch.bfloat16, attn_implementation="sdpa", **extra)
        patch_embed_as_linear(emb.model.visual.patch_embed)

    def encode_qwen(imgs: list[Image.Image]) -> np.ndarray:
        return emb.process([{"image": im} for im in imgs], normalize=False).float().cpu().numpy()

    return (lambda im: im), encode_qwen, lambda batch: batch


def save_movie(out_dir: Path, movie: str, shots: list[int], feats: list[np.ndarray]) -> None:
    """Write shots first and features last, each via a temp file, so a movie is done only when both files exist."""
    tmp_s, tmp_f = out_dir / f"{movie}.shots.tmp.npy", out_dir / f"{movie}.tmp.npy"
    np.save(tmp_s, np.asarray(shots, dtype=np.int32))
    np.save(tmp_f, np.stack(feats).astype(np.float32))
    os.replace(tmp_s, out_dir / f"{movie}.shots.npy")
    os.replace(tmp_f, out_dir / f"{movie}.npy")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--frames", required=True)
    ap.add_argument("--model", required=True, choices=["dino", "dinov3", "clip", "clip_full", "qwen"])
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0, help="only the first N movies (sorted), for a pilot run")
    ap.add_argument("--movies", nargs="+", default=None, help="explicit movie ids")
    ap.add_argument("--mask-boxes", default=None, help="task 8: detect_people.py output dir; black out people (see --mask-mode)")
    ap.add_argument("--mask-mode", default="person", choices=["person", "random", "person_shift", "largest", "largest_shift", "keep", "keep_shift"], help="see scripts/blackout/blackout.py")
    ap.add_argument("--mask-score", type=float, default=0.5, help="detector score cutoff for the boxes used")
    ap.add_argument("--keyframe", type=int, default=1, choices=[0, 1, 2], help="task 11: which of the 3 keyframes per shot")
    ap.add_argument("--downscale", type=float, default=1.0, help="task 11: shrink the frame by this factor first (e.g. 0.5)")
    ap.add_argument("--gray", action="store_true", help="task 13 B4: grayscale frames (luminance copied to R, G, B)")
    ap.add_argument("--vram-frac", type=float, default=0.5, help="per-process GPU memory cap (fraction of 16 GiB)")
    ap.add_argument("--gpu-gib", type=float, default=0, help="qwen only: GPU weight budget in GiB, the rest offloaded to RAM (8B)")
    ap.add_argument("--int8-group", type=int, default=0, help="qwen only: own int8 weights with this group size (8B: 32), see int8_qwen.py")
    ap.add_argument("--splits", nargs="+", default=None, choices=["train", "val", "test"], help="only movies whose pairs are in these splits")
    ap.add_argument("--mask-regions", default=None, help="task 13 D3: segment_regions.py output dir; black out --region")
    ap.add_argument("--region", default="person", choices=["person", "structure", "nature", "objects"])
    ap.add_argument("--region-shift", action="store_true", help="task 13 D3: black out the region mask moved (area-matched control)")
    a = ap.parse_args()

    need = shots_per_movie(a.pairs, a.splits)
    movies = a.movies or list(need)[: a.limit or None]
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    pending = [m for m in movies if not ((out / f"{m}.npy").exists() and (out / f"{m}.shots.npy").exists())]
    print(f"{len(movies)} movies, {len(movies) - len(pending)} already done, {len(pending)} to do", flush=True)
    if not pending:
        return

    if torch.cuda.is_available():
        # 0.5 = the project default; the user allows more (2026-12-03) if total VRAM stays well below 16 GB (check rocm-smi in the pilot)
        torch.cuda.set_per_process_memory_fraction(a.vram_frac)
    prepare, encode, collate = build_encoder(a.model, a.model_path, "cuda" if torch.cuda.is_available() else "cpu", a.gpu_gib, a.int8_group)
    items = [(m, s) for m in pending for s in need[m]]
    masker = None
    if a.mask_boxes:
        sys.path[:0] = [str(d) for d in Path(__file__).resolve().parents[1].iterdir() if d.is_dir()]
        from blackout import Blackout

        masker = Blackout(a.mask_boxes, a.mask_mode, a.mask_score)
    if a.mask_regions:
        assert not a.mask_boxes, "one masker at a time"
        sys.path[:0] = [str(d) for d in Path(__file__).resolve().parents[1].iterdir() if d.is_dir()]
        from blackout import RegionBlackout

        masker = RegionBlackout(a.mask_regions, a.region, a.region_shift)
    loader = DataLoader(FrameDataset(items, a.frames, prepare, masker, a.keyframe, a.downscale, a.gray), batch_size=a.batch_size, num_workers=a.workers,
                        shuffle=False, collate_fn=lambda b: ([x[0] for x in b], collate([x[1] for x in b])))

    buf: dict[str, list[np.ndarray]] = defaultdict(list)
    t_start = time.time()
    t_after_first, n_after_first, n_done, done_movies = None, 0, 0, 0
    for ids, x in loader:
        feats = encode(x)
        if t_after_first is None:  # the first batch pays the one-off GPU kernel warmup, so time from here on
            t_after_first = time.time()
        else:
            n_after_first += len(ids)
        n_done += len(ids)
        for (movie, _), f in zip(ids, feats):
            buf[movie].append(f)
            if len(buf[movie]) == len(need[movie]):  # items are ordered by movie, so a full buffer is a finished movie
                save_movie(out, movie, need[movie], buf.pop(movie))
                done_movies += 1
                if done_movies % 20 == 0 or done_movies == len(pending):
                    print(f"  {done_movies}/{len(pending)} movies, {n_done}/{len(items)} images, "
                          f"{time.time() - t_start:.0f}s", flush=True)
    steady = time.time() - t_after_first
    stats = {"model": a.model, "movies": len(pending), "images": len(items), "total_s": round(time.time() - t_start, 1),
             "warmup_and_first_batch_s": round(t_after_first - t_start, 1),
             "images_per_s_steady": round(n_after_first / steady, 1) if steady > 0 else None, "batch_size": a.batch_size}
    (out / "timing.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats), flush=True)


if __name__ == "__main__":
    main()
