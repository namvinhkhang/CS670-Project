#!/usr/bin/env python3
"""Task 13 D3: semantic region maps for every shot keyframe (img_1 of the shots in pairs.csv), grouped into four region types.

Usage (GPU, offline after the first download):
  MIOPEN_FIND_MODE=FAST /home/jerry/miniconda3/envs/movienet/bin/python -I scripts/blackout/segment_regions.py --pairs data/pairs.csv --frames frames \
      --model nvidia/segformer-b2-finetuned-ade-512-512 --out-dir data/regions [--limit 2 --device cpu]

SegFormer-B2 trained on ADE20K (150 classes) at a fixed 320x512 input (keeps the frame's aspect ratio of about 1.65; one input shape, so
MIOpen tunes once; fp32). The decode head's two 1x1 convolutions run as the equivalent matmul (identical logits, measured max difference
0.0): through MIOpen the 3072-channel fuse conv asked for a 3 GiB workspace at batch 16. Speed measured 50 images/s against 30 at 512x512.
Logits are upsampled to a fixed 120x200 grid (half the 240p frame), argmax, and each class is mapped to a group (fixed before any result was seen):
  0 person     ADE `person`
  1 structure  built surfaces and fixed architecture: wall, floor, ceiling, building, road, door, window, stairs, fence, ...
  2 nature     sky, tree, grass, earth, mountain, water, plants, ...
  3 objects    every other class (furniture, vehicles, screens, lamps, textiles, small things)
Writes <out-dir>/<movie>.npz (shots int32 [n], groups uint8 [n, 120, 200]), atomically; a movie with a file is skipped (resumable).
blackout.RegionBlackout resizes a group's mask to the frame (nearest) and blacks it out, or the same mask moved (area-matched control).
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path[:0] = [str(d) for d in Path(__file__).resolve().parents[1].iterdir() if d.is_dir()]  # python -I drops the script dir from sys.path
from extract_features import FrameDataset, shots_per_movie  # noqa: E402

GRID = (120, 200)  # (h, w) of the stored maps
GROUPS = ("person", "structure", "nature", "objects")
STRUCTURE = {"wall", "building", "floor", "ceiling", "road", "windowpane", "sidewalk", "door", "house", "fence", "railing", "column",
             "skyscraper", "fireplace", "grandstand", "path", "stairs", "runway", "screen door", "stairway", "bridge", "hovel", "tower",
             "awning", "booth", "dirt track", "bannister", "escalator", "stage", "canopy", "swimming pool", "step", "pier"}
NATURE = {"sky", "tree", "grass", "earth", "mountain", "plant", "water", "sea", "field", "rock", "sand", "river", "flower", "hill", "palm",
          "land", "waterfall", "lake"}


def group_lut(id2label: dict) -> np.ndarray:
    """ADE class id -> group code (uint8)."""
    names = {int(i): n.strip() for i, n in id2label.items()}
    missing = (STRUCTURE | NATURE | {"person"}) - set(names.values())
    assert not missing, f"group names not in the label set: {missing}"
    lut = np.full(len(names), GROUPS.index("objects"), np.uint8)
    for i, n in names.items():
        lut[i] = 0 if n == "person" else 1 if n in STRUCTURE else 2 if n in NATURE else 3
    return lut


def conv1x1_as_linear(conv: torch.nn.Conv2d) -> None:
    """Run a 1x1 convolution as the per-pixel matmul it is (no MIOpen workspace, same numbers)."""
    w = conv.weight.detach()[:, :, 0, 0]
    b = conv.bias.detach()[None, :, None, None] if conv.bias is not None else None
    conv.forward = lambda x: torch.einsum("oc,bchw->bohw", w, x) + (0 if b is None else b)


def save(out: Path, movie: str, shots: list[int], maps: list[np.ndarray]) -> None:
    tmp = out / f"{movie}.tmp.npz"
    np.savez_compressed(tmp, shots=np.asarray(shots, np.int32), groups=np.stack(maps))
    os.replace(tmp, out / f"{movie}.npz")  # atomic: a crash never leaves a half-written movie that counts as done


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--frames", required=True)
    ap.add_argument("--model", required=True, help="hub id or local path of a SegFormer ADE20K checkpoint")
    ap.add_argument("--revision", default=None)
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--batch-size", type=int, default=16)  # 4.5 GiB peak at 320x512; 32 ran out of memory under the 50% cap
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0, help="only the first N movies, for a pilot")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    from transformers import SegformerForSemanticSegmentation, SegformerImageProcessor

    need = shots_per_movie(a.pairs)
    movies = list(need)[: a.limit or None]
    a.out_dir.mkdir(parents=True, exist_ok=True)
    pending = [m for m in movies if not (a.out_dir / f"{m}.npz").exists()]
    print(f"{len(movies)} movies, {len(pending)} to do", flush=True)
    if not pending:
        return
    if a.device == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.5)  # project default cap; the model is small
    proc = SegformerImageProcessor.from_pretrained(a.model, revision=a.revision, size={"height": 320, "width": 512})  # + ImageNet normalization
    model = SegformerForSemanticSegmentation.from_pretrained(a.model, revision=a.revision).to(a.device).eval()
    for mod in model.modules():
        if isinstance(mod, torch.nn.Conv2d) and mod.kernel_size == (1, 1) and mod.groups == 1:
            conv1x1_as_linear(mod)
    lut = torch.from_numpy(group_lut(model.config.id2label)).to(a.device)
    items = [(m, s) for m in pending for s in need[m]]
    prepare = lambda im: proc(images=[im], return_tensors="pt")["pixel_values"][0]  # noqa: E731
    loader = DataLoader(FrameDataset(items, a.frames, prepare), batch_size=a.batch_size, num_workers=a.workers, shuffle=False,
                        collate_fn=lambda b: ([x[0] for x in b], torch.stack([x[1] for x in b])))

    buf: dict[str, list[np.ndarray]] = {}
    t0, t_first, n_first, done = time.time(), None, 0, 0
    with torch.no_grad():
        for ids, x in loader:
            logits = model(pixel_values=x.to(a.device)).logits  # [b, 150, 128, 128]
            # upsample in chunks of 16: the whole batch at once asked for 3 GiB (fp32 [64, 150, 120, 200] plus temporaries)
            groups = torch.cat([lut[torch.nn.functional.interpolate(c.float(), size=GRID, mode="bilinear", align_corners=False).argmax(1)]
                                for c in logits.split(16)]).cpu().numpy()  # [b, 120, 200] group codes
            if t_first is None:
                t_first = time.time()
            else:
                n_first += len(ids)
            for (movie, _), g in zip(ids, groups):
                buf.setdefault(movie, []).append(g)
                if len(buf[movie]) == len(need[movie]):  # items are ordered by movie
                    save(a.out_dir, movie, need[movie], buf.pop(movie))
                    done += 1
                    if done % 20 == 0 or done == len(pending):
                        print(f"  {done}/{len(pending)} movies, {time.time() - t0:.0f}s", flush=True)
    steady = time.time() - t_first
    stats = {"model": a.model, "images": len(items), "total_s": round(time.time() - t0, 1),
             "images_per_s_steady": round(n_first / steady, 1) if steady > 0 and n_first else None}
    if a.device == "cuda":
        stats["peak_gib"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
    (a.out_dir / "timing.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats), flush=True)


if __name__ == "__main__":
    main()
