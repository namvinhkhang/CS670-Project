#!/usr/bin/env python3
"""Detect people on img_1 of every shot used by data/pairs.csv with torchvision Faster R-CNN (COCO, class 1 = person).

Usage:
  python3 -I scripts/blackout/detect_people.py --pairs data/pairs.csv --frames frames \
      --weights /home/jerry/models/fasterrcnn/fasterrcnn_resnet50_fpn_v2_coco-dd69338a.pth --out-dir data/boxes \
      [--min-size 480 --batch-size 16 --score 0.3 --limit 5 --movies tt0047396 ...]

Per movie `<out-dir>/<imdb_id>.npz`: `shots` int32 [n] (sorted shot ids, the same set extract_features.py uses), `offsets`
int32 [n+1] and `boxes` float32 [m, 5] = x1, y1, x2, y2 as FRACTIONS of the frame width/height (resolution independent, like the
MovieNet share) and the detector score; shot i owns boxes[offsets[i]:offsets[i+1]]. Boxes below --score are dropped here, so a
stricter cutoff can be applied later but a looser one cannot. Resumable (a movie with an .npz is skipped, atomic writes).
Only the cap-limited GPU is used: the process is held to 50% of VRAM (a full card crashed the machine before).
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

# MIOpen otherwise searches kernels for every new batch shape (153 s at batch 16, a new size per movie width); FAST uses
# the built-in heuristics and ran at 47 img/s from the first batch. Must be set before torch loads.
os.environ.setdefault("MIOPEN_FIND_MODE", "FAST")

import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.models.detection import fasterrcnn_resnet50_fpn_v2
from torchvision.transforms.functional import pil_to_tensor

sys.path[:0] = [str(d) for d in Path(__file__).resolve().parents[1].iterdir() if d.is_dir()]
from extract_features import shots_per_movie  # noqa: E402

VRAM_FRACTION = 0.5
PERSON = 1  # COCO category id


class Frames(Dataset):
    def __init__(self, items: list[tuple[str, int]], frames: str) -> None:
        self.items, self.frames = items, frames

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int) -> tuple[tuple[str, int], torch.Tensor]:
        movie, shot = self.items[i]
        img = Image.open(os.path.join(self.frames, movie, f"shot_{shot:04d}_img_1.jpg")).convert("RGB")
        return self.items[i], pil_to_tensor(img)  # uint8 [3, h, w], scaled to float inside the detector


def load_detector(weights: str, min_size: int, score: float, device: str) -> torch.nn.Module:
    """COCO Faster R-CNN v2. weights_only load: the .pth is a pickle and must not run code."""
    model = fasterrcnn_resnet50_fpn_v2(weights=None, weights_backbone=None, min_size=min_size, max_size=int(min_size * 2),
                                       box_score_thresh=score)
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    return model.to(device).eval()


@torch.inference_mode()
def detect(model: torch.nn.Module, imgs: list[torch.Tensor], device: str) -> list[np.ndarray]:
    """Per image an [k, 5] array of person boxes (fractions of the frame) with scores."""
    out = []
    for img, res in zip(imgs, model([(i.to(device).float() / 255) for i in imgs])):
        keep = res["labels"] == PERSON
        h, w = img.shape[1:]
        b = torch.cat([res["boxes"][keep] / torch.tensor([w, h, w, h], device=device), res["scores"][keep, None]], 1)
        out.append(b.clamp(0, 1).float().cpu().numpy())
    return out


def save_movie(out_dir: Path, movie: str, shots: list[int], per_shot: list[np.ndarray]) -> None:
    offsets = np.concatenate([[0], np.cumsum([len(b) for b in per_shot])]).astype(np.int32)
    boxes = np.concatenate(per_shot).astype(np.float32) if offsets[-1] else np.zeros((0, 5), np.float32)
    tmp = out_dir / f"{movie}.tmp.npz"
    np.savez(tmp, shots=np.asarray(shots, dtype=np.int32), offsets=offsets, boxes=boxes)
    os.replace(tmp, out_dir / f"{movie}.npz")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--frames", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--min-size", type=int, default=480, help="short side the frame is resized to inside the detector")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--score", type=float, default=0.3)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit", type=int, default=0, help="only the first N movies (sorted), for a trial")
    ap.add_argument("--movies", nargs="+", default=None)
    a = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if dev == "cuda":
        torch.cuda.set_per_process_memory_fraction(VRAM_FRACTION)
    need = shots_per_movie(a.pairs)
    movies = a.movies or list(need)[: a.limit or None]
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    pending = [m for m in movies if not (out / f"{m}.npz").exists()]
    print(f"{len(movies)} movies, {len(movies) - len(pending)} done, {len(pending)} to do", flush=True)
    if not pending:
        return
    model = load_detector(a.weights, a.min_size, a.score, dev)
    items = [(m, s) for m in pending for s in need[m]]
    loader = DataLoader(Frames(items, a.frames), batch_size=a.batch_size, num_workers=a.workers, shuffle=False,
                        collate_fn=lambda b: ([x[0] for x in b], [x[1] for x in b]))
    buf: dict[str, list[np.ndarray]] = {}
    t1 = None
    n_done = n_timed = 0
    for ids, imgs in loader:
        res = detect(model, imgs, dev)
        if t1 is None:
            t1 = time.time()  # first batch pays the kernel warmup
        else:
            n_timed += len(ids)
        n_done += len(ids)
        for (movie, _), b in zip(ids, res):
            buf.setdefault(movie, []).append(b)
            if len(buf[movie]) == len(need[movie]):  # items are ordered by movie
                save_movie(out, movie, need[movie], buf.pop(movie))
        if (n_done // a.batch_size) % 100 == 0:
            print(f"  {n_done}/{len(items)} images, {n_timed / max(time.time() - t1, 1e-9):.1f} img/s, "
                  f"peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB", flush=True)
    stats = {"images": n_done, "img_per_s": round(n_timed / (time.time() - t1), 1), "min_size": a.min_size,
             "batch_size": a.batch_size, "score": a.score, "peak_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2)
             if dev == "cuda" else None}
    (out / "timing.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats), flush=True)


if __name__ == "__main__":
    main()
