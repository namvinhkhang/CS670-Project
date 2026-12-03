"""Black out detected people (or a control region), or keep only people, in a keyframe.

`Blackout(boxes_dir, mode, score, seed)` is called as `masker(movie, shot, img) -> img`, used by extract_features.py.
Boxes come from detect_people.py (fractions of the frame, detector score) and only boxes with score >= `score` count.
Task 8 modes:
  person        every box is filled black.
  random        every box is replaced by a black rectangle of the SAME width and height at a uniformly random position inside
                the frame (seeded per movie and shot). Boxes may overlap each other, so it covers a little less area than person.
Task 8 follow-up modes (the mask is the union of boxes; `*_shift` moves the WHOLE mask by a random wrap-around offset, so its
area and shape are exactly those of the matching person mask, only its place changes; it may still land on people):
  person_shift  control for person (black out the shifted mask of all boxes).
  largest       black out only the largest person box.
  largest_shift control for largest.
  keep          the opposite: keep only the people (union of boxes), everything else black (background removed).
  keep_shift    control for keep: keep the shifted mask, everything else black.
A shot with no box passes through unchanged in every mode, so all conditions alter exactly the same frames.
"""
import zlib
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

MODES = ("person", "random", "person_shift", "largest", "largest_shift", "keep", "keep_shift")


class Blackout:
    def __init__(self, boxes_dir: str, mode: str, score: float = 0.5, seed: int = 0) -> None:
        assert mode in MODES, mode
        self.dir, self.mode, self.score, self.seed = Path(boxes_dir), mode, score, seed
        self._movie = ""
        self._boxes: dict[int, np.ndarray] = {}

    def _load(self, movie: str) -> dict[int, np.ndarray]:
        if movie != self._movie:  # items arrive grouped by movie, so one movie is cached at a time
            z = np.load(self.dir / f"{movie}.npz")
            self._boxes = {int(s): z["boxes"][z["offsets"][i]:z["offsets"][i + 1]] for i, s in enumerate(z["shots"])}
            self._movie = movie
        return self._boxes

    def boxes(self, movie: str, shot: int) -> np.ndarray:
        b = self._load(movie)[shot]
        b = b[b[:, 4] >= self.score][:, :4]
        if self.mode.startswith("largest") and len(b):  # only the box with the largest area
            b = b[[int(np.argmax((b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])))]]
        return b

    def _mask(self, rects: np.ndarray, w: int, h: int, shift: bool, rng: np.random.Generator) -> np.ndarray:
        """Boolean [h, w] union of the boxes, optionally rolled by a random wrap-around offset (area preserved exactly)."""
        mask = np.zeros((h, w), bool)
        for x1, y1, x2, y2 in rects:
            mask[round(y1):max(round(y2), round(y1) + 1), round(x1):max(round(x2), round(x1) + 1)] = True
        if shift:
            mask = np.roll(mask, (int(rng.integers(h)), int(rng.integers(w))), axis=(0, 1))
        return mask

    def __call__(self, movie: str, shot: int, img: Image.Image) -> Image.Image:
        b = self.boxes(movie, shot)
        if not len(b):
            return img
        w, h = img.size
        rects = b * np.array([w, h, w, h])
        rng = np.random.default_rng([self.seed, zlib.crc32(movie.encode()), shot])
        if self.mode not in ("person", "random"):  # follow-up modes work on a pixel mask
            mask = self._mask(rects, w, h, self.mode.endswith("_shift"), rng)
            arr = np.asarray(img).copy()
            arr[~mask if self.mode.startswith("keep") else mask] = 0
            return Image.fromarray(arr)
        if self.mode == "random":
            bw, bh = rects[:, 2] - rects[:, 0], rects[:, 3] - rects[:, 1]
            x1, y1 = rng.random(len(b)) * (w - bw), rng.random(len(b)) * (h - bh)
            rects = np.stack([x1, y1, x1 + bw, y1 + bh], 1)
        out = img.copy()
        draw = ImageDraw.Draw(out)
        for x1, y1, x2, y2 in rects:
            # max() keeps a sub-pixel box from inverting the rectangle (PIL raises); it still blackens one pixel
            draw.rectangle([round(x1), round(y1), max(round(x2) - 1, round(x1)), max(round(y2) - 1, round(y1))], fill=(0, 0, 0))
        return out


class RegionBlackout:
    """Task 13 D3: black out one region type from segment_regions.py maps, or the same mask moved (area-matched control).

    `RegionBlackout(regions_dir, group, shift, seed)` is called as `masker(movie, shot, img) -> img`. The stored 120x200 group map is
    resized to the frame (nearest), then `shift` rolls the whole mask by the same seeded wrap-around offset as the task 8b `*_shift`
    modes, so both conditions black out exactly the same number of pixels. A shot without the group passes through unchanged in both.
    """

    GROUPS = ("person", "structure", "nature", "objects")  # codes 0..3, as written by segment_regions.py

    def __init__(self, regions_dir: str, group: str, shift: bool = False, seed: int = 0) -> None:
        self.dir, self.code, self.shift, self.seed = Path(regions_dir), self.GROUPS.index(group), shift, seed
        self._movie = ""
        self._maps: dict[int, np.ndarray] = {}

    def __call__(self, movie: str, shot: int, img: Image.Image) -> Image.Image:
        if movie != self._movie:  # items arrive grouped by movie
            z = np.load(self.dir / f"{movie}.npz")
            self._maps, self._movie = dict(zip(z["shots"].tolist(), z["groups"])), movie
        m = self._maps[shot] == self.code
        if not m.any():
            return img
        w, h = img.size
        mask = np.asarray(Image.fromarray(m.astype(np.uint8) * 255).resize((w, h), Image.NEAREST)) > 0
        if self.shift:
            rng = np.random.default_rng([self.seed, zlib.crc32(movie.encode()), shot])
            mask = np.roll(mask, (int(rng.integers(h)), int(rng.integers(w))), axis=(0, 1))
        arr = np.asarray(img).copy()
        arr[mask] = 0
        return Image.fromarray(arr)
