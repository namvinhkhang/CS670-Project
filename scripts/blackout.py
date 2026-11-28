"""Black out detected people (or a random region of the same size, the control) in a keyframe.

`Blackout(boxes_dir, mode, score, seed)` is called as `masker(movie, shot, img) -> img`, used by extract_features.py.
Boxes come from detect_people.py (fractions of the frame, detector score) and only boxes with score >= `score` count.
  person  every such box is filled black.
  random  every such box is replaced by a black rectangle of the SAME width and height at a uniformly random position inside
          the frame (seeded per movie and shot, so reruns match). The area matches the person boxes but it is not placed on
          anyone. Random rectangles may overlap each other or a person, as person boxes may overlap each other.
A shot with no box passes through unchanged in both modes, so the two conditions alter exactly the same frames.
"""
import zlib
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


class Blackout:
    def __init__(self, boxes_dir: str, mode: str, score: float = 0.5, seed: int = 0) -> None:
        assert mode in ("person", "random"), mode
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
        return b[b[:, 4] >= self.score][:, :4]

    def __call__(self, movie: str, shot: int, img: Image.Image) -> Image.Image:
        b = self.boxes(movie, shot)
        if not len(b):
            return img
        w, h = img.size
        rects = b * np.array([w, h, w, h])
        if self.mode == "random":
            rng = np.random.default_rng([self.seed, zlib.crc32(movie.encode()), shot])
            bw, bh = rects[:, 2] - rects[:, 0], rects[:, 3] - rects[:, 1]
            x1, y1 = rng.random(len(b)) * (w - bw), rng.random(len(b)) * (h - bh)
            rects = np.stack([x1, y1, x1 + bw, y1 + bh], 1)
        out = img.copy()
        draw = ImageDraw.Draw(out)
        for x1, y1, x2, y2 in rects:
            # max() keeps a sub-pixel box from inverting the rectangle (PIL raises); it still blackens one pixel
            draw.rectangle([round(x1), round(y1), max(round(x2) - 1, round(x1)), max(round(y2) - 1, round(y1))], fill=(0, 0, 0))
        return out
