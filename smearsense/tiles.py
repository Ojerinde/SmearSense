"""Crops and tiles of large smear photographs, with their boxes.

Parasites are 21 to 70 px across (5th to 95th percentile of the square root of box
area, measured over all box-labelled sources) inside photographs of up to 4032 x 3024
px. Shrinking a whole photograph to the detector's 640 px input would leave
parasites at a few pixels, so the detector works on native-resolution windows, as
in slicing-aided detection (Akyon et al., ICIP 2022).

* Training draws random windows (``sample_window``).
* Validation and inference use a fixed grid of overlapping tiles (``grid``).
* A box cut by a window edge is kept when at least ``MIN_AREA_RATIO`` of its area is
  inside, the default of SAHI's dataset slicer, so that partly visible objects at
  tile borders are still learned and later merged across tiles.
"""
from __future__ import annotations

import math
import random

import numpy as np

MIN_AREA_RATIO = 0.1  # SAHI slice_coco default


def clip_boxes(boxes: np.ndarray, x0: float, y0: float, w: float, h: float,
               min_area_ratio: float = MIN_AREA_RATIO) -> tuple[np.ndarray, np.ndarray]:
    """Clip xyxy boxes to a window and shift them into window coordinates.

    Returns the clipped boxes and the indices of the input boxes that were kept.
    """
    boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    if len(boxes) == 0:
        return boxes.astype(np.float32), np.zeros(0, dtype=np.int64)
    cx0 = np.clip(boxes[:, 0], x0, x0 + w)
    cy0 = np.clip(boxes[:, 1], y0, y0 + h)
    cx1 = np.clip(boxes[:, 2], x0, x0 + w)
    cy1 = np.clip(boxes[:, 3], y0, y0 + h)
    area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    inside = np.clip(cx1 - cx0, 0, None) * np.clip(cy1 - cy0, 0, None)
    keep = (inside >= min_area_ratio * np.maximum(area, 1e-9)) & (cx1 - cx0 >= 1) & (cy1 - cy0 >= 1)
    out = np.stack([cx0 - x0, cy0 - y0, cx1 - x0, cy1 - y0], axis=1)[keep]
    return out.astype(np.float32), np.nonzero(keep)[0]


def grid(width: int, height: int, tile: int = 640, overlap: float = 0.2) -> list[tuple[int, int, int, int]]:
    """Overlapping tiles covering the image; the last row and column are aligned to the edge.

    Every tile is exactly ``tile`` square unless the image is smaller, in which case
    the tile is the whole image. Overlap 0.2 is SAHI's default.
    """
    def starts(n: int) -> list[int]:
        if n <= tile:
            return [0]
        step = max(1, int(round(tile * (1 - overlap))))
        k = math.ceil((n - tile) / step) + 1
        return sorted({min(i * step, n - tile) for i in range(k)})
    return [(x, y, min(tile, width), min(tile, height)) for y in starts(height) for x in starts(width)]


def sample_window(width: int, height: int, side: int, rng: random.Random,
                  anchor: tuple[float, float, float, float] | None = None) -> tuple[int, int, int, int]:
    """A random square window of ``side`` px; when ``anchor`` (xyxy) is given the window contains its centre.

    Windows larger than the image are clamped to the image.
    """
    sw, sh = min(side, width), min(side, height)
    if anchor is None:
        return rng.randint(0, width - sw), rng.randint(0, height - sh), sw, sh
    cx, cy = (anchor[0] + anchor[2]) / 2, (anchor[1] + anchor[3]) / 2
    lo_x, hi_x = max(0, math.ceil(cx - sw + 1)), min(width - sw, math.floor(cx))
    lo_y, hi_y = max(0, math.ceil(cy - sh + 1)), min(height - sh, math.floor(cy))
    x = rng.randint(lo_x, hi_x) if lo_x <= hi_x else min(max(0, int(cx - sw / 2)), width - sw)
    y = rng.randint(lo_y, hi_y) if lo_y <= hi_y else min(max(0, int(cy - sh / 2)), height - sh)
    return x, y, sw, sh


def coco_to_xyxy(anns: list[dict]) -> np.ndarray:
    if not anns:
        return np.zeros((0, 4), dtype=np.float64)
    b = np.array([a["bbox"] for a in anns], dtype=np.float64)
    b[:, 2:] += b[:, :2]
    return b
