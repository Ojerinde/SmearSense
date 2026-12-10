"""One rule for image orientation across all sources.

Phone photographs store pixels in sensor order and an EXIF Orientation tag
(TIFF/EXIF tag 274) that tells viewers how to rotate them. Sources disagree on which
frame their labels use: Lacuna Ghana labels follow the displayed (rotated) image,
NLM labels follow the stored pixels. Mixing the two silently misplaces every box.

Rule used everywhere in SmearSense:

* Images are always read through ``load_image``, which applies the EXIF rotation.
* Every box in the common format is in that displayed frame.
* Converters whose source labels the stored pixels call ``raw_box_to_display``.

Only the four pure rotations (orientation 1, 3, 6, 8) are supported; mirrored
orientations do not occur in these datasets and raise an error if they ever do.
"""
from __future__ import annotations

from pathlib import Path

ORIENTATION_TAG = 274


def orientation(path: Path) -> int:
    from PIL import Image
    with Image.open(path) as im:
        return int(im.getexif().get(ORIENTATION_TAG, 1) or 1)


def raw_size(path: Path) -> tuple[int, int]:
    from PIL import Image
    with Image.open(path) as im:
        return im.size


def display_size(path: Path) -> tuple[int, int]:
    w, h = raw_size(path)
    return (h, w) if orientation(path) in (6, 8) else (w, h)


def load_image(path: Path):
    """Open an image as RGB in the displayed frame."""
    from PIL import Image, ImageOps
    with Image.open(path) as im:
        return ImageOps.exif_transpose(im).convert("RGB")


def raw_box_to_display(x: float, y: float, w: float, h: float, orient: int,
                       raw_w: int, raw_h: int) -> tuple[float, float, float, float]:
    """Map a box from stored-pixel coordinates to displayed coordinates."""
    if orient == 1:
        return x, y, w, h
    if orient == 3:  # rotate 180
        return raw_w - x - w, raw_h - y - h, w, h
    if orient == 6:  # display = raw rotated 90 degrees clockwise
        return raw_h - y - h, x, h, w
    if orient == 8:  # display = raw rotated 90 degrees anticlockwise
        return y, raw_w - x - w, h, w
    raise ValueError(f"EXIF orientation {orient} (mirrored) is not supported")
