"""Lacuna Ghana thick smears (Dataverse VEADSE v5, minoHealth AI Labs).

Facts read from the archive and checked by rendering:

* ``Ghana/Thick/images/<n>.jpg`` (3,045) and ``Ghana/Thick/labels_yolo/<n>.txt`` (3,045),
  YOLO format: ``class cx cy w h`` normalised to the image.
* Class 0 is the parasite and class 1 the white blood cell: class 1 boxes are about
  three times wider (median 0.046 against 0.0156 of the width) and sit on white
  blood cells when drawn on the image.
* Photographs are 4096 x 3072 stored with EXIF orientation 6; the labels follow the
  displayed (rotated) frame, which was confirmed by rendering.
* No slide or patient identifier is published, so each photograph is its own group.
  Within-source validation may therefore share slides with training; the test fold
  that holds out Ghana as a whole is unaffected.
* Annotation completeness per field is not stated, so no image-level label is set.
"""
from __future__ import annotations

from pathlib import Path

from ..imageio import display_size, orientation
from ..schema import PARASITE, WBC, Box, ImageRecord, clip_box

KEY = "lacuna_ghana"
ROOT = Path("Ghana") / "Thick"
CLASSES = {0: PARASITE, 1: WBC}


def read_yolo(path: Path, w: int, h: int) -> list[Box]:
    boxes = []
    for n, line in enumerate(path.read_text().splitlines(), 1):
        f = line.split()
        if not f:
            continue
        if len(f) != 5:
            raise ValueError(f"{path}:{n}: expected 5 fields, got {line!r}")
        cls, cx, cy, bw, bh = int(f[0]), *map(float, f[1:])
        if cls not in CLASSES or not all(0.0 <= v <= 1.0 for v in (cx, cy, bw, bh)):
            raise ValueError(f"{path}:{n}: bad YOLO row {line!r}")
        b = clip_box(Box((cx - bw / 2) * w, (cy - bh / 2) * h, bw * w, bh * h, CLASSES[cls]), w, h)
        if b is not None:
            boxes.append(b)
    return boxes


def convert(unpacked: Path) -> list[ImageRecord]:
    root = Path(unpacked) / ROOT
    images = {p.stem: p for p in (root / "images").iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png")}
    labels = {p.stem: p for p in (root / "labels_yolo").glob("*.txt")}
    if set(images) != set(labels):
        raise ValueError(f"image/label mismatch: {len(set(images) ^ set(labels))} unmatched stems")
    records = []
    for stem in sorted(images, key=lambda s: (len(s), s)):
        img = images[stem]
        w, h = display_size(img)
        records.append(ImageRecord(
            file_name=(ROOT / "images" / img.name).as_posix(), width=w, height=h, source=KEY,
            group_id=f"{KEY}:{stem}", group_kind="photo", image_label=None,
            extra={"exif_orientation": orientation(img)}, boxes=read_yolo(labels[stem], w, h)))
    return records
