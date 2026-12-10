"""Common annotation format for every source.

Each source is converted to one COCO-style JSON file (Lin et al., ECCV 2014), the
format read by torchvision, Detectron2, MMDetection, RT-DETR and D-FINE. Three
fields are added to every image record so that splitting and evaluation never need
the raw source again:

* ``source``: registry key of the dataset the image came from.
* ``group_id``: the unit that must never be split across training and test, the
  patient when the source records one, otherwise the slide, otherwise the original
  photograph that tiles were cut from. ``group_kind`` says which.
* ``image_label``: ``"positive"``, ``"negative"`` or ``None`` when only boxes exist.

Two object classes are kept, as in thick-film quantitation, where parasites are
counted against white blood cells (WHO malaria microscopy SOP MM-SOP-09).
Boxes whose class cannot be decided from the source labels are kept with
``ignore=1`` so that they are neither rewarded nor penalised during evaluation.
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable, Optional

PARASITE = 1
WBC = 2
CATEGORIES = [
    {"id": PARASITE, "name": "parasite", "supercategory": "object"},
    {"id": WBC, "name": "wbc", "supercategory": "object"},
]
GROUP_KINDS = ("patient", "slide", "photo")
IMAGE_LABELS = ("positive", "negative", None)


@dataclass
class Box:
    """Axis-aligned box in pixel coordinates, COCO order (x, y, width, height)."""

    x: float
    y: float
    w: float
    h: float
    category_id: int
    ignore: int = 0
    stage: Optional[str] = None  # trophozoite, schizont, gametocyte, when the source records it


@dataclass
class ImageRecord:
    file_name: str  # path relative to the source's image root
    width: int
    height: int
    source: str
    group_id: str
    group_kind: str
    image_label: Optional[str] = None
    smear: str = "thick"
    extra: dict = field(default_factory=dict)  # source-specific metadata, such as phone model
    boxes: list[Box] = field(default_factory=list)


class SchemaError(ValueError):
    """Raised when a converted record violates the format."""


DROPPED = {"count": 0}  # boxes removed by clip_box; reset and read by build.py


def clip_box(b: Box, width: int, height: int) -> Optional[Box]:
    """Clip a box to the image; return None when nothing of it remains.

    Annotation tools allow boxes that run past the border by a few pixels. Clipping
    keeps the visible part, which is what a detector can learn from.
    """
    x0, y0 = max(0.0, b.x), max(0.0, b.y)
    x1, y1 = min(float(width), b.x + b.w), min(float(height), b.y + b.h)
    if x1 - x0 < 1.0 or y1 - y0 < 1.0:
        DROPPED["count"] += 1
        return None
    return Box(x0, y0, x1 - x0, y1 - y0, b.category_id, b.ignore, b.stage)


def validate(rec: ImageRecord) -> None:
    if rec.width <= 0 or rec.height <= 0:
        raise SchemaError(f"{rec.file_name}: bad image size {rec.width}x{rec.height}")
    if rec.group_kind not in GROUP_KINDS:
        raise SchemaError(f"{rec.file_name}: group_kind {rec.group_kind!r} not in {GROUP_KINDS}")
    if not rec.group_id:
        raise SchemaError(f"{rec.file_name}: empty group_id")
    if rec.image_label not in IMAGE_LABELS:
        raise SchemaError(f"{rec.file_name}: image_label {rec.image_label!r}")
    for b in rec.boxes:
        if b.category_id not in (PARASITE, WBC):
            raise SchemaError(f"{rec.file_name}: unknown category {b.category_id}")
        if not all(math.isfinite(v) for v in (b.x, b.y, b.w, b.h)):
            raise SchemaError(f"{rec.file_name}: non-finite box {b}")
        if b.w < 1 or b.h < 1 or b.x < 0 or b.y < 0 or b.x + b.w > rec.width + 1e-6 or b.y + b.h > rec.height + 1e-6:
            raise SchemaError(f"{rec.file_name}: box outside image or empty {b}")
    if rec.image_label == "negative" and any(b.category_id == PARASITE and not b.ignore for b in rec.boxes):
        raise SchemaError(f"{rec.file_name}: negative image carries parasite boxes")


def to_coco(records: Iterable[ImageRecord], info: dict) -> dict:
    images, annotations = [], []
    ann_id = 1
    for img_id, rec in enumerate(records, start=1):
        validate(rec)
        images.append({
            "id": img_id, "file_name": rec.file_name, "width": rec.width, "height": rec.height,
            "source": rec.source, "group_id": rec.group_id, "group_kind": rec.group_kind,
            "image_label": rec.image_label, "smear": rec.smear, "extra": rec.extra,
        })
        for b in rec.boxes:
            annotations.append({
                "id": ann_id, "image_id": img_id, "category_id": b.category_id,
                "bbox": [round(b.x, 2), round(b.y, 2), round(b.w, 2), round(b.h, 2)],
                "area": round(b.w * b.h, 2), "iscrowd": 0, "ignore": b.ignore, "stage": b.stage,
            })
            ann_id += 1
    return {"info": info, "categories": CATEGORIES, "images": images, "annotations": annotations}


def write_coco(records: Iterable[ImageRecord], info: dict, path: Path) -> dict:
    coco = to_coco(records, info)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(coco), encoding="utf-8")
    tmp.replace(path)
    return coco


def summarise(coco: dict) -> dict:
    """Counts used in the build log and in the dataset table of the report."""
    n_par = sum(1 for a in coco["annotations"] if a["category_id"] == PARASITE and not a["ignore"])
    n_wbc = sum(1 for a in coco["annotations"] if a["category_id"] == WBC and not a["ignore"])
    n_ign = sum(1 for a in coco["annotations"] if a["ignore"])
    groups = {im["group_id"] for im in coco["images"]}
    kinds = {im["group_kind"] for im in coco["images"]}
    return {"images": len(coco["images"]), "groups": len(groups), "group_kind": sorted(kinds),
            "parasite_boxes": n_par, "wbc_boxes": n_wbc, "ignored_boxes": n_ign}


__all__ = ["Box", "ImageRecord", "SchemaError", "PARASITE", "WBC", "CATEGORIES",
           "clip_box", "validate", "to_coco", "write_coco", "summarise", "asdict"]
