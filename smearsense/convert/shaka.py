"""Shaka et al. (Zenodo 4314960): 750 x 750 tiles with a COCO file and a tile map.

Facts read from the archive itself:

* ``COCO_mkapa_train/output.json`` holds 5,453 images and 24,255 boxes in seven
  categories whose names were typed by hand ("Plasimodium trophozoite",
  "Plasmodium trophozoites", "plasmodium", ...).
* ``COCO_mkapa_train/mapper.csv`` maps each original iPhone photograph
  (``IMG_2145``) to the tiles cut from it. Tiles from one photograph overlap in
  content, so the photograph is the smallest unit that may not be split.
* One box is labelled "WBCPlasmodium trophozoite", which could be either class; it
  is kept with ``ignore=1``.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

from ..imageio import display_size
from ..schema import PARASITE, WBC, Box, ImageRecord, clip_box

KEY = "shaka_tanzania"
ROOT = "COCO_mkapa_train"


def category_map(categories: list[dict]) -> dict[int, tuple[int, int, str | None]]:
    """Map Shaka category ids to (class, ignore, stage) by reading the names."""
    out = {}
    for c in categories:
        name = c["name"].strip().lower()
        if name == "wbc":
            out[c["id"]] = (WBC, 0, None)
        elif "wbc" in name:  # "WBCPlasmodium trophozoite": ambiguous
            out[c["id"]] = (PARASITE, 1, None)
        elif "plas" in name:
            stage = "gametocyte" if "gametocyte" in name else "trophozoite" if "trophozoite" in name else None
            out[c["id"]] = (PARASITE, 0, stage)
        else:
            raise ValueError(f"unrecognised Shaka category {c['name']!r}")
    return out


def read_mapper(path: Path) -> dict[str, str]:
    """tile stem -> original photograph name."""
    tile_to_photo = {}
    with open(path, newline="", encoding="utf-8") as f:
        rows = csv.reader(f)
        header = next(rows)
        if header[:2] != ["old_name", "new_names"]:
            raise ValueError(f"unexpected mapper header {header}")
        for row in rows:
            photo, tiles = row[0].strip(), [t.strip() for t in row[1:] if t.strip()]
            for t in tiles:
                if t in tile_to_photo and tile_to_photo[t] != photo:
                    raise ValueError(f"tile {t} mapped to two photographs")
                tile_to_photo[t] = photo
    return tile_to_photo


def convert(unpacked: Path) -> list[ImageRecord]:
    root = Path(unpacked) / ROOT
    coco = json.loads((root / "output.json").read_text(encoding="utf-8"))
    cmap = category_map(coco["categories"])
    tile_to_photo = read_mapper(root / "mapper.csv")
    by_image: dict[int, list[dict]] = {}
    for a in coco["annotations"]:
        by_image.setdefault(a["image_id"], []).append(a)
    records = []
    missing = []
    for im in coco["images"]:
        stem = Path(im["file_name"]).stem
        photo = tile_to_photo.get(stem)
        if photo is None:
            missing.append(stem)
            continue
        if display_size(root / im["file_name"]) != (im["width"], im["height"]):
            raise ValueError(f"{im['file_name']}: displayed size differs from output.json")
        boxes = []
        for a in by_image.get(im["id"], []):
            cls, ign, stage = cmap[a["category_id"]]
            x, y, w, h = a["bbox"]
            b = clip_box(Box(float(x), float(y), float(w), float(h), cls, ign, stage), im["width"], im["height"])
            if b is not None:
                boxes.append(b)
        records.append(ImageRecord(
            file_name=f"{ROOT}/{im['file_name']}", width=im["width"], height=im["height"], source=KEY,
            group_id=f"{KEY}:{photo}", group_kind="photo", image_label=None,
            extra={"photo": photo}, boxes=boxes))
    if missing:
        raise ValueError(f"{len(missing)} tiles have no photograph in mapper.csv, e.g. {missing[:5]}")
    return records
