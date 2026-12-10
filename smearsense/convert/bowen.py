"""Bowen University, Nigeria (Mendeley Data 6zpxnhjxzz): image-level test set.

Facts read from the files and checked by rendering:

* ``raw data/slides_with_positive_cells`` (422 JPEG) and ``.../slides_with_negative_cells``
  (411 JPEG). File-name prefixes give three sites or slide sets: Iwo, PH and WHO.
* ``annotated images`` holds 250 images with YOLO label files, but the boxes cannot
  serve as a detection reference: 215 images carry only one box covering most of the
  field (class 4), classes 0 and 1 appear together in 17 images, class 1 also marks
  small specks, and the single class 2 box lies on a thin smear. No class names are
  published. 224 of these images are byte-identical to raw images (71 under a
  different name), so they add nothing beyond the raw set.
* The folder name may describe the slide rather than each field, so it is stored as
  ``smear_status``.
* Some images are thin smears. A person marks smear type in ``bowen_review.csv``
  (column smear_type: thick, thin or unclear). Until that column is filled, every
  image is kept with smear ``unknown``; afterwards only thick smears are kept.
* Duplicate files (same bytes) are kept once.
"""
from __future__ import annotations

import csv
import hashlib
from pathlib import Path

from ..imageio import display_size, orientation
from ..schema import ImageRecord

KEY = "bowen_nigeria"
BASE = Path("Mendeley database") / "raw data"
FOLDERS = {"slides_with_positive_cells": "infected", "slides_with_negative_cells": "uninfected"}
REVIEW = "bowen_review.csv"


def site_of(name: str) -> str:
    parts = Path(name).stem.split("_")
    return parts[1] if len(parts) >= 3 else "unknown"


def read_review(path: Path) -> dict[str, str]:
    if not path.exists():
        return {}
    with open(path, newline="", encoding="utf-8") as f:
        return {r["file_name"]: r["smear_type"].strip().lower() for r in csv.DictReader(f) if r.get("smear_type", "").strip()}


def write_review(path: Path, records: list[ImageRecord]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["file_name", "site", "smear_status", "width", "height", "smear_type"])
        for r in records:
            w.writerow([r.file_name, r.extra["site"], r.extra["smear_status"], r.width, r.height, ""])


def convert(raw_dir: Path) -> list[ImageRecord]:
    raw_dir = Path(raw_dir)
    review = read_review(raw_dir / REVIEW)
    seen: dict[str, str] = {}
    records = []
    for folder, status in FOLDERS.items():
        files = sorted((raw_dir / BASE / folder).glob("*.jpg"))
        if not files:
            raise ValueError(f"no images in {folder}")
        for img in files:
            digest = hashlib.md5(img.read_bytes()).hexdigest()
            rel = (BASE / folder / img.name).as_posix()
            if digest in seen:
                continue
            seen[digest] = rel
            smear = review.get(rel, "unknown")
            if review and smear != "thick":
                continue
            w, h = display_size(img)
            records.append(ImageRecord(
                file_name=rel, width=w, height=h, source=KEY, group_id=f"{KEY}:{rel}", group_kind="photo",
                image_label=None, smear="thick" if smear == "thick" else "unknown",
                extra={"smear_status": status, "site": site_of(img.name), "exif_orientation": orientation(img),
                       "low_resolution": max(w, h) < 1000}))
    if not review:
        write_review(raw_dir / REVIEW, records)
    return records
