"""NM-AIST Tanzania (Lufyagila et al., Data in Brief 2024): image folders only."""
from __future__ import annotations

from pathlib import Path

from ..imageio import display_size, orientation
from ..schema import ImageRecord

KEY = "nmaist_tanzania"
FOLDERS = {"Thick_Infected": "infected", "Thick_Uninfected": "uninfected"}


def convert(unpacked: Path) -> list[ImageRecord]:
    root = Path(unpacked)
    records = []
    for folder, status in FOLDERS.items():
        files = sorted(p for p in (root / folder).iterdir() if p.suffix.lower() in (".jpg", ".jpeg"))
        if not files:
            raise ValueError(f"no images in {folder}")
        for img in files:
            w, h = display_size(img)
            records.append(ImageRecord(
                file_name=f"{folder}/{img.name}", width=w, height=h, source=KEY,
                group_id=f"{KEY}:{folder}/{img.stem}", group_kind="photo", image_label=None,
                extra={"smear_status": status, "exif_orientation": orientation(img)}))
    return records
