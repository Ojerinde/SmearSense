"""NM-AIST Tanzania (Lufyagila et al., Data in Brief 2024): image folders only.

Facts read from the archives and the paper:

* ``Thick_Infected/*.jpg`` (1,139) and ``Thick_Uninfected/*.jpg`` (1,071); no boxes.
* The folder states whether the smear came from an infected or uninfected patient
  (75 patients, about 50 images each). A field from an infected smear may hold no
  parasite, so the folder is stored as ``smear_status`` and not as a field label.
* No patient identifier is published, so results on this source are reported per
  image, and slide-level metrics are not computed.
"""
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
