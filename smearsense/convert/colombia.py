"""INS Colombia (Zenodo 7484518): one CSV row per image, boxes as Python literals."""
from __future__ import annotations

import ast
import csv
from pathlib import Path

from ..schema import PARASITE, WBC, Box, ImageRecord, clip_box

KEY = "colombia_ins"
STAGE = {"t": "trophozoite", "e": "schizont", "s": "schizont", "g": "gametocyte"}


def parse_boxes(text: str) -> list[dict]:
    value = ast.literal_eval(text.strip()) if text.strip() else []
    if not isinstance(value, list):
        raise ValueError(f"expected a list of boxes, got {type(value).__name__}")
    return value


def slide_of(external_id: str) -> str:
    stem = Path(external_id).stem
    slide, sep, field = stem.rpartition("_")
    if not sep or not field.isdigit():
        raise ValueError(f"cannot read slide from {external_id!r}")
    return slide


def image_size(path: Path) -> tuple[int, int]:
    from ..imageio import display_size  # header read only, no decode
    return display_size(path)


def convert(raw_dir: Path, image_dir: str = "images") -> list[ImageRecord]:
    raw_dir = Path(raw_dir)
    records = []
    with open(raw_dir / "data_base_malaria.csv", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f, delimiter=";"):
            name = row["External_ID"].strip()
            w, h = image_size(raw_dir / image_dir / name)
            boxes = []
            for d in parse_boxes(row["locationleukocyte"]):
                b = clip_box(Box(d["left"], d["top"], d["width"], d["height"], WBC), w, h)
                if b is not None:
                    boxes.append(b)
            n_par = 0
            for d in parse_boxes(row["locationParasite"]):
                code = str(d.get("type", "")).strip().lower()
                if code == "n" or d["width"] == 0 or d["height"] == 0:
                    continue
                if code not in STAGE:
                    raise ValueError(f"{name}: unknown parasite type {d.get('type')!r}")
                b = clip_box(Box(d["left"], d["top"], d["width"], d["height"], PARASITE,
                                 stage=STAGE[code]), w, h)
                if b is not None:
                    boxes.append(b)
                    n_par += 1
            present = row["presenceparasite"].strip() == "1"
            if present != (n_par > 0):
                raise ValueError(f"{name}: presenceparasite={present} but {n_par} parasite boxes")
            if n_par != int(row["numberparasite"]):
                raise ValueError(f"{name}: {n_par} parasite boxes but numberparasite={row['numberparasite']}")
            records.append(ImageRecord(
                file_name=f"{image_dir}/{name}", width=w, height=h, source=KEY,
                group_id=f"{KEY}:{slide_of(name)}", group_kind="slide",
                image_label="positive" if present else "negative",
                extra={"quality": {"g": "good", "b": "bad"}.get(row["backgroundquality"].strip())},
                boxes=boxes))
    return records
