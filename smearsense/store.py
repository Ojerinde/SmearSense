"""Read built sources, whether their images are a folder or a stored ``images.zip``.

A built source (build.py) is a folder holding ``annotations.json`` and either
``images/`` or ``images.zip``. Images are always returned in the displayed frame
(EXIF orientation applied), the frame every box is stored in (imageio.py).

Zip handles are opened lazily per process, because DataLoader workers are forked
and a file handle must not be shared across processes.
"""
from __future__ import annotations

import io
import json
import os
import zipfile
from pathlib import Path

from PIL import Image, ImageOps

Image.MAX_IMAGE_PIXELS = None  # 12 MP phone photographs and larger are expected


class SourceStore:
    def __init__(self, root: Path):
        self.root = Path(root)
        if not (self.root / "annotations.json").exists():
            raise FileNotFoundError(f"{self.root} has no annotations.json")
        self.zip_path = self.root / "images.zip"
        self.dir_path = self.root / "images"
        if not self.zip_path.exists() and not self.dir_path.is_dir():
            raise FileNotFoundError(f"{self.root} has neither images.zip nor images/")
        self._zip = None
        self._pid = None

    def coco(self) -> dict:
        with open(self.root / "annotations.json", encoding="utf-8") as f:
            return json.load(f)

    def _bytes(self, file_name: str) -> bytes:
        if self.zip_path.exists():
            if self._zip is None or self._pid != os.getpid():
                self._zip = zipfile.ZipFile(self.zip_path)
                self._pid = os.getpid()
            return self._zip.read(file_name)
        return (self.dir_path / file_name).read_bytes()

    def load(self, file_name: str) -> Image.Image:
        im = Image.open(io.BytesIO(self._bytes(file_name)))
        return ImageOps.exif_transpose(im).convert("RGB")

    def __getstate__(self):
        state = dict(self.__dict__)
        state["_zip"] = None  # reopened in each worker
        return state


def find_sources(roots: list[Path]) -> dict[str, Path]:
    """Map source key to built folder, searching each root recursively.

    On Kaggle, the build notebooks' outputs are mounted under /kaggle/input with
    paths that differ by mount version, so the key is read from each BUILD_REPORT.json.
    """
    found: dict[str, Path] = {}
    for root in roots:
        for rep in Path(root).rglob("BUILD_REPORT.json"):
            with open(rep, encoding="utf-8") as f:
                key = json.load(f)["source"]
            if key in found and found[key] != rep.parent:
                raise ValueError(f"source {key} found twice: {found[key]} and {rep.parent}")
            found[key] = rep.parent
    return found
