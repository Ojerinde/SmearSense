"""Build one source end to end: fetch, verify, unpack, convert, write.

Output layout (one folder per source, small enough for a Kaggle notebook output):

    <out>/<key>/annotations.json   COCO file in the common format (schema.py)
    <out>/<key>/images/...         only the images that annotations.json lists, or
    <out>/<key>/images.zip         the same tree packed without compression (``pack``)
    <out>/<key>/BUILD_REPORT.json  counts, checksums, licence, citation, versions
    <out>/<key>/ATTRIBUTION.txt    licence and citation, as CC BY requires

The report records every input checksum and the code version, so any result can
be traced to the exact bytes it was computed from.
"""
from __future__ import annotations

import argparse
import json
import logging
import platform
import shutil
import sys
import time
import zipfile
from pathlib import Path

from . import __version__
from . import sources as S
from .convert import CONVERTERS
from .fetch import MISSING_OPTIONAL, fetch_source, load_lock, unpack_source
from .schema import DROPPED, summarise, write_coco

log = logging.getLogger("smearsense.build")

# Where each converter reads from: the unpacked archive or the raw download folder.
READS_RAW = {"colombia_ins", "bowen_nigeria"}


def materialise(coco: dict, src_root: Path, dst_root: Path, mode: str = "copy") -> None:
    """Place the listed images in the output folder by copy, hard link or move.

    ``move`` is used on Kaggle, where the unpacked archive is scratch and disk is limited.
    """
    if mode not in ("copy", "link", "move"):
        raise ValueError(f"unknown mode {mode}")
    for im in coco["images"]:
        src, dst = src_root / im["file_name"], dst_root / "images" / im["file_name"]
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.exists():
            continue
        if mode == "move":
            shutil.move(str(src), str(dst))
            continue
        if mode == "link":
            try:
                dst.hardlink_to(src)
                continue
            except OSError:
                pass
        shutil.copy2(src, dst)


def pack_images(out_dir: Path) -> Path:
    """Pack ``images/`` into ``images.zip`` without compression, then remove the folder.

    Kaggle saves notebook output reliably only for a modest number of files, and
    JPEG or PNG data does not compress further. A stored zip keeps each image at a
    fixed offset, so training reads single members without unpacking (store.py).
    """
    src, dst = out_dir / "images", out_dir / "images.zip"
    tmp = dst.with_suffix(".zip.part")
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as z:
        for f in sorted(src.rglob("*")):
            if f.is_file():
                z.write(f, f.relative_to(src).as_posix())
    tmp.replace(dst)
    shutil.rmtree(src)
    return dst


def build(key: str, raw_root: Path, work_root: Path, out_root: Path, lock_path: Path,
          allow_noncommercial: bool = False, mode: str = "copy", pack: bool = False,
          drop_raw: bool = False) -> dict:
    if key not in CONVERTERS:
        raise NotImplementedError(f"no converter for {key} yet")
    src = S.get(key)
    t0 = time.time()
    raw_dir = fetch_source(key, raw_root, lock_path, allow_noncommercial)
    missing_file = raw_dir / MISSING_OPTIONAL
    missing_optional = json.loads(missing_file.read_text()) if missing_file.exists() else []
    in_dir = raw_dir if key in READS_RAW else unpack_source(key, raw_dir, work_root / "unpacked" / key, work_root)
    if drop_raw and in_dir != raw_dir:
        shutil.rmtree(raw_dir)  # scratch builds only: archives are not needed once unpacked
    DROPPED["count"] = 0
    records = CONVERTERS[key](in_dir)
    dropped = DROPPED["count"]
    out_dir = out_root / key
    info = {"source": key, "title": src.title, "licence": src.licence, "citation": src.citation,
            "landing": src.landing, "smearsense_version": __version__}
    coco = write_coco(records, info, out_dir / "annotations.json")
    materialise(coco, in_dir, out_dir, mode)
    if pack:
        pack_images(out_dir)
    lock = load_lock(lock_path)
    report = {
        "source": key, "summary": summarise(coco), "boxes_dropped_degenerate": dropped,
        "licence": src.licence,
        "commercial_use": src.commercial_use, "role": src.role, "citation": src.citation,
        "inputs": [{"name": f.name, "url": f.url, "size": f.size, "md5": f.md5,
                    "sha256": f.sha256 or lock.get(f.url)} for f in src.files],
        "smearsense_version": __version__, "python": sys.version.split()[0],
        "platform": platform.platform(), "built_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "missing_optional_inputs": missing_optional,
        "images_packed": pack, "seconds": round(time.time() - t0, 1),
    }
    (out_dir / "BUILD_REPORT.json").write_text(json.dumps(report, indent=1))
    (out_dir / "ATTRIBUTION.txt").write_text(
        f"{src.title}\nLicence: {src.licence}\nSource: {src.landing}\nCite: {src.citation}\n"
        "Converted to COCO format by the SmearSense data builder; images are unmodified copies.\n")
    log.info("%s: %s", key, report["summary"])
    return report


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Build SmearSense sources into the common format")
    ap.add_argument("sources", nargs="+")
    ap.add_argument("--raw", type=Path, default=Path("data/raw"))
    ap.add_argument("--work", type=Path, default=Path("data/work"))
    ap.add_argument("--out", type=Path, default=Path("data/built"))
    ap.add_argument("--lock", type=Path, default=Path("data/checksums.lock.json"))
    ap.add_argument("--allow-noncommercial", action="store_true")
    ap.add_argument("--mode", choices=["copy", "link", "move"], default="copy",
                    help="how images reach the output: copy, hard link (same disk) or move (scratch input)")
    ap.add_argument("--pack", action="store_true", help="pack the images into one uncompressed images.zip")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    for k in a.sources:
        build(k, a.raw, a.work, a.out, a.lock, a.allow_noncommercial, a.mode, a.pack)


if __name__ == "__main__":
    main()
