"""Kaggle script: build one public source into the common format."""
import glob
import logging
import sys
from pathlib import Path

SOURCE = "__SOURCE__"  # replaced by tools/kaggle_push.py


def locate_package() -> Path:
    """Return a folder holding the ``smearsense`` package from the code dataset."""
    import glob as _g
    import shutil as _sh
    from pathlib import Path as _P
    for hit in sorted(_g.glob("/kaggle/input/**/sources.py", recursive=True)):
        pkg = _P(hit).parent
        if (pkg / "build.py").exists() and (pkg / "fetch.py").exists():
            if pkg.name == "smearsense":
                return pkg.parent
            dest = _P("/tmp/code/smearsense")
            if not dest.exists():
                _sh.copytree(pkg, dest)
            return dest.parent
    raise SystemExit("smearsense code dataset not attached: add it under dataset_sources")


sys.path.insert(0, str(locate_package()))

from smearsense.build import build  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
scratch = Path("/tmp/smearsense")
report = build(SOURCE, scratch / "raw", scratch / "work", Path("/kaggle/working"),
               Path("/kaggle/working") / SOURCE / "checksums.lock.json", mode="move", pack=True, drop_raw=True)
print(report["summary"])
