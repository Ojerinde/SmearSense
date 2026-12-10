"""Unpack every downloaded source into data/unpacked/<key> with smearsense.fetch."""
import logging
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from smearsense.fetch import unpack_source  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
root = Path(__file__).resolve().parents[1] / "data"
for key in sys.argv[1:] or ["shaka_tanzania", "nmaist_tanzania", "nlm_bangladesh", "lacuna_uganda", "lacuna_ghana"]:
    t = time.time()
    unpack_source(key, root / "raw" / key, root / "unpacked" / key, root / "work")
    logging.info("unpacked %s in %.0f s", key, time.time() - t)
