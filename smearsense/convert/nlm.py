"""NLM thick smears, Bangladesh (Yang et al., IEEE JBHI 2020): Pf and uninfected sets.

Facts read from the archives:

* Infected: ``<patient>/<image>.jpg`` (1,883 images, 150 patients) with labels in
  ``GT_updated/<patient>/<image>.txt``. 53 images have no label file; they are
  excluded, because an unlabelled image of an infected patient cannot be assumed
  negative.
* Uninfected: ``NIH-NLM-ThickBloodSmearsU/Uninfected Patients/<patient>/tiled/<image>.tiff``
  (1,141 images, 50 patients) with labels in ``.../Annotations/<patient>/<image>.txt``.
* Label file: first line ``<n>,<width>,<height>`` (always 4032,3024, the stored
  pixel frame), then one object per line:
  ``id,Parasite,<comment>,Circle,2,cx,cy,px,py`` (centre and a point on the rim) or
  ``id,White_Blood_Cell,<comment>,Point,1,x,y``.
* JPEGs carry EXIF orientation 6 and the labels use the stored (unrotated) frame, so
  boxes are mapped to the displayed frame with ``raw_box_to_display``.

White blood cells are labelled as points only. A box is recovered from the image:
the stained nucleus around the point is segmented by Otsu's threshold on colour
saturation inside a window, and the connected component under the point gives the
box. Yang et al. located white blood cells in these images with Otsu thresholding;
saturation is used instead of grey level because the black area outside the
microscope's field of view is as dark as a nucleus but not saturated. When no
plausible component is found, the box falls back to the median recovered size in
that image (or in the source). The method used for every box is recorded.
"""
from __future__ import annotations

import logging
import math
from pathlib import Path
from statistics import median
from typing import Optional

from ..imageio import orientation, raw_box_to_display, raw_size
from ..schema import PARASITE, WBC, Box, ImageRecord, clip_box

KEY = "nlm_bangladesh"
log = logging.getLogger("smearsense.convert.nlm")
WINDOW = 200  # half-width of the search window, pixels in the stored frame
SIDE_RANGE = (40, 400)  # plausible nucleus box side at this magnification, pixels
STAGE = {"troph": "trophozoite", "trophozoite": "trophozoite", "early_troph": "trophozoite",
         "early_trophozoite": "trophozoite", "schizont": "schizont", "schi": "schizont",
         "early_schizont": "schizont", "gam": "gametocyte", "gametocyte": "gametocyte"}


def parse(path: Path) -> tuple[tuple[int, int], list[tuple]]:
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    head = lines[0].split(",")
    size = (int(head[1]), int(head[2]))
    objs = []
    for line in lines[1:]:
        f = [s.strip() for s in line.split(",")]
        if len(f) < 7:
            continue
        cls, comment, shape = f[1], f[2], f[3]
        if cls == "Parasite" and shape == "Circle":
            cx, cy, px, py = map(float, f[5:9])
            objs.append(("parasite", cx, cy, math.hypot(px - cx, py - cy), STAGE.get(comment.lower())))
        elif cls == "White_Blood_Cell" and shape == "Point":
            objs.append(("wbc", float(f[5]), float(f[6]), None, None))
        else:
            raise ValueError(f"{path}: unexpected object {cls}/{shape}")
    return size, objs


def otsu(values) -> float:
    import numpy as np
    hist, edges = np.histogram(values, bins=256, range=(0, 256))
    w = hist.cumsum()
    m = (hist * edges[:-1]).cumsum()
    total, mtot = w[-1], m[-1]
    w1 = total - w
    with np.errstate(divide="ignore", invalid="ignore"):
        between = (mtot * w - m * total) ** 2 / (w * w1)
    between[~np.isfinite(between)] = 0
    return float(edges[int(between.argmax())])


def nucleus_box(sat, x: float, y: float) -> Optional[tuple[float, float, float, float]]:
    """Box of the saturated component under (x, y), in stored-frame pixels."""
    import numpy as np
    from scipy import ndimage
    h, w = sat.shape
    x0, y0 = max(0, int(x) - WINDOW), max(0, int(y) - WINDOW)
    x1, y1 = min(w, int(x) + WINDOW), min(h, int(y) + WINDOW)
    win = sat[y0:y1, x0:x1]
    if win.size == 0:
        return None
    mask = win > otsu(win.ravel())
    mask = ndimage.binary_opening(mask, iterations=2)
    labels, n = ndimage.label(mask)
    if n == 0:
        return None
    px, py = int(x) - x0, int(y) - y0
    lab = labels[min(py, labels.shape[0] - 1), min(px, labels.shape[1] - 1)]
    if lab == 0:  # point on the rim: take the nearest component within 15 px
        ys, xs = np.nonzero(labels)
        d2 = (xs - px) ** 2 + (ys - py) ** 2
        i = int(d2.argmin())
        if d2[i] > 15 ** 2:
            return None
        lab = labels[ys[i], xs[i]]
    sl = ndimage.find_objects(labels)[lab - 1]
    bw, bh = sl[1].stop - sl[1].start, sl[0].stop - sl[0].start
    if not (SIDE_RANGE[0] <= bw <= SIDE_RANGE[1] and SIDE_RANGE[0] <= bh <= SIDE_RANGE[1]):
        return None
    if sl[1].start == 0 or sl[0].start == 0 or sl[1].stop == win.shape[1] or sl[0].stop == win.shape[0]:
        return None  # touches the window edge: merged with something larger
    return x0 + sl[1].start, y0 + sl[0].start, float(bw), float(bh)


def saturation(path: Path):
    import numpy as np
    from PIL import Image
    with Image.open(path) as im:  # stored frame, no EXIF rotation: labels use this frame
        hsv = np.asarray(im.convert("RGB").convert("HSV"))
    return hsv[..., 1]


def image_records(img: Path, gt: Path, patient: str, status: str, stats: dict):
    """Convert one image; WBC points without a segmented nucleus are returned as pending."""
    (lw, lh), objs = parse(gt)
    rw, rh = raw_size(img)
    if (rw, rh) != (lw, lh):
        raise ValueError(f"{img}: stored size {rw}x{rh} differs from label header {lw}x{lh}")
    orient = orientation(img)
    dw, dh = (rh, rw) if orient in (6, 8) else (rw, rh)
    sat = saturation(img) if any(o[0] == "wbc" for o in objs) else None
    raw_boxes, pending = [], []
    for kind, cx, cy, r, stage in objs:
        if kind == "parasite":
            r = max(r, 2.0)
            raw_boxes.append((cx - r, cy - r, 2 * r, 2 * r, PARASITE, stage, "circle"))
        else:
            b = nucleus_box(sat, cx, cy)
            if b is None:
                pending.append((cx, cy))
            else:
                raw_boxes.append((*b, WBC, None, "segmented"))
    if status == "uninfected" and any(b[4] == PARASITE for b in raw_boxes):
        raise ValueError(f"{gt}: uninfected patient with parasite labels")
    rec = ImageRecord(file_name="", width=dw, height=dh, source=KEY, group_id=f"{KEY}:{patient}",
                      group_kind="patient",
                      # every object in a field was labelled, so a field without parasites is negative
                      image_label="positive" if any(b[4] == PARASITE for b in raw_boxes) else "negative",
                      extra={"exif_orientation": orient, "patient_status": status, "wbc_from_points": True})
    return rec, raw_boxes, pending, (orient, rw, rh)


def finish(rec: ImageRecord, raw_boxes: list, pending: list, frame: tuple, fallback: tuple, stats: dict) -> None:
    orient, rw, rh = frame
    sides = [(b[2], b[3]) for b in raw_boxes if b[6] == "segmented"]
    fw, fh = (median(s[0] for s in sides), median(s[1] for s in sides)) if sides else fallback
    allb = raw_boxes + [(cx - fw / 2, cy - fh / 2, fw, fh, WBC, None, "fallback") for cx, cy in pending]
    for x, y, w, h, cls, stage, method in allb:
        stats[method] = stats.get(method, 0) + 1
        b = clip_box(Box(*raw_box_to_display(x, y, w, h, orient, rw, rh), cls, 0, stage), rec.width, rec.height)
        if b is not None:
            rec.boxes.append(b)


def convert(unpacked: Path, stats: Optional[dict] = None) -> list[ImageRecord]:
    root = Path(unpacked)
    stats = {} if stats is None else stats
    pairs, skipped = [], []
    for img in sorted(root.glob("*/*.jpg")):  # infected patients
        gt = root / "GT_updated" / img.parent.name / (img.stem + ".txt")
        (pairs if gt.exists() else skipped).append((img, gt, img.parent.name, "infected"))
    ubase = root / "NIH-NLM-ThickBloodSmearsU"
    for img in sorted((ubase / "Uninfected Patients").glob("*/tiled/*.tiff")):
        gt = ubase / "Annotations" / img.parent.parent.name / (img.stem + ".txt")
        (pairs if gt.exists() else skipped).append((img, gt, img.parent.parent.name, "uninfected"))
    staged = []
    for img, gt, patient, status in pairs:
        rec, raw_boxes, pending, frame = image_records(img, gt, patient, status, stats)
        rec.file_name = img.relative_to(root).as_posix()
        staged.append((rec, raw_boxes, pending, frame))
    seg = [(b[2], b[3]) for _, rb, _, _ in staged for b in rb if b[6] == "segmented"]
    if not seg:
        raise RuntimeError("no white blood cell nucleus could be segmented; check the images")
    source_fallback = (median(s[0] for s in seg), median(s[1] for s in seg))
    stats["source_median_wbc_box"] = source_fallback
    for rec, raw_boxes, pending, frame in staged:
        finish(rec, raw_boxes, pending, frame, source_fallback, stats)
    stats["images_without_labels"] = len(skipped)
    log.info("NLM: %d images, %d skipped without labels, boxes %s, median WBC box %s",
             len(staged), len(skipped), {k: stats.get(k, 0) for k in ("circle", "segmented", "fallback")},
             source_fallback)
    return [r for r, *_ in staged]
