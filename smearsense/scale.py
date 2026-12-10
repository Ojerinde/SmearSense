"""Site scale calibration from white blood cells (change C, docs/PROTOCOL_V2.md section 7).

The detector works on photographs at the native resolution it was trained on. A clinic's
microscope and camera fix the magnification, so the scale of a new site is calibrated
once, without labels, from the size of the white blood cells the model finds, the cells a
microscopist uses as a size reference.

1. Reference: the median side (square root of box area) of predicted white blood cells
   at the model's white blood cell threshold, per validation source; the validated range
   spans the smallest and largest median, and the target is their geometric mean.
2. Probe: ``PROBE_IMAGES`` unlabelled images of the site, spread evenly over its list,
   predicted at factors 2^(-k/2), k = 0..8.
3. Choice: keep f = 1 when at least ``MIN_WBC`` cells are found and their median lies
   within the validated range widened by ``TOLERANCE``; otherwise the factor whose median
   lies closest to the target on a log scale among those with ``MIN_WBC`` cells; f = 1 and
   a flag when none qualifies.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

PROBE_IMAGES = 32
FACTORS = tuple(2 ** (-k / 2) for k in range(9))
MIN_WBC = 20
TOLERANCE = 1.25
WBC_LABEL = 1


def wbc_sides(pred: dict, t_wbc: float) -> np.ndarray:
    b = np.asarray(pred["boxes"], float).reshape(-1, 4)
    keep = (np.asarray(pred["labels"]) == WBC_LABEL) & (np.asarray(pred["scores"]) >= t_wbc)
    return np.sqrt(np.clip((b[keep, 2] - b[keep, 0]) * (b[keep, 3] - b[keep, 1]), 0, None))


def reference(val_pred_dir: Path, t_wbc: float) -> dict:
    """Validated white blood cell size from the fold's own validation predictions."""
    from .score import read_predictions
    med = {}
    for f in sorted(Path(val_pred_dir).glob("*.jsonl.gz")):
        sides = np.concatenate([wbc_sides(p, t_wbc) for p in read_predictions(f).values()] or [np.zeros(0)])
        if len(sides):
            med[f.name.split(".")[0]] = float(np.median(sides))
    if not med:
        raise ValueError(f"no white blood cell predictions in {val_pred_dir}")
    lo, hi = min(med.values()), max(med.values())
    return {"per_source_median_px": med, "range_px": [lo, hi], "target_px": math.sqrt(lo * hi), "wbc_threshold": t_wbc}


def probe_images(images: list[dict], n: int = PROBE_IMAGES) -> list[dict]:
    step = max(1, len(images) // n)
    return images[::step][:n]


def choose(stats: dict[float, tuple[int, float]], ref: dict) -> tuple[float, bool]:
    """``stats`` maps factor -> (white cells found, median side in resized pixels). Returns (factor, flagged)."""
    lo, hi = ref["range_px"]
    n1, m1 = stats.get(1.0, (0, 0.0))
    if n1 >= MIN_WBC and lo / TOLERANCE <= m1 <= hi * TOLERANCE:
        return 1.0, False
    ok = [(abs(math.log(m / ref["target_px"])), f) for f, (n, m) in stats.items() if n >= MIN_WBC and m > 0]
    if not ok:
        return 1.0, True
    return min(ok)[1], False


def calibrate(det, store, images: list[dict], ref: dict) -> dict:
    """Probe the site and choose its factor; ``det`` is a predict.Detector."""
    sample = probe_images(images)
    stats = {}
    for f in FACTORS:
        sides = [wbc_sides(det.predict(store.load(im["file_name"]), scale=f), ref["wbc_threshold"]) for im in sample]
        sides = np.concatenate(sides) if sides else np.zeros(0)
        stats[f] = (int(len(sides)), float(np.median(sides)) if len(sides) else 0.0)
        # boxes come back in original pixels; the size the detector saw is that times f
        stats[f] = (stats[f][0], stats[f][1] * f)
    factor, flagged = choose(stats, ref)
    return {"factor": factor, "flagged": flagged, "probe_images": len(sample),
            "probe": {f"{f:.4f}": {"white_cells": n, "median_side_px": round(m, 1)} for f, (n, m) in stats.items()}}
