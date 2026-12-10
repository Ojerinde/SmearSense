"""Count parasites and white blood cells on the app's sample fields in Python, for parity with the browser.

    python tools/app_parity.py build/site

Runs the site's own ONNX file and model.json thresholds with ONNX Runtime and the
Python tiling (smearsense.tiles.grid, 640 px, 20% overlap, black padding) and the same
per-class suppression at IoU 0.5, without the app's white cell scale check. The browser
decodes JPEG with its own decoder, so counts may differ by a few objects; the output
lists both for comparison with tests/js/browser_app.mjs.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from smearsense.tiles import grid  # noqa: E402

TILE, IOU = 640, 0.5


def nms(boxes, scores, iou):
    order = np.argsort(-scores, kind="stable")
    keep = []
    for i in order:
        ok = True
        for j in keep:
            x1, y1 = max(boxes[i, 0], boxes[j, 0]), max(boxes[i, 1], boxes[j, 1])
            x2, y2 = min(boxes[i, 2], boxes[j, 2]), min(boxes[i, 3], boxes[j, 3])
            inter = max(0, x2 - x1) * max(0, y2 - y1)
            a = (boxes[i, 2] - boxes[i, 0]) * (boxes[i, 3] - boxes[i, 1])
            b = (boxes[j, 2] - boxes[j, 0]) * (boxes[j, 3] - boxes[j, 1])
            if a + b - inter > 0 and inter / (a + b - inter) > iou:
                ok = False
                break
        if ok:
            keep.append(i)
    return keep


def count(sess, img, th) -> dict:
    a = np.asarray(img.convert("RGB"), np.uint8)
    h, w = a.shape[:2]
    boxes, scores, labels = [], [], []
    size = np.array([[TILE, TILE]], np.int64)
    for x, y, tw, t_h in grid(w, h, TILE, 0.2):
        tile = np.zeros((TILE, TILE, 3), np.uint8)
        tile[:t_h, :tw] = a[y:y + t_h, x:x + tw]
        inp = tile.transpose(2, 0, 1)[None].astype(np.float32) / 255
        lab, box, sc = sess.run(None, {"images": inp, "orig_target_sizes": size})
        lab, box, sc = lab[0], box[0], sc[0]
        for l, b, s in zip(lab, box, sc):
            l = int(l)
            if l not in (0, 1) or s < (th["parasite"] if l == 0 else th["wbc"]):
                continue
            b = np.clip(b, 0, [tw, t_h, tw, t_h])
            if b[2] - b[0] < 1 or b[3] - b[1] < 1:
                continue
            boxes.append(b + [x, y, x, y]); scores.append(float(s)); labels.append(l)
    boxes, scores, labels = np.array(boxes).reshape(-1, 4), np.array(scores), np.array(labels)
    out = {}
    for l, name in ((0, "nPar"), (1, "nWbc")):
        m = labels == l
        out[name] = len(nms(boxes[m], scores[m], IOU)) if m.any() else 0
    return out


def main() -> None:
    import onnxruntime as ort
    from PIL import Image, ImageOps
    site = Path(sys.argv[1])
    scan = site / "scan"
    m = json.loads((scan / "model" / "model.json").read_text())
    sess = ort.InferenceSession(str(scan / "model" / m["onnx"]), providers=["CPUExecutionProvider"])
    rows = []
    for s in m["samples"]:
        img = ImageOps.exif_transpose(Image.open(scan / "samples" / s["file"]))
        rows.append({"file": s["file"], "status": s["status"], **count(sess, img, m["thresholds"])})
        print(json.dumps(rows[-1]), flush=True)


if __name__ == "__main__":
    main()
