"""Render training windows after augmentation, with their boxes, for visual checking.

    python scripts/render_augment.py --deim <DEIM repo> --roots data/built --held-out colombia_ins --out augment.jpg

Parasite boxes are drawn red and white blood cell boxes blue. Each row shows one
step of the pipeline applied on top of the previous ones, so a box that drifts off
its object after a step points to that step.
"""
from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

from PIL import Image, ImageDraw


def draw(img, target, label=""):
    im = img.copy()
    d = ImageDraw.Draw(im)
    for b, l in zip(target["boxes"].tolist(), target["labels"].tolist()):
        d.rectangle(b, outline=(230, 30, 30) if l == 0 else (30, 90, 230), width=3)
    d.rectangle([0, 0, 150, 22], fill="black")
    d.text((4, 4), label, fill="yellow")
    return im.resize((320, round(320 * im.height / im.width)))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--deim", required=True)
    ap.add_argument("--roots", nargs="+", default=["data/built"])
    ap.add_argument("--held-out", default="colombia_ins")
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--out", default="augment.jpg")
    a = ap.parse_args()
    sys.path.insert(0, str(Path(a.deim).resolve()))
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import engine  # noqa: F401
    from smearsense.deim_plugin import BlurNoise, Mosaic, Rot90Flip, SmearCrops, StainJitter

    ds = SmearCrops(a.roots, a.held_out, transforms=None, samples_per_epoch=1000, require_all=False)
    ds.set_epoch(10)
    steps = [("crop", None), ("mosaic", Mosaic()), ("stain", StainJitter()), ("blur+noise", BlurNoise(blur_p=1, noise_p=1)),
             ("rot90+flip", Rot90Flip())]
    random.seed(1)
    cols = []
    for i in range(a.n):
        img, tg = ds.load_item(i)
        col = []
        for name, op in steps:
            if op is not None:
                img, tg, _ = op((img, tg, ds))
            col.append(draw(img, tg, name))
        cols.append(col)
    w, h = 320, max(im.height for col in cols for im in col)
    sheet = Image.new("RGB", (w * len(cols), h * len(steps)), "white")
    for c, col in enumerate(cols):
        for r, im in enumerate(col):
            sheet.paste(im, (c * w, r * h))
    sheet.save(a.out, quality=88)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
