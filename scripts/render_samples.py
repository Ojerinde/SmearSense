"""Draw built boxes on images read through smearsense.imageio.load_image.

Usage: python scripts/render_samples.py <built source dir> [n] [crop]
Writes <dir>/QA_samples.jpg: n images (default 4), each cropped to a window around
the boxes so cells are visible. Parasites red, white blood cells blue, ignored grey.
"""
import json
import random
import sys
from pathlib import Path

from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from smearsense.imageio import load_image  # noqa: E402

COLOURS = {1: (230, 0, 0), 2: (0, 90, 255)}


def main() -> None:
    d = Path(sys.argv[1])
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    crop = int(sys.argv[3]) if len(sys.argv) > 3 else 900
    coco = json.loads((d / "annotations.json").read_text())
    by = {}
    for a in coco["annotations"]:
        by.setdefault(a["image_id"], []).append(a)
    pool = [im for im in coco["images"] if any(a["category_id"] == 2 for a in by.get(im["id"], []))]
    pool = [im for im in pool if any(a["category_id"] == 1 for a in by.get(im["id"], []))] or pool
    random.Random(0).shuffle(pool)
    tiles = []
    for im in pool[:n]:
        img = load_image(d / "images" / im["file_name"])
        assert img.size == (im["width"], im["height"]), (im["file_name"], img.size)
        dr = ImageDraw.Draw(img)
        anns = by[im["id"]]
        for a in anns:
            x, y, w, h = a["bbox"]
            dr.rectangle([x, y, x + w, y + h], outline=(128, 128, 128) if a["ignore"] else COLOURS[a["category_id"]],
                         width=max(2, im["width"] // 800))
        wbc = [a for a in anns if a["category_id"] == 2][0]
        cx, cy = wbc["bbox"][0] + wbc["bbox"][2] / 2, wbc["bbox"][1] + wbc["bbox"][3] / 2
        half = min(crop, im["width"], im["height"]) // 2
        x0 = int(min(max(0, cx - half), im["width"] - 2 * half))
        y0 = int(min(max(0, cy - half), im["height"] - 2 * half))
        t = img.crop((x0, y0, x0 + 2 * half, y0 + 2 * half)).resize((450, 450))
        ImageDraw.Draw(t).text((6, 6), Path(im["file_name"]).name, fill=(0, 0, 0))
        tiles.append(t)
    sheet = Image.new("RGB", (450 * len(tiles), 450), "white")
    for i, t in enumerate(tiles):
        sheet.paste(t, (450 * i, 0))
    out = d / "QA_samples.jpg"
    sheet.save(out, quality=90)
    print(out)


if __name__ == "__main__":
    main()
