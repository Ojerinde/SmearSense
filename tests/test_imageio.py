"""The box transform must agree with PIL's own EXIF rotation for every supported tag."""
import numpy as np
import pytest
from PIL import Image

from smearsense.imageio import load_image, raw_box_to_display


@pytest.mark.parametrize("orient", [1, 3, 6, 8])
def test_raw_box_matches_pil_rotation(tmp_path, orient):
    raw_w, raw_h = 64, 40
    arr = np.zeros((raw_h, raw_w, 3), np.uint8)
    x, y, w, h = 10, 5, 7, 3  # a red block in stored-pixel coordinates
    arr[y:y + h, x:x + w] = (255, 0, 0)
    img = Image.fromarray(arr)
    exif = img.getexif()
    exif[274] = orient
    p = tmp_path / f"o{orient}.jpg"
    img.save(p, exif=exif, quality=100, subsampling=0)
    shown = np.asarray(load_image(p))
    ys, xs = np.where(shown[..., 0] > 128)
    found = (xs.min(), ys.min(), xs.max() - xs.min() + 1, ys.max() - ys.min() + 1)
    assert tuple(round(v) for v in raw_box_to_display(x, y, w, h, orient, raw_w, raw_h)) == found


def test_mirrored_orientation_rejected():
    with pytest.raises(ValueError):
        raw_box_to_display(0, 0, 1, 1, 5, 10, 10)
