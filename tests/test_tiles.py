"""Geometry of windows, tiles and the box-moving augmentations."""
import os
import random
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from smearsense.tiles import clip_boxes, grid, sample_window


def test_grid_covers_image_with_full_tiles():
    for w, h in [(4032, 3024), (750, 750), (2448, 2048), (640, 640), (500, 400)]:
        tiles = grid(w, h, 640, 0.2)
        cover = np.zeros((h, w), bool)
        for x, y, tw, th in tiles:
            assert tw == min(640, w) and th == min(640, h)
            assert 0 <= x and x + tw <= w and 0 <= y and y + th <= h
            cover[y:y + th, x:x + tw] = True
        assert cover.all()


def test_clip_keeps_boxes_by_visible_area():
    boxes = np.array([[10, 10, 50, 50],      # inside
                      [90, 10, 130, 50],     # half inside a 100 px window
                      [97, 10, 137, 50],     # 7.5% inside: dropped at the 10% rule
                      [200, 200, 220, 220]])  # outside
    out, kept = clip_boxes(boxes, 0, 0, 100, 100)
    assert kept.tolist() == [0, 1]
    assert out[1].tolist() == [90, 10, 100, 50]


def test_window_contains_anchor_centre():
    rng = random.Random(0)
    for _ in range(500):
        w, h = rng.randint(700, 4000), rng.randint(700, 4000)
        x, y = rng.uniform(0, w - 20), rng.uniform(0, h - 20)
        anchor = (x, y, x + 20, y + 20)
        x0, y0, sw, sh = sample_window(w, h, 640, rng, anchor)
        assert 0 <= x0 <= w - sw and 0 <= y0 <= h - sh
        assert x0 <= x + 10 <= x0 + sw and y0 <= y + 10 <= y0 + sh


DEIM = os.environ.get("DEIM_ROOT")


@pytest.mark.skipif(not DEIM, reason="set DEIM_ROOT to the DEIM repository to test the augmentations")
def test_rot90_flip_moves_boxes_with_pixels():
    sys.path.insert(0, str(Path(DEIM).resolve()))
    import engine  # noqa: F401
    import torch
    from engine.data._misc import convert_to_tv_tensor

    from smearsense.deim_plugin import Rot90Flip

    a = np.zeros((300, 400, 3), np.uint8)
    a[40:70, 250:330] = 255  # a white block at x 250..330, y 40..70
    target = {"boxes": convert_to_tv_tensor(torch.tensor([[250., 40., 330., 70.]]), "boxes", "xyxy", (300, 400)),
              "labels": torch.tensor([0])}
    op = Rot90Flip()
    for seed in range(40):
        random.seed(seed)
        img, tg, _ = op((Image.fromarray(a), target, None))
        m = np.asarray(img)[..., 0] > 128
        ys, xs = np.nonzero(m)
        assert torch.as_tensor(tg["boxes"]).tolist()[0] == [xs.min(), ys.min(), xs.max() + 1, ys.max() + 1]


def test_augmentation_stops_at_the_last_stage():
    import os
    import sys
    deim = os.environ.get("DEIM_ROOT")
    if not deim:
        import pytest
        pytest.skip("DEIM_ROOT not set")
    sys.path.insert(0, deim)
    import engine  # noqa: F401
    from PIL import Image

    from smearsense import deim_plugin as P

    class D:
        epoch = 0
    img = Image.new("RGB", (64, 64), (120, 60, 160))
    jitter, blur = P.StainJitter(stop_epoch=50), P.BlurNoise(blur_p=1.0, noise_p=1.0, stop_epoch=50)
    d = D()
    d.epoch = 49
    assert jitter(img, {}, d)[0].tobytes() != img.tobytes()
    d.epoch = 50
    assert jitter(img, {}, d)[0] is img and blur(img, {}, d)[0] is img
    from engine.solver._solver import BaseSolver
    assert BaseSolver.load_resume_state._smearsense_barrier
