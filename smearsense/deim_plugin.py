"""SmearSense datasets and augmentations, registered into the DEIM training engine.

DEIM (Huang et al., CVPR 2025; Apache 2.0) is used unmodified. Importing this module
after DEIM's ``engine`` package registers the classes below under the names the
YAML config refers to, through DEIM's own ``register`` decorator.

Datasets
* ``SmearCrops``: training windows drawn on the fly from the training sources of one
  leave-one-source-out fold. Each draw picks a source with equal probability, as
  DomainBed builds every minibatch from equal shares of each training domain
  (Gulrajani and Lopez-Paz, ICLR 2021), so the largest source does not dominate.
  Within a source an image is drawn at random, and three times in four the window is
  placed on a random annotated object so that crops carry objects; the rest are
  placed uniformly, which keeps empty background and uninfected fields in training.
* ``SmearTiles``: a fixed set of grid tiles from the validation groups of the
  training sources (up to 200 images per source, 3 tiles each, chosen by hash),
  decoded once and held in memory, with a COCO index for DEIM's COCO evaluator. Used
  only to choose the checkpoint; the held-out source is never read during training.

Augmentations (Tellez et al., Medical Image Analysis 2019, section 3.1)
* Basic: 90 degree rotations and mirroring; scaling between 0.8 and 1.2.
* Brightness ratio 0.65 to 1.35 and contrast ratio 0.5 to 1.5.
* HSV-light: hue and saturation shifts within +-0.1. HSV and HED augmentation
  performed alike in that study and light was slightly better; the HED variant is not
  used because its colour deconvolution matrix is specific to H&E, not Giemsa.
* Blur and noise for phone optics; Tellez et al. set their ranges by visual
  examination, and the same was done here (scripts/render_augment.py).

Labels: parasite is class 0 and white blood cell class 1. Boxes flagged ``ignore``
in the common format are not training targets and are crowd regions in evaluation.
"""
from __future__ import annotations

import hashlib
import math
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torchvision
import torchvision.transforms.v2.functional as F
from PIL import Image, ImageFilter

from engine.core import register
from engine.data._misc import convert_to_tv_tensor
from engine.data.dataset._dataset import DetDataset

from . import sources as S
from .schema import PARASITE, WBC
from .splits import fold_for, split_images
from .store import SourceStore, find_sources
from .tiles import MIN_AREA_RATIO, clip_boxes, coco_to_xyxy, grid, sample_window

LABEL = {PARASITE: 0, WBC: 1}
NUM_CLASSES = 2


def _torchvision_compat() -> None:
    """DEIM's transforms override ``_transform`` and ``_get_params``; newer torchvision
    calls the public ``transform`` and ``make_params`` instead. Alias the old names to
    the new ones, so DEIM runs unmodified on either version."""
    import inspect

    import torchvision.transforms.v2 as T
    from engine.data.transforms import _transforms as deim_t

    if "transform" not in vars(T.Transform):
        return  # older torchvision still calls the private names
    for _, cls in inspect.getmembers(deim_t, inspect.isclass):
        if issubclass(cls, T.Transform) and cls.__module__ == deim_t.__name__:
            if "_transform" in vars(cls) and "transform" not in vars(cls):
                cls.transform = cls._transform
            if "_get_params" in vars(cls) and "make_params" not in vars(cls):
                cls.make_params = cls._get_params


_torchvision_compat()


def _barrier_before_reload() -> None:
    """Make every rank wait at a barrier before DEIM reloads a checkpoint.

    When stage 2 starts (collate ``stop_epoch``), every rank reloads best_stg1.pth, which
    only rank 0 writes (``save_on_master``) at the end of the previous epoch, with no
    barrier in between; another rank can then read the file while it is being written.
    A barrier closes that window. The DEIM source stays unmodified; the method is
    wrapped at import, and outside distributed training the wrapper does nothing extra.
    """
    import torch.distributed as dist
    from engine.solver._solver import BaseSolver

    if getattr(BaseSolver.load_resume_state, "_smearsense_barrier", False):
        return
    original = BaseSolver.load_resume_state

    def load_resume_state(self, path):
        if dist.is_available() and dist.is_initialized():
            dist.barrier()
        return original(self, path)

    load_resume_state._smearsense_barrier = True
    BaseSolver.load_resume_state = load_resume_state


_barrier_before_reload()


def _augmenting(dataset, stop_epoch) -> bool:
    """False from ``stop_epoch`` on: DEIM's last stage trains without augmentation."""
    return stop_epoch is None or getattr(dataset, "epoch", -1) < stop_epoch


def _load_split(roots, held_out: str, split: str, val_fraction: float, seed: int, require_all: bool, loso=None):
    found = find_sources([Path(r) for r in roots])
    fold = fold_for(held_out, loso)
    missing = [k for k in fold.train_sources if k not in found]
    if missing and require_all:
        raise FileNotFoundError(f"training sources not attached: {missing}")
    per_source = {}
    for key in fold.train_sources:
        if key not in found:
            continue
        store = SourceStore(found[key])
        coco = store.coco()
        anns: dict[int, list] = {}
        for a in coco["annotations"]:
            anns.setdefault(a["image_id"], []).append(a)
        parts = split_images(coco["images"], fold, val_fraction, seed)
        ims = parts[split]
        per_source[key] = (store, ims, anns)
    if not per_source:
        raise FileNotFoundError("no training source found under " + ", ".join(map(str, roots)))
    return per_source


def _target(boxes_xyxy: np.ndarray, labels: np.ndarray, crowd: np.ndarray, w: int, h: int, image_id: int, idx: int) -> dict:
    boxes = torch.as_tensor(boxes_xyxy, dtype=torch.float32).reshape(-1, 4)
    return {
        "boxes": convert_to_tv_tensor(boxes, key="boxes", box_format="xyxy", spatial_size=(h, w)),
        "labels": torch.as_tensor(labels, dtype=torch.int64),
        "image_id": torch.tensor([image_id]),
        "area": (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1]),
        "iscrowd": torch.as_tensor(crowd, dtype=torch.int64),
        "orig_size": torch.as_tensor([w, h]),
        "idx": torch.tensor([idx]),
    }


@register()
class SmearCrops(DetDataset):
    __inject__ = ["transforms"]

    def __init__(self, roots, held_out, transforms=None, crop=640, samples_per_epoch=8000,
                 scale_range=(0.8, 1.2), object_prob=0.75, val_fraction=0.15, seed=0, require_all=True, loso=None,
                 aug_stop_epoch=None):
        self.per_source = _load_split(roots, held_out, "train", val_fraction, seed, require_all, loso)
        self.keys = sorted(self.per_source)
        self.transforms = transforms
        self.crop, self.n = int(crop), int(samples_per_epoch)
        self.scale_range, self.object_prob, self.seed = tuple(scale_range), float(object_prob), int(seed)
        self.aug_stop_epoch = aug_stop_epoch
        self.objects = {}  # per source: list of (image index, annotation) that can anchor a window
        for k in self.keys:
            _, ims, anns = self.per_source[k]
            self.objects[k] = [(i, a) for i, im in enumerate(ims) for a in anns.get(im["id"], []) if not a["ignore"]]
        print("SmearCrops:", {k: (len(self.per_source[k][1]), len(self.objects[k])) for k in self.keys})

    def __len__(self):
        return self.n

    def load_item(self, idx):
        # Deterministic per (seed, epoch, index), independent of worker count.
        rng = random.Random(hashlib.sha256(f"{self.seed}:{self.epoch}:{idx}".encode()).digest())
        key = self.keys[rng.randrange(len(self.keys))]
        store, ims, anns = self.per_source[key]
        anchor = None
        if self.objects[key] and rng.random() < self.object_prob:
            i, a = self.objects[key][rng.randrange(len(self.objects[key]))]
            x, y, w, h = a["bbox"]
            anchor = (x, y, x + w, y + h)
        else:
            i = rng.randrange(len(ims))
        im = ims[i]
        scale = rng.uniform(*self.scale_range)  # drawn in every epoch so the other draws keep their order
        if not _augmenting(self, self.aug_stop_epoch):
            scale = 1.0
        side = int(round(self.crop / scale))
        x0, y0, sw, sh = sample_window(im["width"], im["height"], side, rng, anchor)
        img = store.load(im["file_name"])
        if img.size != (im["width"], im["height"]):
            raise ValueError(f"{key}/{im['file_name']}: size {img.size} differs from annotation")
        img = img.crop((x0, y0, x0 + sw, y0 + sh))
        a_list = anns.get(im["id"], [])
        boxes, kept = clip_boxes(coco_to_xyxy(a_list), x0, y0, sw, sh)
        ignore = np.array([a_list[j]["ignore"] for j in kept], dtype=bool)
        labels = np.array([LABEL[a_list[j]["category_id"]] for j in kept], dtype=np.int64)
        boxes, labels = boxes[~ignore], labels[~ignore]
        out = int(round(max(sw, sh) * scale))
        if (sw, sh) != (out, out):
            f = out / max(sw, sh)
            img = img.resize((max(1, round(sw * f)), max(1, round(sh * f))), Image.BILINEAR)
            boxes = boxes * f
        w, h = img.size
        return img, _target(boxes, labels, np.zeros(len(labels)), w, h, image_id=idx, idx=idx)


@register()
class SmearTiles(torchvision.datasets.CocoDetection):
    """Fixed validation tiles. Subclasses CocoDetection only so that DEIM's
    ``get_coco_api_from_dataset`` takes the ``coco`` index directly."""

    __inject__ = ["transforms"]

    def __init__(self, roots, held_out, transforms=None, tile=640, overlap=0.2, images_per_source=200,
                 tiles_per_image=3, val_fraction=0.15, seed=0, require_all=True, loso=None):
        from pycocotools.coco import COCO  # faster_coco_eval installs itself under this name in DEIM

        self._transforms = transforms
        per_source = _load_split(roots, held_out, "val", val_fraction, seed, require_all, loso)
        self.sources = sorted(per_source)
        self.items = []   # (source, file_name, x0, y0, w, h)
        self.pixels = []  # uint8 arrays, decoded once: a full photograph takes about 0.1 s to decode
        images, annotations = [], []
        h_ = lambda *parts: hashlib.sha256(":".join(map(str, (seed, *parts))).encode()).hexdigest()
        for key in self.sources:
            store, ims, anns = per_source[key]
            # Fixed choice by hash, independent of file order: images first, then tiles within each.
            for im in sorted(ims, key=lambda m: h_(key, m["file_name"]))[:images_per_source]:
                tiles = sorted(grid(im["width"], im["height"], tile, overlap), key=lambda t: h_(key, im["file_name"], *t))
                full = store.load(im["file_name"])
                for (x0, y0, w, h) in tiles[:tiles_per_image]:
                    tid = len(self.items)
                    self.items.append((key, im["file_name"], x0, y0, w, h))
                    self.pixels.append(np.asarray(full.crop((x0, y0, x0 + w, y0 + h)), dtype=np.uint8))
                    images.append({"id": tid, "width": w, "height": h, "file_name": f"{key}/{im['file_name']}@{x0},{y0}"})
                    a_list = anns.get(im["id"], [])
                    boxes, kept = clip_boxes(coco_to_xyxy(a_list), x0, y0, w, h)
                    for b, j in zip(boxes, kept):
                        a = a_list[j]
                        bw, bh = float(b[2] - b[0]), float(b[3] - b[1])
                        annotations.append({"id": len(annotations) + 1, "image_id": tid, "category_id": LABEL[a["category_id"]],
                                            "bbox": [float(b[0]), float(b[1]), bw, bh], "area": bw * bh,
                                            "iscrowd": int(a["ignore"])})
        self.coco = COCO()
        self.coco.dataset = {"images": images, "annotations": annotations,
                             "categories": [{"id": 0, "name": "parasite"}, {"id": 1, "name": "wbc"}]}
        self.coco.createIndex()
        self.ids = list(range(len(self.items)))
        print("SmearTiles:", len(self.items), "tiles,", len(annotations), "boxes from", self.sources)

    def __len__(self):
        return len(self.items)

    def __repr__(self):
        return f"SmearTiles({len(self.items)} tiles from {self.sources})"

    def __getitem__(self, idx):
        key, fname, x0, y0, w, h = self.items[idx]
        img = Image.fromarray(self.pixels[idx])
        anns = self.coco.imgToAnns[idx]
        boxes = coco_to_xyxy(anns).reshape(-1, 4)
        labels = np.array([a["category_id"] for a in anns], dtype=np.int64)
        crowd = np.array([a["iscrowd"] for a in anns], dtype=np.int64)
        target = _target(boxes, labels, crowd, w, h, image_id=idx, idx=idx)
        if self._transforms is not None:
            img, target, _ = self._transforms(img, target, self)
        return img, target

    def set_epoch(self, epoch):
        self._epoch = epoch

    @property
    def epoch(self):
        return getattr(self, "_epoch", -1)


# ---------------------------------------------------------------- augmentations


def _unpack(inputs):
    inputs = inputs if len(inputs) > 1 else inputs[0]
    return inputs


def _boxes(target) -> torch.Tensor:
    return torch.as_tensor(target["boxes"]).reshape(-1, 4).float()


def _set_boxes(target, boxes: torch.Tensor, w: int, h: int) -> dict:
    target["boxes"] = convert_to_tv_tensor(boxes.reshape(-1, 4), key="boxes", box_format="xyxy", spatial_size=(h, w))
    target["area"] = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    target["orig_size"] = torch.as_tensor([w, h])
    return target


class Mosaic(nn.Module):
    """Four quarter windows at native scale in one 2x2 canvas, the other three drawn from a cache.

    DEIM's Dense O2O raises the number of targets per image with mosaic (Huang et al.,
    CVPR 2025). DEIM's own mosaic shrinks each image to fit, which would halve every
    parasite; here each quarter is a random window of a sample, unscaled, so object size
    stays as the microscope recorded it. Decoding a phone photograph costs about 0.1 s,
    so the three extra quarters come from a cache of recent samples, as in the cached
    mosaic of RTMDet (Lyu et al., arXiv 2212.07784, 2022), with DEIM's cache settings
    (50 samples, random eviction). The class keeps the name ``Mosaic`` because DEIM's
    augmentation schedule switches it by that name.
    """

    def __init__(self, size=640, min_area_ratio=MIN_AREA_RATIO, max_cached=50):
        super().__init__()
        self.size, self.min_area_ratio, self.max_cached = int(size), float(min_area_ratio), int(max_cached)
        self.cache = []  # per DataLoader worker, since each worker holds its own copy

    def _quarter(self, img, target, q):
        w, h = img.size
        sw, sh = min(q, w), min(q, h)
        x0, y0 = random.randint(0, w - sw), random.randint(0, h - sh)
        boxes, kept = clip_boxes(_boxes(target).numpy(), x0, y0, sw, sh, self.min_area_ratio)
        return img.crop((x0, y0, x0 + sw, y0 + sh)), torch.as_tensor(boxes), target["labels"][torch.as_tensor(kept, dtype=torch.long)]

    def forward(self, *inputs):
        img, target, dataset = _unpack(inputs)
        self.cache.append((img, {"boxes": _boxes(target).clone(), "labels": target["labels"].clone()}))
        if len(self.cache) > self.max_cached:
            self.cache.pop(random.randrange(len(self.cache) - 1))  # never the newest
        while len(self.cache) < 4:  # first samples of a worker
            im2, tg2 = dataset.load_item(random.randrange(len(dataset)))
            self.cache.insert(0, (im2, {"boxes": _boxes(tg2), "labels": tg2["labels"]}))
        q = self.size // 2
        canvas = Image.new("RGB", (self.size, self.size), (0, 0, 0))
        samples = [(img, target)] + [self.cache[random.randrange(len(self.cache))] for _ in range(3)]
        all_b, all_l = [], []
        for n, (im, tg) in enumerate(samples):
            piece, b, l = self._quarter(im, tg, q)
            ox, oy = (n % 2) * q, (n // 2) * q
            canvas.paste(piece, (ox, oy))
            all_b.append(b.reshape(-1, 4) + torch.tensor([ox, oy, ox, oy], dtype=torch.float32))
            all_l.append(l)
        target = dict(target)
        target["labels"] = torch.cat(all_l)
        target["iscrowd"] = torch.zeros(len(target["labels"]), dtype=torch.int64)
        target = _set_boxes(target, torch.cat(all_b).reshape(-1, 4), self.size, self.size)
        return canvas, target, dataset


class StainJitter(nn.Module):
    """Brightness, contrast, hue and saturation perturbation (Tellez et al. 2019, BC + HSV-light)."""

    def __init__(self, brightness=(0.65, 1.35), contrast=(0.5, 1.5), hue=0.1, saturation=0.1, p=1.0,
                 stop_epoch=None):
        super().__init__()
        self.stop_epoch = stop_epoch
        self.brightness, self.contrast = tuple(brightness), tuple(contrast)
        self.hue, self.saturation, self.p = float(hue), float(saturation), float(p)

    def forward(self, *inputs):
        img, target, dataset = _unpack(inputs)
        if not _augmenting(dataset, self.stop_epoch):
            return img, target, dataset
        if random.random() < self.p:
            ops = [
                lambda im: F.adjust_brightness(im, random.uniform(*self.brightness)),
                lambda im: F.adjust_contrast(im, random.uniform(*self.contrast)),
                lambda im: F.adjust_saturation(im, 1.0 + random.uniform(-self.saturation, self.saturation)),
                lambda im: F.adjust_hue(im, random.uniform(-self.hue, self.hue)),
            ]
            random.shuffle(ops)
            for op in ops:
                img = op(img)
        return img, target, dataset


class BlurNoise(nn.Module):
    """Defocus blur and sensor noise, as phone capture at the eyepiece produces."""

    def __init__(self, blur_sigma=(0.0, 1.5), blur_p=0.3, noise_std=(0.0, 0.03), noise_p=0.3, stop_epoch=None):
        super().__init__()
        self.stop_epoch = stop_epoch
        self.blur_sigma, self.blur_p = tuple(blur_sigma), float(blur_p)
        self.noise_std, self.noise_p = tuple(noise_std), float(noise_p)

    def forward(self, *inputs):
        img, target, dataset = _unpack(inputs)
        if not _augmenting(dataset, self.stop_epoch):
            return img, target, dataset
        if random.random() < self.blur_p:
            img = img.filter(ImageFilter.GaussianBlur(random.uniform(*self.blur_sigma)))
        if random.random() < self.noise_p:
            a = np.asarray(img, dtype=np.float32) / 255.0
            # numpy's global generator is not reseeded per DataLoader worker; Python's is.
            gen = np.random.default_rng(random.getrandbits(64))
            a = a + gen.normal(0.0, random.uniform(*self.noise_std), a.shape).astype(np.float32)
            img = Image.fromarray((np.clip(a, 0, 1) * 255 + 0.5).astype(np.uint8))
        return img, target, dataset


class Rot90Flip(nn.Module):
    """Random multiple of 90 degrees and random mirroring: a smear field has no up or left."""

    def forward(self, *inputs):
        img, target, dataset = _unpack(inputs)
        b = _boxes(target)
        w, h = img.size
        if random.random() < 0.5:  # vertical mirror
            img = img.transpose(Image.FLIP_TOP_BOTTOM)
            b = torch.stack([b[:, 0], h - b[:, 3], b[:, 2], h - b[:, 1]], 1)
        for _ in range(random.randrange(4)):  # 90 degrees counter-clockwise each
            img = img.transpose(Image.ROTATE_90)
            b = torch.stack([b[:, 1], w - b[:, 2], b[:, 3], w - b[:, 0]], 1)
            w, h = h, w
        target = _set_boxes(dict(target), b.reshape(-1, 4), w, h)
        return img, target, dataset


register(name="NativeMosaic", force=True)(Mosaic)
register(force=True)(StainJitter)
register(force=True)(BlurNoise)
register(force=True)(Rot90Flip)


# ------------------------------------------------------------------ recipe v2: MixStyle

MIXSTYLE_P, MIXSTYLE_ALPHA, MIXSTYLE_EPS = 0.5, 0.1, 1e-6  # the official defaults
MIXSTYLE_AFTER_STAGES = (0, 1)  # the two shallowest stages, as res1 and res2 in the official recommendation


def mixstyle(x: torch.Tensor, p: float = MIXSTYLE_P, alpha: float = MIXSTYLE_ALPHA, eps: float = MIXSTYLE_EPS) -> torch.Tensor:
    """MixStyle (Zhou et al., ICLR 2021; official code github.com/KaiyangZhou/mixstyle-release), training only.

    With probability ``p`` per call, each feature map is normalised by its own per-channel
    mean and standard deviation over space and re-styled with a convex mix of its
    statistics and those of another sample of the batch (random pairing), the weight
    drawn per sample from Beta(alpha, alpha). The statistics are detached, as in the
    official code. They are computed in float32, because under mixed precision the
    variance of a float16 map can overflow.
    """
    if x.shape[0] < 2 or random.random() > p:
        return x
    b = x.shape[0]
    xf = x.float()
    mu = xf.mean(dim=(2, 3), keepdim=True).detach()
    sig = (xf.var(dim=(2, 3), keepdim=True) + eps).sqrt().detach()
    lam = torch.distributions.Beta(alpha, alpha).sample((b, 1, 1, 1)).to(x.device)
    perm = torch.randperm(b, device=x.device)
    mu_mix = lam * mu + (1 - lam) * mu[perm]
    sig_mix = lam * sig + (1 - lam) * sig[perm]
    return (((xf - mu) / sig) * sig_mix + mu_mix).to(x.dtype)


def _mixstyle_backbone():
    """Register HGNetv2MixStyle: HGNetv2 with MixStyle after its two shallowest stages.

    The official code recommends two consecutive lower layers (res1 and res2 in ResNets)
    and never the layer closest to the prediction; the first two HGNetv2 stages after the
    stem are their counterparts. The class adds no parameters and keeps HGNetv2's
    constructor, so the COCO checkpoint loads unchanged, and in evaluation mode the
    network computes exactly what HGNetv2 computes.
    """
    from engine.backbone.hgnetv2 import HGNetv2

    class HGNetv2MixStyle(HGNetv2):
        def forward(self, x):
            x = self.stem(x)
            outs = []
            for idx, stage in enumerate(self.stages):
                x = stage(x)
                if self.training and idx in MIXSTYLE_AFTER_STAGES:
                    x = mixstyle(x)
                if idx in self.return_idx:
                    outs.append(x)
            return outs

    HGNetv2MixStyle.__module__ = __name__
    return register(force=True)(HGNetv2MixStyle)


HGNetv2MixStyle = _mixstyle_backbone()
