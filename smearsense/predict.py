"""Whole-photograph detection with a trained DEIM model, by overlapping tiles.

Tiling follows slicing-aided inference (Akyon et al., ICIP 2022) with SAHI's defaults,
read from its source: 640 px tiles with 20% overlap, and per-class merging of the
detections from overlapping tiles. SAHI merges by greedy union when it keeps only
scores of 0.1 and above, and by non-maximum suppression at IoU 0.5 when it keeps lower
scores; detections are kept down to ``SCORE_FLOOR`` here so that average precision
can be computed, hence suppression at IoU 0.5. SAHI's extra whole-image pass is not
used, because a whole photograph shrunk to 640 px leaves parasites a few pixels wide.

Tiles smaller than 640 px (photographs smaller than a tile) are padded, not
stretched, so objects keep the size the model was trained on.

``adapt_batchnorm`` re-estimates batch-norm statistics on unlabelled tiles from a new
site (Schneider et al., NeurIPS 2020). It uses no labels, and it changes only the
normalisation statistics, not any learned weight.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
import torchvision
from PIL import Image

from .tiles import grid

SCORE_FLOOR = 0.01
TILE, OVERLAP, MERGE_IOU = 640, 0.2, 0.5


def _tensor(img: Image.Image, size: int = TILE) -> torch.Tensor:
    a = np.zeros((size, size, 3), np.uint8)
    arr = np.asarray(img, dtype=np.uint8)
    a[:arr.shape[0], :arr.shape[1]] = arr
    return torch.from_numpy(a).permute(2, 0, 1).float().div_(255.0)  # same scaling as DEIM's ConvertPILImage


class Detector:
    def __init__(self, deim_root: Path, config: Path, checkpoint: Path, device: str = "cuda", batch: int = 32, half: bool = True):
        sys.path.insert(0, str(Path(deim_root).resolve()))
        import engine  # noqa: F401
        from engine.core import YAMLConfig

        from . import deim_plugin  # noqa: F401  registers the dataset and transform names used in the config

        cfg = YAMLConfig(str(config))
        if "HGNetv2" in cfg.yaml_cfg:
            cfg.yaml_cfg["HGNetv2"]["pretrained"] = False
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        weights = state["ema"]["module"] if state.get("ema") else state["model"]
        self.model = cfg.model
        self.model.load_state_dict(weights)
        self.post = cfg.postprocessor
        self.device = torch.device(device)
        self.model.to(self.device).eval()
        self.post.eval()
        self.batch = int(batch)
        self.half = bool(half) and self.device.type == "cuda"
        self._initial_bn = {k: v.clone() for k, v in self.model.state_dict().items()
                            if k.endswith(("running_mean", "running_var", "num_batches_tracked"))}

    @torch.no_grad()
    def _run(self, tiles: list[torch.Tensor]) -> list[dict]:
        out = []
        for i in range(0, len(tiles), self.batch):
            x = torch.stack(tiles[i:i + self.batch]).to(self.device)
            with torch.autocast(self.device.type, enabled=self.half):
                raw = self.model(x)
            sizes = torch.tensor([[TILE, TILE]] * len(x), device=self.device)
            out.extend({k: v.float().cpu() for k, v in r.items()} for r in self.post(raw, sizes))
        return out

    def predict(self, img: Image.Image, score_floor: float = SCORE_FLOOR, scale: float = 1.0) -> dict:
        """Detections in photograph coordinates: boxes (xyxy), scores and labels as numpy arrays.

        ``scale`` resizes the photograph before detection (site scale calibration,
        smearsense/scale.py); boxes are mapped back to the original pixels.
        """
        if scale != 1.0:
            src = img
            img = img.resize((max(1, round(src.width * scale)), max(1, round(src.height * scale))), Image.LANCZOS)
            p = self.predict(img, score_floor)
            p["boxes"] = p["boxes"] / np.array([img.width / src.width, img.height / src.height] * 2, np.float32)
            return p
        w, h = img.size
        windows = grid(w, h, TILE, OVERLAP)
        results = self._run([_tensor(img.crop((x, y, x + tw, y + th))) for x, y, tw, th in windows])
        boxes, scores, labels = [], [], []
        for (x, y, tw, th), r in zip(windows, results):
            keep = r["scores"] >= score_floor
            b = r["boxes"][keep]
            b[:, 0::2] = b[:, 0::2].clamp(0, tw)
            b[:, 1::2] = b[:, 1::2].clamp(0, th)
            ok = (b[:, 2] - b[:, 0] >= 1) & (b[:, 3] - b[:, 1] >= 1)
            boxes.append(b[ok] + torch.tensor([x, y, x, y], dtype=torch.float32))
            scores.append(r["scores"][keep][ok])
            labels.append(r["labels"][keep][ok])
        boxes, scores, labels = torch.cat(boxes), torch.cat(scores), torch.cat(labels)
        keep = torchvision.ops.batched_nms(boxes, scores, labels, MERGE_IOU)
        return {"boxes": boxes[keep].numpy(), "scores": scores[keep].numpy(), "labels": labels[keep].numpy().astype(np.int64)}

    @torch.no_grad()
    def adapt_batchnorm(self, images, max_tiles: int = 512) -> int:
        """Replace batch-norm running statistics with those of unlabelled tiles from the new site.

        Statistics are accumulated as a plain average over all tiles (momentum None),
        the full adaptation of Schneider et al. Returns the number of tiles used.
        """
        bns = [m for m in self.model.modules() if isinstance(m, torch.nn.modules.batchnorm._BatchNorm)]
        for m in bns:
            m.reset_running_stats()
            m.momentum = None
            m.train()
        used, pending = 0, []
        for img in images:
            w, h = img.size
            for x, y, tw, th in grid(w, h, TILE, OVERLAP):
                if tw < TILE or th < TILE:
                    continue  # padding would bias the statistics
                pending.append(_tensor(img.crop((x, y, x + tw, y + th))))
                if len(pending) == self.batch:
                    self.model(torch.stack(pending).to(self.device))
                    used += len(pending)
                    pending = []
                if used >= max_tiles:
                    break
            if used >= max_tiles:
                break
        if pending and used < max_tiles:
            self.model(torch.stack(pending).to(self.device))
            used += len(pending)
        for m in bns:
            m.eval()
        return used

    def reset_batchnorm(self) -> None:
        self.model.load_state_dict(self._initial_bn, strict=False)
        for m in self.model.modules():
            if isinstance(m, torch.nn.modules.batchnorm._BatchNorm):
                m.momentum = 0.1
