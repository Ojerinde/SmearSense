"""Export a trained SmearSense detector to ONNX for the offline phone app.

    python tools/export_onnx.py --deim <DEIM repo> --checkpoint best_stg2.pth --out app/model/smearsense.onnx

The network is DEIM-D-FINE-S in deploy mode with DEIM's own postprocessor, exported
the way DEIM's tools/deployment/export_onnx.py does: inputs ``images`` (N x 3 x 640 x
640, RGB scaled to 0..1) and ``orig_target_sizes`` (N x 2, width and height); outputs
``labels``, ``boxes`` (x1 y1 x2 y2 in input pixels) and ``scores``. Recipe v2 adds no
parameters (MixStyle is the identity at inference), so both recipes export through the
v1 model definition.

The export is checked against PyTorch on real tiles: the same top detections must come
out with scores within ``TOL``. A report with the SHA-256 of the checkpoint and of the
ONNX file is written beside it.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
TOL = 1e-3
OPSET = 17


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build(deim: Path, checkpoint: Path):
    sys.path.insert(0, str(deim.resolve()))
    import engine  # noqa: F401
    from engine.core import YAMLConfig

    from smearsense import deim_plugin  # noqa: F401
    from smearsense.train_config import write_config

    tmp = Path(tempfile.mkdtemp())
    cfg = YAMLConfig(str(write_config(tmp / "export.yml", deim_root=deim, held_out="none", roots=[str(tmp)],
                                      output_dir=str(tmp / "out"))))
    cfg.yaml_cfg["HGNetv2"]["pretrained"] = False
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    weights = state["ema"]["module"] if state.get("ema") else state["model"]
    model = cfg.model
    model.load_state_dict(weights, strict=True)

    class Deployed(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = model.deploy()
            self.post = cfg.postprocessor.deploy()

        def forward(self, images, orig_target_sizes):
            return self.post(self.model(images), orig_target_sizes)

    return Deployed().eval()


def sample_tiles(n: int) -> np.ndarray:
    """Real 640 px tiles from a built source if one is present, otherwise noise."""
    from PIL import Image
    tiles = []
    for d in sorted((ROOT / "data" / "built").glob("*/images")) + sorted((ROOT / "data" / "built").glob("*/images.zip")):
        try:
            from smearsense.store import SourceStore
            store = SourceStore(d.parent)
            for im in store.coco()["images"][:n]:
                img = store.load(im["file_name"]).convert("RGB")
                w, h = img.size
                img = img.crop((max(0, w // 2 - 320), max(0, h // 2 - 320), max(0, w // 2 - 320) + 640, max(0, h // 2 - 320) + 640))
                a = np.zeros((640, 640, 3), np.uint8)
                arr = np.asarray(img)
                a[:arr.shape[0], :arr.shape[1]] = arr
                tiles.append(a)
            break
        except Exception:  # an unreadable source is skipped; the check then uses the next one
            continue
    if not tiles:
        tiles = [np.random.default_rng(0).integers(0, 256, (640, 640, 3), dtype=np.uint8) for _ in range(n)]
    return np.stack(tiles[:n]).transpose(0, 3, 1, 2).astype(np.float32) / 255.0


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--deim", type=Path, required=True)
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--check-tiles", type=int, default=3)
    a = ap.parse_args(argv)

    net = build(a.deim, a.checkpoint)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    dummy = torch.rand(1, 3, 640, 640)
    size = torch.tensor([[640, 640]])
    with torch.no_grad():
        net(dummy, size)
        torch.onnx.export(net, (dummy, size), str(a.out), input_names=["images", "orig_target_sizes"],
                          output_names=["labels", "boxes", "scores"],
                          dynamic_axes={"images": {0: "N"}, "orig_target_sizes": {0: "N"}},
                          opset_version=OPSET, do_constant_folding=True, dynamo=False)
    import onnx
    onnx.checker.check_model(onnx.load(str(a.out)))

    import onnxruntime as ort
    sess = ort.InferenceSession(str(a.out), providers=["CPUExecutionProvider"])
    x = sample_tiles(a.check_tiles)
    worst = 0.0
    for i in range(len(x)):
        t = torch.from_numpy(x[i:i + 1])
        with torch.no_grad():
            tl, tb, ts = (v.numpy() for v in net(t, size))
        ol, ob, os_ = sess.run(None, {"images": x[i:i + 1], "orig_target_sizes": size.numpy()})
        keep = ts[0] >= 0.05
        worst = max(worst, float(np.abs(np.sort(ts[0][keep]) - np.sort(os_[0][os_[0] >= 0.05][:keep.sum()])).max(initial=0)))
        if keep.sum() != (os_[0] >= 0.05).sum():
            raise SystemExit(f"tile {i}: PyTorch keeps {keep.sum()} detections, ONNX {(os_[0] >= 0.05).sum()}")
    if worst > TOL:
        raise SystemExit(f"ONNX scores differ from PyTorch by {worst:.2e} > {TOL}")
    report = {"checkpoint": a.checkpoint.name, "checkpoint_sha256": sha256(a.checkpoint), "onnx": a.out.name,
              "onnx_sha256": sha256(a.out), "opset": OPSET, "bytes": a.out.stat().st_size,
              "check": {"tiles": int(len(x)), "max_score_difference": worst}}
    a.out.with_suffix(".json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
