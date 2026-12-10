"""Write the DEIM config for one leave-one-source-out fold.

The model, loss and optimiser settings are DEIM-D-FINE-S as released
(configs/deim_dfine/deim_hgnetv2_s_coco.yml and configs/base/deim.yml in the DEIM
repository), fine-tuned from its COCO checkpoint. Only these change:

* Data: SmearCrops and SmearTiles (deim_plugin.py) in place of COCO, two classes.
* Augmentation: DEIM's zoom-out and IoU crop are dropped because they change object
  scale by up to four times, while all sources here were imaged at 100x oil with
  median parasite sizes of 37 to 49 px; scale varies only by the 0.8 to 1.2 factor in
  SmearCrops. DEIM's mosaic is replaced by a native-scale mosaic. Colour, blur and
  orientation augmentation are added (deim_plugin.py).
* Schedule: the shape of DEIM's base schedule (configs/base/deim.yml): 58 epochs,
  mosaic and mixup from epoch 4 to 29, flat learning rate to epoch 29, augmentation
  stopped for the last 8 epochs. DEIM's policy stops only the operations it names, so
  the colour, blur, noise and scale augmentations stop themselves at the same epoch.
  An epoch here is a fixed number of sampled windows.
* Batch: the learning rates are those DEIM sets for a total batch of 32 and are scaled
  linearly when the batch differs (Goyal et al., arXiv 1706.02677, 2017).
* Recipe v2 (docs/PROTOCOL_V2.md) changes one thing in training: the backbone is
  HGNetv2MixStyle (deim_plugin.py), HGNetv2 with MixStyle after its two shallowest
  stages (Zhou et al., ICLR 2021). Recipe v1 is the configuration the first
  leave-one-source-out results were produced with.
* Iteration-counted settings: DEIM gives the learning-rate warmup (2,000 iterations),
  the EMA warmup (1,000 updates) and the EMA decay (0.9999, an averaging window of
  1/(1 - 0.9999) = 10,000 updates) in iterations of a COCO epoch, which is 3,696
  iterations (118,287 train2017 images, batch 32, last partial batch dropped). Our
  epochs are far shorter, and a 10,000-update window would exceed the whole run, so
  these three are rescaled to keep the same length in epochs.

DEIM's own configs are included for the model definition, runtime and optimiser
defaults only; its dataset files are not included, because DEIM passes every key of a
merged dataset section to the dataset class.
"""
from __future__ import annotations

from pathlib import Path

import yaml

REF_BATCH = 32
EPOCHS, NO_AUG_EPOCHS = 58, 8  # deim.yml
NO_AUG_FROM = EPOCHS - NO_AUG_EPOCHS  # 50: DEIM's policy and collate stop_epoch
REF_ITERS_PER_EPOCH = 118_287 // REF_BATCH  # COCO train2017 in DEIM's loader, drop_last=True
REF_WARMUP_ITER, REF_EMA_WARMUPS, REF_EMA_DECAY = 2000, 1000, 0.9999
RECIPES = ("v1", "v2")


def iteration_settings(iters_per_epoch: int) -> dict:
    """DEIM's warmup and EMA settings rescaled to keep their length in epochs."""
    r = iters_per_epoch / REF_ITERS_PER_EPOCH
    return {"warmup_iter": max(1, round(REF_WARMUP_ITER * r)),
            "ema_warmups": max(1, round(REF_EMA_WARMUPS * r)),
            "ema_decay": round(1 - (1 - REF_EMA_DECAY) / r, 6)}


def make_config(deim_root: Path, held_out: str, roots: list[str], output_dir: str,
                samples_per_epoch: int = 8000, total_batch: int = 32, workers: int = 4,
                val_images_per_source: int = 200, seed: int = 0, require_all: bool = True,
                loso: list[str] | None = None, recipe: str = "v1") -> dict:
    if recipe not in RECIPES:
        raise ValueError(f"recipe must be one of {RECIPES}")
    deim_root = Path(deim_root)
    k = total_batch / REF_BATCH
    it = iteration_settings(samples_per_epoch // total_batch)
    common = {"roots": [str(r) for r in roots], "held_out": held_out, "seed": seed, "require_all": require_all,
              "loso": list(loso) if loso else None}
    train_ops = [
        {"type": "NativeMosaic", "size": 640},
        {"type": "StainJitter", "stop_epoch": NO_AUG_FROM},
        {"type": "BlurNoise", "stop_epoch": NO_AUG_FROM},
        {"type": "Rot90Flip"},
        {"type": "RandomHorizontalFlip"},
        {"type": "Resize", "size": [640, 640]},
        {"type": "SanitizeBoundingBoxes", "min_size": 1},
        {"type": "ConvertPILImage", "dtype": "float32", "scale": True},
        {"type": "ConvertBoxes", "fmt": "cxcywh", "normalize": True},
    ]
    backbone = {"name": "B0", "return_idx": [1, 2, 3], "freeze_at": -1, "freeze_norm": False, "use_lab": True}
    cfg = {
        "__include__": [str(deim_root / "configs" / "runtime.yml"),
                        str(deim_root / "configs" / "base" / "dfine_hgnetv2.yml"),
                        str(deim_root / "configs" / "base" / "optimizer.yml")],
        "output_dir": output_dir,
        "task": "detection",
        "evaluator": {"type": "CocoEvaluator", "iou_types": ["bbox"]},
        "num_classes": 2,
        "remap_mscoco_category": False,
        # DEIM-D-FINE-S model (dfine_hgnetv2_s_coco.yml)
        "DEIM": {"backbone": "HGNetv2"},
        "HGNetv2": dict(backbone),
        "HybridEncoder": {"in_channels": [256, 512, 1024], "hidden_dim": 256, "depth_mult": 0.34, "expansion": 0.5},
        "DFINETransformer": {"num_layers": 3, "eval_idx": -1, "activation": "silu", "mlp_act": "silu"},
        # DEIM loss (deim.yml)
        "DEIMCriterion": {"weight_dict": {"loss_mal": 1, "loss_bbox": 5, "loss_giou": 2, "loss_fgl": 0.15, "loss_ddf": 1.5},
                          "losses": ["mal", "boxes", "local"], "gamma": 1.5},
        # Optimiser (deim_hgnetv2_s_coco.yml), learning rates scaled with the batch
        "optimizer": {"type": "AdamW",
                      "params": [{"params": "^(?=.*backbone)(?!.*bn).*$", "lr": 0.0002 * k},
                                 {"params": "^(?=.*(?:norm|bn)).*$", "weight_decay": 0.0}],
                      "lr": 0.0004 * k, "betas": [0.9, 0.999], "weight_decay": 0.0001},
        "use_amp": True, "use_ema": True,
        "ema": {"type": "ModelEMA", "decay": it["ema_decay"], "warmups": it["ema_warmups"], "start": 0},
        "clip_max_norm": 0.1,
        # Schedule (deim.yml)
        "epoches": EPOCHS, "lrsheduler": "flatcosine", "lr_gamma": 0.5, "warmup_iter": it["warmup_iter"],
        "flat_epoch": 29, "no_aug_epoch": NO_AUG_EPOCHS, "checkpoint_freq": 4,
        "train_dataloader": {
            "type": "DataLoader",
            "dataset": {"type": "SmearCrops", **common, "samples_per_epoch": samples_per_epoch,
                        "aug_stop_epoch": NO_AUG_FROM,
                        "transforms": {"type": "Compose", "ops": train_ops,
                                       "policy": {"name": "stop_epoch", "epoch": [4, 29, NO_AUG_FROM], "ops": ["Mosaic"]},
                                       "mosaic_prob": 0.5}},
            "shuffle": True, "num_workers": workers, "drop_last": True, "total_batch_size": total_batch,
            "collate_fn": {"type": "BatchImageCollateFunction", "base_size": 640, "base_size_repeat": 20,
                           "stop_epoch": NO_AUG_FROM, "ema_restart_decay": it["ema_decay"],
                           "mixup_prob": 0.5, "mixup_epochs": [4, 29]},
        },
        "val_dataloader": {
            "type": "DataLoader",
            "dataset": {"type": "SmearTiles", **common, "images_per_source": val_images_per_source,
                        "transforms": {"type": "Compose", "ops": [
                            {"type": "Resize", "size": [640, 640]},
                            {"type": "ConvertPILImage", "dtype": "float32", "scale": True}]}},
            "shuffle": False, "num_workers": workers, "drop_last": False, "total_batch_size": total_batch,
            "collate_fn": {"type": "BatchImageCollateFunction"},
        },
    }
    if recipe == "v2":
        # the new class's section must carry every HGNetv2 setting, those of DEIM's base file included
        with open(deim_root / "configs" / "base" / "dfine_hgnetv2.yml", encoding="utf-8") as f:
            base = yaml.safe_load(f)["HGNetv2"]
        cfg["DEIM"] = {"backbone": "HGNetv2MixStyle"}
        # DEIM's train.py turns off ImageNet loading when fine-tuning, but only in a section named
        # HGNetv2; the backbone comes from the COCO checkpoint, so it is turned off here as v1 has it.
        cfg["HGNetv2MixStyle"] = {**base, **backbone, "pretrained": False}
    return cfg


def write_config(path: Path, **kw) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(make_config(**kw), sort_keys=False), encoding="utf-8")
    return path
