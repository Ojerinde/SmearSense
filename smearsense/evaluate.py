"""Run a trained fold model over every image that fold is scored on, and save the detections.

Three image sets per fold, each written as one gzipped JSON-lines file per source:

* ``val``: the validation groups of the training sources. Operating thresholds and
  calibration are fitted here, never on test data.
* ``test``: every image of the held-out source.
* ``test_only``: every image of the test-only sources (the Nigerian and NM-AIST sets).

Test and test-only sets are predicted twice: with the trained batch-norm statistics,
and after re-estimating them on that source's unlabelled images (``*_bnadapt``),
so both results can be reported. Scoring (score.py) reads these files on a CPU.
"""
from __future__ import annotations

import argparse
import gzip
import json
import time
from pathlib import Path

from . import sources as S
from .predict import Detector
from .splits import fold_for, split_images
from .store import SourceStore, find_sources


def _write(path: Path, rows) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    tmp = path.with_suffix(path.suffix + ".part")
    with gzip.open(tmp, "wt", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
            n += 1
    tmp.replace(path)
    return n


def _rows(det: Detector, store: SourceStore, images: list[dict]):
    for im in images:
        img = store.load(im["file_name"])
        p = det.predict(img)
        yield {"image_id": im["id"], "file_name": im["file_name"],
               "boxes": [[round(float(v), 1) for v in b] for b in p["boxes"]],
               "scores": [round(float(s), 4) for s in p["scores"]], "labels": p["labels"].tolist()}


def _sample_for_bn(store: SourceStore, images: list[dict], n: int = 64):
    """Unlabelled images of the new site for batch-norm statistics: a fixed spread across the set."""
    step = max(1, len(images) // n)
    for im in images[::step][:n]:
        yield store.load(im["file_name"])


def jobs_for(roots: list[Path], held_out: str, loso=None, val_fraction: float = 0.15, seed: int = 0,
             adapt: bool = True) -> tuple[list[dict], list[str]]:
    """Every (set, source, batch-norm mode) a fold predicts, with its pixel count as its cost.

    The held-out source must be attached; a missing test-only source is reported and skipped.
    """
    found = find_sources(roots)
    fold = fold_for(held_out, loso)
    jobs, skipped = [], []

    def add(split: str, key: str, images: list[dict], modes):
        cost = sum(im["width"] * im["height"] for im in images)
        for bn in modes:
            jobs.append({"split": split, "key": key, "adapt": bn, "cost": cost,
                         "name": f"{split}{'_bnadapt' if bn else ''}/{key}.jsonl.gz"})

    for key in fold.train_sources:
        store = SourceStore(found[key])
        add("val", key, split_images(store.coco()["images"], fold, val_fraction, seed)["val"], [False])
    modes = [False, True] if adapt else [False]
    if held_out != "none":
        if held_out not in found:
            raise SystemExit(f"held-out source {held_out} is not attached; the fold cannot be tested")
        add("test", held_out, SourceStore(found[held_out]).coco()["images"], modes)
    for key in fold.test_only:
        if key in found:
            add("test_only", key, SourceStore(found[key]).coco()["images"], modes)
        else:
            skipped.append(f"test_only/{key}")
    return jobs, skipped


def assign(jobs: list[dict], shards: int) -> list[list[dict]]:
    """Longest-job-first assignment to the least loaded shard (Graham, 1969): deterministic,
    so every process computes the same split without talking to the others."""
    load, out = [0] * shards, [[] for _ in range(shards)]
    for j in sorted(jobs, key=lambda j: (-j["cost"], j["name"])):
        i = min(range(shards), key=lambda i: (load[i], i))
        out[i].append(j)
        load[i] += j["cost"]
    return out


def run(deim_root: Path, config: Path, checkpoint: Path, roots: list[Path], held_out: str, out_dir: Path,
        loso=None, val_fraction: float = 0.15, seed: int = 0, device: str = "cuda", adapt: bool = True,
        limit: int | None = None, shard: int = 0, shards: int = 1) -> dict:
    """Predict this shard's share of the fold's image sets.

    With ``shards`` > 1, one process per GPU runs with its own ``shard`` and writes
    ``PREDICT_LOG.shard<i>.json``; ``merge_logs`` joins them. ``limit`` keeps only the
    first images of each set; used by the pipeline probe, never for results.
    """
    jobs, skipped = jobs_for(roots, held_out, loso, val_fraction, seed, adapt)
    mine = assign(jobs, shards)[shard]
    found = find_sources(roots)
    fold = fold_for(held_out, loso)
    det = Detector(deim_root, config, checkpoint, device)
    log = {"held_out": held_out, "checkpoint": str(checkpoint), "limit": limit, "files": {}, "skipped": skipped,
           "shard": shard, "shards": shards}
    t0 = time.time()
    for j in mine:
        store = SourceStore(found[j["key"]])
        images = store.coco()["images"]
        if j["split"] == "val":
            images = split_images(images, fold, val_fraction, seed)["val"]
        if j["adapt"]:  # statistics from the whole set, also when a probe predicts only a few images
            log.setdefault("bn_tiles", {})[j["key"]] = det.adapt_batchnorm(_sample_for_bn(store, images))
        images = images[:limit] if limit else images
        n = _write(out_dir / j["name"], _rows(det, store, images))
        if j["adapt"]:
            det.reset_batchnorm()
        log["files"][j["name"]] = n
        print(f"{j['name']}: {n} images, {time.time() - t0:.0f} s", flush=True)
    log["seconds"] = round(time.time() - t0)
    name = "PREDICT_LOG.json" if shards == 1 else f"PREDICT_LOG.shard{shard}.json"
    (out_dir / name).write_text(json.dumps(log, indent=1))
    return log


def run_scaled(deim_root: Path, config: Path, checkpoint: Path, roots: list[Path], held_out: str, out_dir: Path,
               val_pred: Path, t_wbc: float, loso=None, device: str = "cuda", shard: int = 0, shards: int = 1) -> dict:
    """Change C (docs/PROTOCOL_V2.md section 7): calibrate each test source's scale and predict it again
    when the factor is not 1, into ``<split>_scaled/<key>.jsonl.gz``. Sources kept at factor 1 keep
    their original predictions; the log records every calibration."""
    from .scale import calibrate, reference

    jobs, skipped = jobs_for(roots, held_out, loso, adapt=False)
    jobs = [j for j in jobs if j["split"] != "val"]
    mine = assign(jobs, shards)[shard]
    found = find_sources(roots)
    ref = reference(val_pred, t_wbc)
    det = Detector(deim_root, config, checkpoint, device)
    log = {"held_out": held_out, "checkpoint": str(checkpoint), "reference": ref, "calibration": {}, "files": {},
           "skipped": skipped, "shard": shard, "shards": shards}
    t0 = time.time()
    for j in mine:
        store = SourceStore(found[j["key"]])
        images = store.coco()["images"]
        cal = calibrate(det, store, images, ref)
        log["calibration"][f"{j['split']}/{j['key']}"] = cal
        print(f"{j['split']}/{j['key']}: factor {cal['factor']:.4f} flagged {cal['flagged']}, {time.time() - t0:.0f} s", flush=True)
        if cal["factor"] != 1.0:
            f = cal["factor"]
            rows = ({**r, "scale": f} for r in _rows_scaled(det, store, images, f))
            log["files"][f"{j['split']}_scaled/{j['key']}.jsonl.gz"] = _write(out_dir / f"{j['split']}_scaled" / f"{j['key']}.jsonl.gz", rows)
    log["seconds"] = round(time.time() - t0)
    name = "SCALE_LOG.json" if shards == 1 else f"SCALE_LOG.shard{shard}.json"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / name).write_text(json.dumps(log, indent=1))
    return log


def _rows_scaled(det: Detector, store: SourceStore, images: list[dict], factor: float):
    for im in images:
        p = det.predict(store.load(im["file_name"]), scale=factor)
        yield {"image_id": im["id"], "file_name": im["file_name"],
               "boxes": [[round(float(v), 1) for v in b] for b in p["boxes"]],
               "scores": [round(float(s), 4) for s in p["scores"]], "labels": p["labels"].tolist()}


def merge_logs(out_dir: Path) -> dict:
    """Join the per-shard logs into PREDICT_LOG.json."""
    parts = [json.loads(p.read_text()) for p in sorted(out_dir.glob("PREDICT_LOG.shard*.json"))]
    if not parts:
        if (out_dir / "PREDICT_LOG.json").exists():  # a single process wrote the log itself
            return json.loads((out_dir / "PREDICT_LOG.json").read_text())
        raise SystemExit(f"no prediction logs in {out_dir}")
    log = {k: parts[0][k] for k in ("held_out", "checkpoint", "limit", "skipped")}
    log["files"] = {k: v for p in parts for k, v in p["files"].items()}
    log["bn_tiles"] = {k: v for p in parts for k, v in p.get("bn_tiles", {}).items()}
    log["seconds_per_shard"] = [p["seconds"] for p in parts]
    (out_dir / "PREDICT_LOG.json").write_text(json.dumps(log, indent=1))
    return log


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--deim", type=Path, required=True)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--roots", type=Path, nargs="+", required=True)
    ap.add_argument("--held-out", required=True)
    ap.add_argument("--loso", nargs="+")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--no-adapt", action="store_true")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--shards", type=int, default=1)
    ap.add_argument("--scale-calibrate", action="store_true", help="change C: calibrate and re-predict the test sources")
    ap.add_argument("--val-pred", type=Path, help="with --scale-calibrate: the fold's validation predictions")
    ap.add_argument("--wbc-threshold", type=float, help="with --scale-calibrate: the fold's white blood cell threshold")
    a = ap.parse_args(argv)
    if a.scale_calibrate:
        if a.val_pred is None or a.wbc_threshold is None:
            raise SystemExit("--scale-calibrate needs --val-pred and --wbc-threshold")
        run_scaled(a.deim, a.config, a.checkpoint, a.roots, a.held_out, a.out, a.val_pred, a.wbc_threshold, a.loso,
                   device=a.device, shard=a.shard, shards=a.shards)
        return
    run(a.deim, a.config, a.checkpoint, a.roots, a.held_out, a.out, a.loso, seed=a.seed, device=a.device,
        adapt=not a.no_adapt, limit=a.limit, shard=a.shard, shards=a.shards)


if __name__ == "__main__":
    main()
