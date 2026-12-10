"""Kaggle script: score the predictions of finished fold notebooks.

Pushed by tools/kaggle_push.py as a CPU notebook (no GPU quota). Inputs are the code
dataset, the build notebooks (for the labels) and the training notebooks whose output
holds <run>/predictions. Scoring needs no images, but the densest sources need more
memory than a laptop has: the Ghana set alone holds 360,883 labelled parasites.

Output: /kaggle/working/scores/<run>.json (rule v1) or <run>.<rule>.json, one per fold, written by smearsense.score
with the thresholds fitted on each fold's validation predictions only.
"""
import glob
import json
import subprocess
import sys
from pathlib import Path

RUNS = __RUNS__  # fold run names, e.g. ["fold-shaka-tanzania", ...]
RULE = "__RULE__"  # slide decision: v1, or v2 (docs/PROTOCOL_V2.md)
SCALED = __SCALED__  # change C: use the scale notebooks' <split>_scaled predictions where a source was rescaled


def locate_package() -> Path:
    """Return a folder holding the ``smearsense`` package from the code dataset."""
    import shutil
    for hit in sorted(glob.glob("/kaggle/input/**/sources.py", recursive=True)):
        pkg = Path(hit).parent
        if (pkg / "build.py").exists() and (pkg / "fetch.py").exists():
            if pkg.name == "smearsense":
                return pkg.parent
            dest = Path("/tmp/code/smearsense")
            if not dest.exists():
                shutil.copytree(pkg, dest)
            return dest.parent
    raise SystemExit("smearsense code dataset not attached: add it under dataset_sources")


code_root = locate_package()
try:
    import faster_coco_eval  # noqa: F401
except ImportError:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "faster-coco-eval"])

out = Path("/kaggle/working/scores")
out.mkdir(parents=True, exist_ok=True)
failed = []
for run in RUNS:
    hits = sorted(glob.glob(f"/kaggle/input/**/{run}/predictions/PREDICT_LOG.json", recursive=True))
    if not hits:
        failed.append(run)
        print(f"{run}: no predictions attached", flush=True)
        continue
    pred = Path(hits[0]).parent
    name = run + ("" if RULE == "v1" else f".{RULE}") + (".scaled" if SCALED else "") + ".json"
    extra = []
    if SCALED:
        logs = sorted(glob.glob(f"/kaggle/input/**/{run}/SCALE_LOG.json", recursive=True))
        if not logs:
            failed.append(run)
            print(f"{run}: no scale calibration attached", flush=True)
            continue
        extra = ["--scaled", str(Path(logs[0]).parent)]
    code = subprocess.call([sys.executable, "-m", "smearsense.score", "--pred", str(pred), "--rule", RULE,
                            "--roots", "/kaggle/input", "--out", str(out / name), *extra], cwd=str(code_root))
    if code:
        failed.append(run)
    print(json.dumps({"run": run, "predictions": str(pred), "exit_code": code}), flush=True)
if failed:
    raise SystemExit(f"scoring failed for {failed}")
