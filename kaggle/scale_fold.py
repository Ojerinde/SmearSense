"""Kaggle script: change C (docs/PROTOCOL_V2.md section 7) for one finished fold, on CPU.

Pushed by tools/kaggle_push.py (action ``scale``). Inputs: the code and deps datasets,
the build notebooks, and the fold's training notebook, whose output holds the checkpoint
and the validation predictions. The scale of every test source is calibrated from
unlabelled images; sources whose factor is not 1 are predicted again.

Output in /kaggle/working/<run>: SCALE_LOG.json (reference, probe and factor per source)
and <split>_scaled/<source>.jsonl.gz.
"""
import glob
import json
import os
import subprocess
import sys
from pathlib import Path

RUN = "__RUN__"
HELD_OUT = "__HELD_OUT__"
LOSO = __LOSO__


def find(pattern: str) -> Path:
    hits = sorted(glob.glob(f"/kaggle/input/**/{pattern}", recursive=True))
    if not hits:
        raise SystemExit(f"input not found: {pattern}")
    return Path(hits[0])


def locate_package() -> Path:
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
    raise SystemExit("smearsense code dataset not attached")


code_root = locate_package()
deim_root = find("DEIM/train.py").parent
sys.path.insert(0, str(code_root))
for mod, pkg in (("faster_coco_eval", "faster-coco-eval"), ("calflops", "calflops")):
    try:
        __import__(mod)
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pkg])

run_dir = find(f"{RUN}/RUN_INFO.json").parent
info = json.loads((run_dir / "RUN_INFO.json").read_text())
ckpt = run_dir / "best_stg2.pth" if (run_dir / "best_stg2.pth").exists() else run_dir / "best_stg1.pth"
pred = run_dir / "predictions"
from smearsense.score import validation_thresholds  # noqa: E402
from smearsense.train_config import write_config  # noqa: E402

th = validation_thresholds(pred, [Path("/kaggle/input")])
work = Path("/kaggle/working") / RUN
cfg = write_config(work / "config.yml", deim_root=deim_root, held_out=HELD_OUT, roots=["/kaggle/input"],
                   output_dir=str(work / "unused"), loso=LOSO, recipe=info.get("recipe", "v1"))
import torch  # noqa: E402
torch.set_num_threads(os.cpu_count() or 4)
env = dict(os.environ, PYTHONPATH=str(code_root))
code = subprocess.call([sys.executable, "-m", "smearsense.evaluate", "--deim", str(deim_root), "--config", str(cfg),
                        "--checkpoint", str(ckpt), "--roots", "/kaggle/input", "--held-out", HELD_OUT, "--loso", *LOSO,
                        "--out", str(work), "--device", "cpu", "--scale-calibrate", "--val-pred", str(pred / "val"),
                        "--wbc-threshold", str(th["wbc"])], cwd=str(code_root), env=env)
(work / "SCALE_RUN.json").write_text(json.dumps({"run": RUN, "checkpoint": ckpt.name, "thresholds": th, "exit_code": code}, indent=1))
if code:
    raise SystemExit(f"scale calibration exited with {code}")
