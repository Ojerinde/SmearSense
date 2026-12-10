"""Kaggle script: train DEIM-D-FINE-S for one leave-one-source-out fold.

Pushed by tools/kaggle_push.py, which fills the settings below. Inputs:

* dataset <user>/smearsense-code: the smearsense package;
* dataset <user>/smearsense-deps: DEIM at a fixed commit and its COCO checkpoint,
  with MANIFEST.json giving their origin and SHA-256;
* the build notebooks <user>/smearsense-data-<source>, one per source.

Output in /kaggle/working/<run>: DEIM's checkpoints (best_stg1.pth, best_stg2.pth,
last.pth), its log.txt, the config, RUN_INFO.json with versions and hashes, and, for a
full run, predictions/ written by smearsense.evaluate with the checkpoint DEIM chose
on the validation tiles. Internet is used only to install DEIM's two missing pip
packages.

The held-out source and the test-only sources are attached so that the same session
can predict on them after training. Training never opens them: SmearCrops and
SmearTiles load only the training sources of the fold.
"""
import glob
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

HELD_OUT = "__HELD_OUT__"     # a source key, or "none" for the final model
LOSO = __LOSO__               # sources in the leave-one-source-out set of this run
SAMPLES = __SAMPLES__         # training windows per epoch
EPOCHS = __EPOCHS__           # None keeps the config's 58; a number shortens a probe run
RUN = "__RUN__"
RECIPE = "__RECIPE__"         # v1, or v2 (docs/PROTOCOL_V2.md)
RESUME_FROM = __RESUME__      # None, or the run folder of an attached earlier notebook to continue
SEED = 0

WORK = Path("/kaggle/working") / RUN
WORK.mkdir(parents=True, exist_ok=True)
t0 = time.time()


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def find_one(pattern: str, zip_name: str | None = None) -> Path:
    """Locate an input file; unpack its archive to /tmp first if Kaggle kept a zip."""
    hits = glob.glob(f"/kaggle/input/**/{pattern}", recursive=True)
    if not hits and zip_name:
        for z in glob.glob(f"/kaggle/input/**/{zip_name}", recursive=True):
            dest = Path("/tmp/unzipped") / Path(z).stem
            with zipfile.ZipFile(z) as f:
                f.extractall(dest)
            hits = glob.glob(f"{dest}/**/{pattern}", recursive=True)
    if not hits:
        raise SystemExit(f"input not found: {pattern}")
    return Path(sorted(hits)[0])


def locate_package() -> Path:
    """Return a folder holding the ``smearsense`` package from the code dataset.

    Kaggle may unpack the uploaded package with or without its top folder, so the
    package is recognised by its files; if its folder has another name it is copied
    to /tmp/code/smearsense so that ``import smearsense`` works.
    """
    import glob as _g
    import shutil as _sh
    from pathlib import Path as _P
    for hit in sorted(_g.glob("/kaggle/input/**/sources.py", recursive=True)):
        pkg = _P(hit).parent
        if (pkg / "build.py").exists() and (pkg / "fetch.py").exists():
            if pkg.name == "smearsense":
                return pkg.parent
            dest = _P("/tmp/code/smearsense")
            if not dest.exists():
                _sh.copytree(pkg, dest)
            return dest.parent
    raise SystemExit("smearsense code dataset not attached: add it under dataset_sources")


# 1. Code and dependencies
code_root = locate_package()
deim_root = find_one("DEIM/train.py", "DEIM.zip").parent
manifest_path = find_one("MANIFEST.json")
manifest = json.loads(manifest_path.read_text())
ckpt = manifest_path.parent / manifest["checkpoint"]["file"]
if sha256(ckpt) != manifest["checkpoint"]["sha256"]:
    raise SystemExit("COCO checkpoint does not match its SHA-256 in MANIFEST.json")
sys.path.insert(0, str(code_root))

for mod, pkg in (("faster_coco_eval", "faster-coco-eval"), ("calflops", "calflops")):
    try:
        __import__(mod)
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pkg])

import torch  # noqa: E402

from smearsense.train_config import write_config  # noqa: E402

# 2. Config. Batch 8 per T4: DEIM-S trains with 8 per GPU in its own setup.
ngpu = max(1, torch.cuda.device_count())
total_batch = 8 * ngpu
cfg_path = write_config(WORK / "config.yml", deim_root=deim_root, held_out=HELD_OUT, roots=["/kaggle/input"],
                        output_dir=str(WORK), samples_per_epoch=SAMPLES, total_batch=total_batch,
                        workers=max(1, (os.cpu_count() or 2) // ngpu), seed=SEED, loso=LOSO, recipe=RECIPE)

# 3. Train with DEIM's own engine, resuming if this run already has a last.pth.
env = dict(os.environ, PYTHONPATH=str(code_root) + os.pathsep + os.environ.get("PYTHONPATH", ""))
launcher = [sys.executable, "-m", "torch.distributed.run", f"--nproc_per_node={ngpu}", "-m"] if ngpu > 1 else [sys.executable, "-m"]
args = launcher + ["smearsense.train_deim", "--deim", str(deim_root), "-c", str(cfg_path), "--seed", str(SEED), "--use-amp"]
resume = sorted(glob.glob(f"/kaggle/input/**/{RESUME_FROM or RUN}/last.pth", recursive=True))
if RESUME_FROM and not resume:  # Kaggle may unpack an uploaded folder without its name
    resume = sorted(h for h in glob.glob("/kaggle/input/**/last.pth", recursive=True) if RESUME_FROM in h)
if RESUME_FROM and not resume:
    raise SystemExit(f"asked to resume {RESUME_FROM} but no attached input holds {RESUME_FROM}/last.pth")
if resume:  # DEIM reloads best_stg1.pth from its output folder when stage 2 starts
    for name in ("best_stg1.pth", "best_stg2.pth", "log.txt"):
        prev = Path(resume[0]).parent / name
        if prev.exists():
            shutil.copy2(prev, WORK / name)
args += ["-r", resume[0]] if resume else ["-t", str(ckpt)]
if EPOCHS is not None:
    args += ["-u", f"epoches={EPOCHS}"]
print("running:", " ".join(args), flush=True)
with open(WORK / "train_stdout.txt", "w") as log:
    proc = subprocess.Popen(args, cwd=str(code_root), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in proc.stdout:
        sys.stdout.write(line)
        log.write(line)
    code = proc.wait()

# 4. Keep what evaluation and resuming need; drop the periodic checkpoints.
for p in WORK.glob("checkpoint*.pth"):
    p.unlink()
info = {
    "run": RUN, "recipe": RECIPE, "held_out": HELD_OUT, "loso": LOSO, "samples_per_epoch": SAMPLES, "epochs_override": EPOCHS,
    "total_batch": total_batch, "gpus": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
    "exit_code": code, "seconds": round(time.time() - t0), "resumed_from": resume[0] if resume else None,
    "deim": manifest["deim"], "checkpoint": manifest["checkpoint"],
    "versions": {"python": sys.version.split()[0], "torch": torch.__version__,
                 "torchvision": __import__("torchvision").__version__, "platform": platform.platform()},
    "outputs": {p.name: sha256(p) for p in sorted(WORK.glob("*.pth"))},
}
(WORK / "RUN_INFO.json").write_text(json.dumps(info, indent=1))
print(json.dumps(info, indent=1))
if code != 0:
    raise SystemExit(f"training exited with {code}")

# 5. Predict with the checkpoint DEIM selected on the validation tiles (stage 2 if it ran).
#    A shortened probe run predicts on 3 images per set, only to test the pipeline.
#    One process per GPU, each taking a share of the image sets (smearsense.evaluate.assign).
from smearsense.evaluate import merge_logs  # noqa: E402

best = WORK / "best_stg2.pth" if (WORK / "best_stg2.pth").exists() else WORK / "best_stg1.pth"
if best.exists():
    pred_dir = WORK / "predictions"
    base = [sys.executable, "-m", "smearsense.evaluate", "--deim", str(deim_root), "--config", str(cfg_path),
            "--checkpoint", str(best), "--roots", "/kaggle/input", "--held-out", HELD_OUT, "--out", str(pred_dir),
            "--seed", str(SEED), "--shards", str(ngpu), "--loso", *LOSO]
    if EPOCHS is not None:
        base += ["--limit", "3"]
    if RECIPE == "v2":  # v2 predicts without batch-norm re-estimation (docs/PROTOCOL_V2.md)
        base += ["--no-adapt"]
    procs = [subprocess.Popen(base + ["--shard", str(i), "--device", f"cuda:{i}"], cwd=str(code_root), env=env)
             for i in range(ngpu)]
    codes = [p.wait() for p in procs]
    if any(codes):
        raise SystemExit(f"prediction failed: exit codes {codes}")
    log = merge_logs(pred_dir)
    info["predictions"] = {"checkpoint": best.name, **log}
    info["seconds"] = round(time.time() - t0)
    (WORK / "RUN_INFO.json").write_text(json.dumps(info, indent=1))
elif EPOCHS is None:
    raise SystemExit("training finished without best_stg1.pth or best_stg2.pth")
