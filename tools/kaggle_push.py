"""Publish the code to Kaggle and start the data-building and training notebooks.

    python tools/kaggle_push.py code   --user <name>
    python tools/kaggle_push.py deps   --user <name> --deim <DEIM repo> --ckpt <COCO checkpoint>
    python tools/kaggle_push.py build  --user <name> shaka_tanzania colombia_ins ...
    python tools/kaggle_push.py upload --user <name> bowen_nigeria
    python tools/kaggle_push.py train  --user <name> --held-out colombia_ins --loso a b c d [--recipe v2]
    python tools/kaggle_push.py scale  --user <name> smearsense-train-fold-x --held-out x --loso a b c d
    python tools/kaggle_push.py status --user <name>
    python tools/kaggle_push.py resume-data --user <name> --run fold-x --from <folder with last.pth>
    python tools/kaggle_push.py score  --user <name> smearsense-train-fold-a ... [--rule v2 --tag v1rule-v2]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STAGE = ROOT / "build" / "kaggle"
sys.path.insert(0, str(ROOT))
from smearsense import sources as S  # noqa: E402


def _fresh_token(exe: str) -> None:
    """With an OAuth sign-in (``kaggle auth login``), the CLI's own token refresh can fail
    while ``kaggle auth print-access-token`` still works, so pass a fresh token explicitly."""
    import os
    if os.environ.get("KAGGLE_API_TOKEN"):
        return
    res = subprocess.run([exe, "auth", "print-access-token"], capture_output=True, text=True)
    token = res.stdout.strip()
    if res.returncode == 0 and token and " " not in token:
        os.environ["KAGGLE_API_TOKEN"] = token


def kaggle(*args: str) -> str:
    exe = shutil.which("kaggle")
    if exe is None:
        raise SystemExit("Kaggle CLI not found: pip install kaggle")
    _fresh_token(exe)
    res = subprocess.run([exe, *args], capture_output=True, text=True)
    # the CLI exits 0 on some refusals, such as "Kernel push error: Maximum batch GPU session count"
    if res.returncode != 0 or "push error" in res.stdout.lower():
        raise SystemExit(f"kaggle {' '.join(args)} failed:\n{res.stdout}\n{res.stderr}")
    return res.stdout


# Publishers that refuse downloads from Kaggle: their local builds are uploaded as datasets instead.
UPLOADED = {"bowen_nigeria"}


def slug(key: str) -> str:
    return "smearsense-data-" + key.replace("_", "-")


def upload_slug(key: str) -> str:
    """Kaggle titles are shared by notebooks and datasets, so uploads need a name of their own."""
    return "smearsense-upload-" + key.replace("_", "-")


def data_sources(user: str, keys: list[str]) -> dict[str, list[str]]:
    """Kernel and dataset references that attach the built sources ``keys``."""
    return {"kernel_sources": [f"{user}/{slug(k)}" for k in keys if k not in UPLOADED],
            "dataset_sources": [f"{user}/{upload_slug(k)}" for k in keys if k in UPLOADED]}


def push_upload(user: str, key: str, message: str) -> None:
    """Upload the local build of ``key``; its images folder is zipped by the client and unpacked by Kaggle."""
    d = STAGE / upload_slug(key)
    if d.exists():
        shutil.rmtree(d)
    shutil.copytree(ROOT / "data" / "built" / key, d)
    meta = {"title": upload_slug(key), "id": f"{user}/{upload_slug(key)}", "licenses": [{"name": "CC-BY-4.0"}]}
    (d / "dataset-metadata.json").write_text(json.dumps(meta, indent=1))
    _version_or_create(d, meta["id"], message)


def push_code(user: str, message: str) -> None:
    d = STAGE / "code"
    if d.exists():
        shutil.rmtree(d)
    shutil.copytree(ROOT / "smearsense", d / "smearsense",
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    meta = {"title": "SmearSense code", "id": f"{user}/smearsense-code", "licenses": [{"name": "other"}]}
    (d / "dataset-metadata.json").write_text(json.dumps(meta, indent=1))
    _version_or_create(d, meta["id"], message)


def _version_or_create(d: Path, ident: str, message: str) -> None:
    exists = subprocess.run([shutil.which("kaggle") or "kaggle", "datasets", "status", ident],
                            capture_output=True, text=True).returncode == 0
    if exists:
        print(kaggle("datasets", "version", "-p", str(d), "-m", message, "--dir-mode", "zip"))
    else:
        print(kaggle("datasets", "create", "-p", str(d), "--dir-mode", "zip"))


DEIM_URL = "https://github.com/ShihuaHuang95/DEIM"
CKPT_URL = "https://drive.google.com/file/d/1tB8gVJNrfb6dhFvoHJECKOF5VpkthhfC"  # DEIM README, DEIM-D-FINE S, COCO


def push_deps(user: str, deim: Path, ckpt: Path, message: str) -> None:
    deim, ckpt = Path(deim).resolve(), Path(ckpt).resolve()
    commit = subprocess.run(["git", "-C", str(deim), "rev-parse", "HEAD"],
                            capture_output=True, text=True, check=True).stdout.strip()
    dirty = subprocess.run(["git", "-C", str(deim), "status", "--porcelain"],
                           capture_output=True, text=True, check=True).stdout.strip()
    if dirty:
        raise SystemExit(f"DEIM working tree has local changes; it must stay at a clean commit:\n{dirty}")
    d = STAGE / "deps"
    if d.exists():
        shutil.rmtree(d)
    (d / "DEIM").mkdir(parents=True)
    archive = d / "deim.tar"
    subprocess.run(["git", "-C", str(deim), "archive", "--format=tar", "-o", str(archive), commit], check=True)
    import tarfile
    with tarfile.open(archive) as t:
        t.extractall(d / "DEIM", filter="data")
    archive.unlink()
    shutil.copy2(ckpt, d / ckpt.name)
    digest = hashlib.sha256(ckpt.read_bytes()).hexdigest()
    manifest = {"deim": {"url": DEIM_URL, "commit": commit, "licence": "Apache-2.0"},
                "checkpoint": {"file": ckpt.name, "url": CKPT_URL, "sha256": digest,
                               "model": "DEIM-D-FINE-S trained on COCO (DEIM README model zoo)"}}
    (d / "MANIFEST.json").write_text(json.dumps(manifest, indent=1))
    meta = {"title": "SmearSense deps", "id": f"{user}/smearsense-deps", "licenses": [{"name": "apache-2.0"}]}
    (d / "dataset-metadata.json").write_text(json.dumps(meta, indent=1))
    _version_or_create(d, meta["id"], message)


def push_train(user: str, held_out: str, loso: list[str], samples: int, epochs: int | None, run: str | None,
               test_only: list[str], resume_from: str | None = None, resume_dataset: bool = False,
               recipe: str = "v1") -> None:
    """``resume_from`` names an earlier training notebook of the same run, whose output is
    attached; with ``resume_dataset`` the checkpoints come instead from the dataset that
    ``resume-data`` uploaded (Kaggle does not attach the output of a failed notebook).
    Training continues from last.pth in a new notebook ``<slug>-resume``."""
    for k in loso:
        S.get(k)
    if held_out != "none" and held_out not in loso:
        raise SystemExit(f"{held_out} is not in the leave-one-source-out list {loso}")
    run = run or f"fold-{held_out.replace('_', '-')}" + ("" if recipe == "v1" else f"-{recipe}")
    resuming = bool(resume_from or resume_dataset)
    slug_ = "smearsense-train-" + run + ("-resume" if resuming else "")
    d = STAGE / slug_
    d.mkdir(parents=True, exist_ok=True)
    script = (ROOT / "kaggle" / "train_fold.py").read_text()
    for k, v in {"__HELD_OUT__": held_out, "__LOSO__": repr(list(loso)), "__SAMPLES__": str(int(samples)),
                 "__EPOCHS__": repr(epochs), "__RUN__": run,
                 "__RESUME__": repr(run if resuming else None), "__RECIPE__": recipe}.items():
        script = script.replace(k, v)
    (d / "train_fold.py").write_text(script)
    data = data_sources(user, [*loso, *test_only])
    meta = {
        "id": f"{user}/{slug_}", "title": slug_, "code_file": "train_fold.py",
        "language": "python", "kernel_type": "script", "is_private": "true",
        "enable_gpu": "true", "enable_internet": "true", "machine_shape": "NvidiaTeslaT4",
        "dataset_sources": [f"{user}/smearsense-code", f"{user}/smearsense-deps"]
        + ([f"{user}/{resume_slug(run)}"] if resume_dataset else []) + data["dataset_sources"],
        "competition_sources": [],
        # held-out and test-only builds are attached for prediction after training (see train_fold.py)
        "kernel_sources": data["kernel_sources"] + ([f"{user}/{resume_from}"] if resume_from else []),
        "model_sources": [],
    }
    (d / "kernel-metadata.json").write_text(json.dumps(meta, indent=1))
    print(kaggle("kernels", "push", "-p", str(d)))


def resume_slug(run: str) -> str:
    return "smearsense-resume-" + run


def push_resume_data(user: str, run: str, folder: Path, message: str) -> None:
    """Upload a run's last.pth, best checkpoints and log.txt so a new notebook can continue it."""
    folder = Path(folder)
    if not (folder / "last.pth").exists():
        raise SystemExit(f"{folder} has no last.pth")
    d = STAGE / resume_slug(run)
    if d.exists():
        shutil.rmtree(d)
    (d / run).mkdir(parents=True)
    for name in ("last.pth", "best_stg1.pth", "best_stg2.pth", "log.txt"):
        if (folder / name).exists():
            shutil.copy2(folder / name, d / run / name)
    meta = {"title": resume_slug(run), "id": f"{user}/{resume_slug(run)}", "licenses": [{"name": "other"}]}
    (d / "dataset-metadata.json").write_text(json.dumps(meta, indent=1))
    _version_or_create(d, meta["id"], message)


def run_of(notebook: str) -> str:
    """Run folder written by a training notebook: smearsense-train-<run>[-resume]."""
    run = notebook.split("/")[-1].removeprefix("smearsense-train-")
    return run.removesuffix("-resume")


def push_score(user: str, notebooks: list[str], sources: list[str], rule: str = "v1", tag: str = "",
               scaled: bool = False) -> None:
    """CPU notebook that scores finished folds; it attaches their outputs and the builds
    (for the labels), so the scores come from the same environment for every fold."""
    if not notebooks:
        raise SystemExit("name the training notebooks to score")
    for k in sources:
        S.get(k)
    slug_ = "smearsense-score" + (f"-{tag}" if tag else "")
    d = STAGE / slug_
    d.mkdir(parents=True, exist_ok=True)
    runs = [run_of(n) for n in notebooks]
    script = (
        ROOT /
        "kaggle" /
        "score_folds.py").read_text().replace(
        "__RUNS__",
        repr(runs)).replace(
            "__RULE__",
            rule).replace(
                "__SCALED__",
        repr(scaled))
    (d / "score_folds.py").write_text(script)
    data = data_sources(user, sources)
    meta = {
        "id": f"{user}/{slug_}", "title": slug_, "code_file": "score_folds.py",
        "language": "python", "kernel_type": "script", "is_private": "true",
        "enable_gpu": "false", "enable_internet": "true",
        "dataset_sources": [f"{user}/smearsense-code"] + data["dataset_sources"], "competition_sources": [],
        "kernel_sources": data["kernel_sources"] + [f"{user}/{n.split('/')[-1]}" for n in notebooks]
        + ([f"{user}/smearsense-scale-{r}" for r in runs] if scaled else []),
        "model_sources": [],
    }
    (d / "kernel-metadata.json").write_text(json.dumps(meta, indent=1))
    print(kaggle("kernels", "push", "-p", str(d)))


def push_scale(user: str, notebook: str, held_out: str, loso: list[str], test_only: list[str]) -> None:
    """CPU notebook for change C on one finished fold: <user>/smearsense-scale-<run>."""
    run = run_of(notebook)
    slug_ = "smearsense-scale-" + run
    d = STAGE / slug_
    d.mkdir(parents=True, exist_ok=True)
    script = (ROOT / "kaggle" / "scale_fold.py").read_text()
    for k, v in {"__RUN__": run, "__HELD_OUT__": held_out, "__LOSO__": repr(list(loso))}.items():
        script = script.replace(k, v)
    (d / "scale_fold.py").write_text(script)
    data = data_sources(user, [*loso, *test_only])
    meta = {"id": f"{user}/{slug_}", "title": slug_, "code_file": "scale_fold.py", "language": "python",
            "kernel_type": "script", "is_private": "true", "enable_gpu": "false", "enable_internet": "true",
            "dataset_sources": [f"{user}/smearsense-code", f"{user}/smearsense-deps"] + data["dataset_sources"],
            "competition_sources": [], "kernel_sources": data["kernel_sources"] + [f"{user}/{notebook}"],
            "model_sources": []}
    (d / "kernel-metadata.json").write_text(json.dumps(meta, indent=1))
    print(kaggle("kernels", "push", "-p", str(d)))


def push_build(user: str, key: str) -> None:
    S.get(key)  # fail early on a wrong key
    d = STAGE / slug(key)
    d.mkdir(parents=True, exist_ok=True)
    script = (ROOT / "kaggle" / "build_source.py").read_text().replace("__SOURCE__", key)
    (d / "build_source.py").write_text(script)
    meta = {
        "id": f"{user}/{slug(key)}", "title": slug(key), "code_file": "build_source.py",
        "language": "python", "kernel_type": "script", "is_private": "true",
        "enable_gpu": "false", "enable_internet": "true",
        "dataset_sources": [f"{user}/smearsense-code"], "competition_sources": [],
        "kernel_sources": [], "model_sources": [],
    }
    (d / "kernel-metadata.json").write_text(json.dumps(meta, indent=1))
    print(kaggle("kernels", "push", "-p", str(d)))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["code", "deps", "build", "upload", "train", "status", "resume-data", "score",
                                       "scale"])
    ap.add_argument("sources", nargs="*")
    ap.add_argument("--user", required=True)
    ap.add_argument("-m", "--message", default="update")
    ap.add_argument("--deim", type=Path)
    ap.add_argument("--ckpt", type=Path)
    ap.add_argument("--held-out")
    ap.add_argument("--loso", nargs="+")
    ap.add_argument("--samples", type=int, default=2000)  # measured: about 4.5 h for 58 epochs on two T4
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--run")
    ap.add_argument("--test-only", nargs="*", default=["nmaist_tanzania"])
    ap.add_argument("--resume-from", help="earlier training notebook slug to continue, e.g. smearsense-train-fold-x")
    ap.add_argument("--resume-dataset", action="store_true", help="continue from the dataset made by resume-data")
    ap.add_argument("--recipe", choices=["v1", "v2"], default="v1")
    ap.add_argument("--rule", choices=["v1", "v2"], default="v1", help="score: slide decision rule")
    ap.add_argument("--tag", default="", help="score: notebook name suffix, smearsense-score-<tag>")
    ap.add_argument("--scaled", action="store_true", help="score: use change C predictions from smearsense-scale-<run>")
    ap.add_argument("--from", dest="src", type=Path, help="resume-data: folder holding last.pth")
    a = ap.parse_intermixed_args()
    if shutil.which("kaggle"):
        _fresh_token(shutil.which("kaggle"))
    if a.action == "code":
        push_code(a.user, a.message)
    elif a.action == "deps":
        push_deps(a.user, a.deim, a.ckpt, a.message)
    elif a.action == "train":
        push_train(a.user, a.held_out, a.loso, a.samples, a.epochs, a.run, a.test_only, a.resume_from,
                   a.resume_dataset, a.recipe)
    elif a.action == "resume-data":
        push_resume_data(a.user, a.run, a.src, a.message)
    elif a.action == "score":
        push_score(a.user, a.sources, (a.loso or S.loso_keys()) + a.test_only, a.rule, a.tag, a.scaled)
    elif a.action == "scale":
        for n in a.sources:
            push_scale(a.user, n, a.held_out, a.loso or S.loso_keys(), a.test_only)
    elif a.action == "upload":
        for k in a.sources:
            push_upload(a.user, k, a.message)
    elif a.action == "build":
        for k in a.sources or S.loso_keys() + S.test_keys():
            push_build(a.user, k)
    else:
        for k in a.sources or S.loso_keys() + S.test_keys():
            print(k, kaggle("kernels", "status", f"{a.user}/{slug(k)}").strip())


if __name__ == "__main__":
    main()
