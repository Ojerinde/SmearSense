"""Download, verify and unpack the public sources.

Design rules:

* Every file is downloaded from the publisher and checked against the publisher's
  MD5 or SHA-256 before it is used. A file that fails the check is deleted and the
  build stops; nothing is trained on unverified bytes.
* Downloads resume (HTTP Range) and retry with exponential backoff on 429 and 5xx,
  because Dataverse, Zenodo and Mendeley all throttle large transfers.
* Writes are atomic: data lands in ``<name>.part`` and is renamed only after the
  checksum passes, so an interrupted run never leaves a file that looks complete.
* Sources without a published checksum (NLM) get a SHA-256 recorded in
  ``checksums.lock.json`` on first download; every later build must match it.
* Archives are unpacked with path checks against zip-slip (CWE-22).

Run ``python -m smearsense.fetch --help`` for the command-line interface.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import platform
import shutil
import subprocess
import tarfile
import time
import zipfile
from pathlib import Path
from typing import Iterable, Optional

import requests

from . import sources as S

log = logging.getLogger("smearsense.fetch")
UA = {"User-Agent": "smearsense-data-builder/1.0 (research; python-requests)"}
CHUNK = 8 << 20
RETRY_STATUS = {429, 500, 502, 503, 504}

# Official 7-Zip console build for Linux (Igor Pavlov, 7-zip.org). Needed because the
# Lacuna archives are multi-volume RAR5, which Ubuntu's free unpackers cannot read.
SEVENZIP_URL = "https://www.7-zip.org/a/7z2301-linux-x64.tar.xz"
SEVENZIP_SHA256 = "23babcab045b78016e443f862363e4ab63c77d75bc715c0b3463f6134cbcf318"


class ChecksumError(RuntimeError):
    pass


# ---------------------------------------------------------------- hashing

def file_digest(path: Path, algo: str) -> str:
    h = hashlib.new(algo)
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(CHUNK), b""):
            h.update(block)
    return h.hexdigest()


def git_blob_sha1(path: Path) -> str:
    """Hash as git does for a blob: sha1(b"blob <size>\0" + content)."""
    h = hashlib.sha1(f"blob {path.stat().st_size}\0".encode())
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(CHUNK), b""):
            h.update(block)
    return h.hexdigest()


def hf_token() -> str:
    """Hugging Face token from HF_TOKEN, or from Kaggle Secrets when running on Kaggle."""
    tok = os.environ.get("HF_TOKEN")
    if tok:
        return tok
    try:
        from kaggle_secrets import UserSecretsClient  # available inside Kaggle notebooks only
        return UserSecretsClient().get_secret("HF_TOKEN")
    except Exception as e:  # noqa: BLE001
        raise RuntimeError("set HF_TOKEN (or add it as a Kaggle secret) after the dataset owner "
                           "grants access") from e


def verify(path: Path, rf: S.RemoteFile, lock: dict) -> None:
    """Raise ChecksumError unless ``path`` matches the publisher or lock checksum."""
    if rf.size is not None and path.stat().st_size != rf.size:
        raise ChecksumError(f"{rf.name}: size {path.stat().st_size} != published {rf.size}")
    if rf.md5:
        got = file_digest(path, "md5")
        if got != rf.md5:
            raise ChecksumError(f"{rf.name}: md5 {got} != published {rf.md5}")
        return
    if rf.sha256:
        got = file_digest(path, "sha256")
        if got != rf.sha256:
            raise ChecksumError(f"{rf.name}: sha256 {got} != published {rf.sha256}")
        return
    if rf.git_sha1:
        got = git_blob_sha1(path)
        if got != rf.git_sha1:
            raise ChecksumError(f"{rf.name}: git blob sha1 {got} != published {rf.git_sha1}")
        return
    got = file_digest(path, "sha256")
    pinned = lock.get(rf.url)
    if pinned is None:
        lock[rf.url] = got
        log.warning("%s: no published checksum; pinned sha256 %s", rf.name, got)
    elif pinned != got:
        raise ChecksumError(f"{rf.name}: sha256 {got} != pinned {pinned}; the publisher's file changed")


# ---------------------------------------------------------------- download

def _session() -> requests.Session:
    s = requests.Session()
    s.headers.update(UA)
    return s


def get_json(url: str, session: requests.Session, timeout: float = 180, tries: int = 6, headers: Optional[dict] = None):
    """GET a JSON listing, retrying timeouts, connection errors and HTTP 429/5xx with backoff."""
    for attempt in range(1, tries + 1):
        try:
            r = session.get(url, timeout=(30, timeout), headers=headers or {})
            if r.status_code in RETRY_STATUS:
                raise requests.HTTPError(f"HTTP {r.status_code}", response=r)
            r.raise_for_status()
            return r.json()
        except (requests.RequestException, ValueError) as e:
            status = getattr(getattr(e, "response", None), "status_code", None)
            if (status is not None and status not in RETRY_STATUS) or attempt == tries:
                raise
            wait = min(300, 10 * 2 ** (attempt - 1))
            log.warning("%s: %s; retry %d/%d in %ds", url, e, attempt, tries, wait)
            time.sleep(wait)


def download(rf: S.RemoteFile, dest_dir: Path, lock: dict, session: Optional[requests.Session] = None,
             max_tries: int = 8) -> Path:
    """Download one file into ``dest_dir`` and verify it. Idempotent."""
    session = session or _session()
    dest_dir.mkdir(parents=True, exist_ok=True)
    final = dest_dir / rf.name
    if final.exists():
        try:
            verify(final, rf, lock)
            log.info("ok (cached) %s", rf.name)
            return final
        except ChecksumError as e:
            log.warning("cached file failed verification, downloading again: %s", e)
            final.unlink()
    for fresh in range(1, 4):  # a failed check deletes the file and starts a fresh download
        try:
            return _download_once(rf, final, lock, session, max_tries)
        except ChecksumError as e:
            if fresh == 3:
                raise
            log.warning("%s; fresh download %d/2 in 30 s", e, fresh)
            time.sleep(30)
    raise AssertionError("unreachable")


def _download_once(rf: S.RemoteFile, final: Path, lock: dict, session: requests.Session, max_tries: int) -> Path:
    part = final.with_name(final.name + ".part")
    for attempt in range(1, max_tries + 1):
        have = part.stat().st_size if part.exists() else 0
        headers = {"Range": f"bytes={have}-"} if have else {}
        if rf.auth == "hf":
            headers["Authorization"] = f"Bearer {hf_token()}"
        try:
            with session.get(rf.url, headers=headers, stream=True, timeout=(30, 300), allow_redirects=True) as r:
                if r.status_code in RETRY_STATUS:
                    raise requests.HTTPError(f"HTTP {r.status_code}", response=r)
                if have and r.status_code == 200:  # server ignored Range: start again
                    have = 0
                    part.unlink(missing_ok=True)
                elif r.status_code == 416:  # already complete
                    break
                r.raise_for_status()
                ctype = r.headers.get("Content-Type", "")
                if "text/html" in ctype and not rf.name.endswith((".html", ".htm")):
                    raise requests.HTTPError(f"got an HTML page instead of {rf.name}", response=r)
                with open(part, "ab" if have else "wb") as f:
                    for block in r.iter_content(CHUNK):
                        f.write(block)
            break
        except (requests.RequestException, OSError) as e:
            status = getattr(getattr(e, "response", None), "status_code", None)
            if status is not None and status not in RETRY_STATUS and status != 200:
                raise
            if attempt == max_tries:
                raise
            wait = min(300, 10 * 2 ** (attempt - 1))
            log.warning("%s: %s; retry %d/%d in %ds", rf.name, e, attempt, max_tries, wait)
            time.sleep(wait)
    try:
        verify(part, rf, lock)
    except ChecksumError:
        part.unlink(missing_ok=True)
        raise
    part.replace(final)
    log.info("ok %s (%.1f MB)", rf.name, final.stat().st_size / 1e6)
    return final


# ---------------------------------------------------------------- dynamic file lists

def zenodo_files(record: int, suffixes: tuple[str, ...], session: Optional[requests.Session] = None) -> list[S.RemoteFile]:
    """List a Zenodo record's files with their published MD5."""
    session = session or _session()
    out = []
    for f in get_json(f"https://zenodo.org/api/records/{record}", session)["files"]:
        if f["key"].lower().endswith(suffixes):
            algo, _, value = f["checksum"].partition(":")
            if algo != "md5":
                raise ChecksumError(f"unexpected Zenodo checksum type {algo}")
            out.append(S.RemoteFile(f["key"], S.ZENODO.format(rec=record, key=f["key"]), f["size"], md5=value))
    return sorted(out, key=lambda x: x.name)


def hf_files(repo: str, prefixes: tuple[str, ...], session: Optional[requests.Session] = None) -> list[tuple[str, S.RemoteFile]]:
    """List a Hugging Face dataset's files under ``prefixes`` with their published hashes.

    LFS files carry a SHA-256 of the content; files stored in git carry git's blob SHA-1.
    """
    session = session or _session()
    headers = {"Authorization": f"Bearer {hf_token()}"}  # the dataset is gated
    entries, url = [], f"https://huggingface.co/api/datasets/{repo}/tree/main?recursive=true"
    while url:  # the tree listing is paginated; the next page is in the Link header
        for attempt in range(1, 7):
            try:
                r = session.get(url, timeout=(30, 180), headers=headers)
                if r.status_code in RETRY_STATUS:
                    raise requests.HTTPError(f"HTTP {r.status_code}", response=r)
                r.raise_for_status()
                break
            except requests.RequestException as e:
                status = getattr(getattr(e, "response", None), "status_code", None)
                if (status is not None and status not in RETRY_STATUS) or attempt == 6:
                    raise
                time.sleep(min(300, 10 * 2 ** (attempt - 1)))
        entries.extend(r.json())
        url = r.links.get("next", {}).get("url")
    out = []
    for x in entries:
        if x["type"] != "file" or not x["path"].startswith(prefixes):
            continue
        sub, _, name = x["path"].rpartition("/")
        url = f"https://huggingface.co/datasets/{repo}/resolve/main/{x['path']}"
        lfs = x.get("lfs")
        out.append((sub, S.RemoteFile(name, url, x.get("size"), sha256=lfs["oid"] if lfs else None,
                                      git_sha1=None if lfs else x["oid"], auth="hf")))
    if not out:
        raise RuntimeError(f"no files under {prefixes} in {repo}")
    return out


def mendeley_files(dataset: str = "6zpxnhjxzz", version: int = 1,
                   session: Optional[requests.Session] = None) -> list[tuple[str, S.RemoteFile]]:
    """List a Mendeley Data dataset's files with their published SHA-256.

    Returns (folder path, file) pairs so the folder structure can be rebuilt.
    """
    session = session or _session()
    base = f"https://data.mendeley.com/public-api/datasets/{dataset}"

    def get(url: str):
        for attempt in range(8):
            r = session.get(url, timeout=60)
            if r.status_code in RETRY_STATUS and attempt < 7:
                time.sleep(5 * (attempt + 1))
                continue
            r.raise_for_status()
            return r.json()

    folders = {f["id"]: f for f in get(f"{base}/folders/{version}?version={version}")}

    def path_of(fid: Optional[str]) -> str:
        parts = []
        while fid and fid in folders:
            parts.append(folders[fid]["name"])
            fid = folders[fid].get("parent_id")
        return "/".join(reversed(parts))

    out = []
    for fid in list(folders) + ["root"]:
        for f in get(f"{base}/files?folder_id={fid}&version={version}"):
            cd = f.get("content_details", {})
            rel = path_of(None if fid == "root" else fid)
            out.append((rel, S.RemoteFile(f["filename"], cd["download_url"], f.get("size") or cd.get("size"),
                                          sha256=cd.get("sha256_hash"))))
    return out


# ---------------------------------------------------------------- unpacking

def _safe_target(root: Path, member: str) -> Path:
    target = (root / member).resolve()
    if os.path.commonpath([str(root.resolve()), str(target)]) != str(root.resolve()):
        raise RuntimeError(f"archive member escapes the output folder: {member}")
    return target


def unzip(archive: Path, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as z:
        for m in z.infolist():
            _safe_target(out_dir, m.filename)
        z.extractall(out_dir)


def seven_zip(work_dir: Path) -> str:
    """Return a 7-Zip executable that reads RAR5, installing the official build if needed.

    On Linux only the official ``7zz`` is used: ``7z`` and ``7za`` there are often
    p7zip builds without the RAR codec ("Unsupported Method").
    """
    names = ("7zz",) if platform.system() == "Linux" else ("7zz", "7z", "7za")
    for name in names:
        exe = shutil.which(name)
        if exe:
            return exe
    win = Path(r"C:\Program Files\7-Zip\7z.exe")
    if win.exists():
        return str(win)
    if platform.system() != "Linux":
        raise RuntimeError("7-Zip not found; install it from https://www.7-zip.org/")
    rf = S.RemoteFile("7z-linux-x64.tar.xz", SEVENZIP_URL, sha256=SEVENZIP_SHA256)
    tarball = download(rf, work_dir, lock={})
    dest = work_dir / "7zip"
    dest.mkdir(exist_ok=True)
    with tarfile.open(tarball) as t:
        member = t.getmember("7zz")
        t.extract(member, dest)
    exe = dest / "7zz"
    exe.chmod(0o755)
    return str(exe)


def untar(archive: Path, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive) as t:
        members = t.getmembers()
        for m in members:
            _safe_target(out_dir, m.name)
            if m.issym() or m.islnk():
                raise RuntimeError(f"links are not allowed in archives: {m.name}")
        t.extractall(out_dir, members=members)


def unrar(first_part: Path, out_dir: Path, work_dir: Path) -> None:
    """Unpack a (multi-volume) RAR archive; 7-Zip follows the volume chain itself."""
    out_dir.mkdir(parents=True, exist_ok=True)
    exe = seven_zip(work_dir)
    cmd = [exe, "x", "-y", "-bd", f"-o{out_dir}", str(first_part)]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"7-Zip failed on {first_part.name}:\n{res.stdout[-2000:]}\n{res.stderr[-2000:]}")


# ---------------------------------------------------------------- per-source fetch

MISSING_OPTIONAL = ".missing_optional.json"


def load_lock(path: Path) -> dict:
    return json.loads(path.read_text()) if path.exists() else {}


def save_lock(lock: dict, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(lock, indent=1, sort_keys=True))
    tmp.replace(path)


def files_for(src: S.Source, session: requests.Session) -> list[tuple[str, S.RemoteFile]]:
    """All files of a source as (sub-folder, file) pairs, expanding dynamic listings."""
    pairs = [("", f) for f in src.files]
    if src.key == "colombia_ins":
        pairs += [("images", f) for f in zenodo_files(7484518, (".png",), session)]
    if src.key == "bowen_nigeria":
        pairs += mendeley_files(session=session)
    if src.key == "lacuna_uganda":
        pairs += hf_files("MakAIHealthLab/malaria-datasets", ("images/lacuna-thick/", "labels/lacuna-thick/"), session)
    return pairs


def fetch_source(key: str, raw_root: Path, lock_path: Path, allow_noncommercial: bool = False) -> Path:
    src = S.get(key)
    if not src.commercial_use and src.role == "test" and not allow_noncommercial:
        raise PermissionError(f"{key} is licensed {src.licence}; pass --allow-noncommercial for research testing")
    lock = load_lock(lock_path)
    session = _session()
    dest = raw_root / key
    missing = []
    try:
        for sub, rf in files_for(src, session):
            try:
                download(rf, dest / sub if sub else dest, lock, session)
            except (requests.RequestException, ChecksumError) as e:
                if not rf.optional:
                    raise
                log.warning("optional file %s not fetched: %s", rf.name, e)
                missing.append({"name": rf.name, "url": rf.url, "error": str(e)})
    finally:
        save_lock(lock, lock_path)
    (dest / MISSING_OPTIONAL).write_text(json.dumps(missing, indent=1))
    return dest


def unpack_source(key: str, raw_dir: Path, out_dir: Path, work_dir: Path) -> Path:
    """Unpack every archive of a source into ``out_dir`` (idempotent via a marker file)."""
    marker = out_dir / ".unpacked"
    if marker.exists():
        return out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    for p in sorted(x for x in raw_dir.rglob("*") if x.is_file()):
        name = p.name.lower()
        rel = p.parent.relative_to(raw_dir)
        if name.endswith(".zip"):
            unzip(p, out_dir / rel)
        elif name.endswith((".tar.xz", ".tar.gz", ".tgz", ".tar")):
            untar(p, out_dir / rel / name.split(".tar")[0])
        elif name.endswith(".rar") and (".part" not in name or ".part1.rar" in name):
            unrar(p, out_dir, work_dir)
    marker.write_text(time.strftime("%Y-%m-%dT%H:%M:%S"))
    return out_dir


def main(argv: Optional[Iterable[str]] = None) -> None:
    ap = argparse.ArgumentParser(description="Download and verify SmearSense public sources")
    ap.add_argument("sources", nargs="*", help="registry keys; default: all LOSO and test sources")
    ap.add_argument("--raw", type=Path, default=Path("data/raw"))
    ap.add_argument("--lock", type=Path, default=Path("data/checksums.lock.json"))
    ap.add_argument("--allow-noncommercial", action="store_true")
    ap.add_argument("--list", action="store_true", help="print the registry and exit")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if a.list:
        for k, s in S.SOURCES.items():
            print(f"{k:16s} {s.role:5s} {s.labels:6s} {s.licence[:40]:40s} {s.country}")
        return
    keys = a.sources or S.loso_keys() + S.test_keys(a.allow_noncommercial)
    for k in keys:
        fetch_source(k, a.raw, a.lock, a.allow_noncommercial)


if __name__ == "__main__":
    main()
