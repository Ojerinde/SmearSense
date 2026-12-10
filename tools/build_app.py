"""Assemble the SmearSense website and phone app into one static folder.

    python tools/build_app.py --onnx build/app_model/smearsense.onnx \
        --constants build/scores/fold-x.json --version <label> --recipe v2 \
        --trained-on colombia_ins lacuna_ghana nlm_bangladesh shaka_tanzania \
        --ort build/ortweb/package/dist --out build/site

The folder can be served by any static host. Inside it:

* ``index.html``: the project page; its evidence table is ``results.json``, written here
  from the score files, so no number on the page is typed by hand;
* ``scan/``: the offline phone app, with ``model/`` (the ONNX file and ``model.json``,
  the validation constants of that model under the slide rule in use), ``vendor/`` (ONNX Runtime Web)
  and ``samples/`` (fields from NM-AIST, a source no model trains on).

Every constant in ``model.json`` is copied from the score file of the model's own
validation set; nothing is set by hand.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
ORT_FILES = ["ort.all.min.js", "ort-wasm-simd-threaded.jsep.mjs", "ort-wasm-simd-threaded.jsep.wasm",
             "ort-wasm-simd-threaded.mjs", "ort-wasm-simd-threaded.wasm"]
NAMES = {"colombia_ins": ("Colombia", "哥伦比亚"), "lacuna_ghana": ("Ghana", "加纳"), "nlm_bangladesh": ("Bangladesh", "孟加拉国"),
         "shaka_tanzania": ("Tanzania (Mkapa)", "坦桑尼亚（Mkapa）"), "nmaist_tanzania": ("Tanzania (NM-AIST)", "坦桑尼亚（NM-AIST）"),
         "bowen_nigeria": ("Nigeria (Bowen)", "尼日利亚（Bowen）"), "lacuna_uganda": ("Uganda", "乌干达")}
ARMS = [("v1", "First model, first rule", "初版模型，初版规则"),
        ("v1model-v2rule", "First model, blank-limit rule (not adopted)", "初版模型，空白限规则（未采用）"),
        ("v1-scaled", "First model, first rule, white cell scale calibration", "初版模型，初版规则，白细胞尺度校准"),
        ("v2-scaled", "MixStyle model, first rule, white cell scale calibration", "MixStyle 模型，初版规则，白细胞尺度校准")]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def wbc_scale(val_pred: Path, t_wbc: float) -> dict:
    """Median predicted white blood cell side (sqrt of box area) per validation source, at the model's threshold.

    The app compares each photographed field with this range: the detector has been
    validated on fields whose white cells fall inside it."""
    import numpy as np
    from smearsense.score import read_predictions
    med = {}
    for f in sorted(Path(val_pred).glob("*.jsonl.gz")):
        sides = []
        for r in read_predictions(f).values():
            b, keep = r["boxes"], (r["labels"] == 1) & (r["scores"] >= t_wbc)
            sides.extend(np.sqrt((b[keep, 2] - b[keep, 0]) * (b[keep, 3] - b[keep, 1])).tolist())
        if sides:
            med[f.name.split(".")[0]] = float(np.median(sides))
    if not med:
        raise SystemExit(f"no white blood cell predictions in {val_pred}")
    return {"per_source_median_px": med, "range_px": [min(med.values()), max(med.values())]}


def model_json(onnx: Path, constants: Path, version: str, recipe: str, trained_on: list[str], samples: list[dict],
               val_pred: Path) -> dict:
    """The app model's constants, copied from its score file under the slide rule in use (v1)."""
    rep = json.loads(constants.read_text())
    th = rep["thresholds_from_validation"]
    if th.get("rule", "v1") != "v1" or th.get("slide_cutoff") is None:
        raise SystemExit(f"{constants} is not a rule v1 score file with a slide cut-off")
    return {"version": version, "recipe": recipe, "rule": "v1", "onnx": onnx.name, "onnx_sha256": sha256(onnx),
            "thresholds": {"parasite": th["parasite"], "wbc": th["wbc"]}, "slide_cutoff": th["slide_cutoff"],
            "temperature": th["temperature"], "refer_below_confidence": th["refer_below_confidence"],
            "alpha": th["alpha"], "trained_on": trained_on, "constants_from": constants.name, "samples": samples,
            "wbc_scale": wbc_scale(val_pred, th["wbc"])}


def _v(rep: dict | None, key: str):
    if not rep or key not in rep:
        return None
    m = rep[key]
    return [m["value"], m["ci95"][0], m["ci95"][1]]


def checks_json(export_report: Path, scale_logs: list[Path], app_calibration: Path | None) -> list[dict]:
    """Measured checks of the pipeline and the app, each written from its own output file."""
    out = []
    rep = json.loads(export_report.read_text())
    d = rep["check"]["max_score_difference"]
    out.append({"en": f"The phone model is the trained network exported to ONNX: on {rep['check']['tiles']} real tiles its "
                      f"scores match PyTorch to within {d:.1e}.",
                "zh": f"手机模型即导出为 ONNX 的训练网络：在 {rep['check']['tiles']} 个真实图块上，其得分与 PyTorch 相差不超过 {d:.1e}。"})
    if scale_logs:
        kept, nm = [], []
        for f in scale_logs:
            log = json.loads(f.read_text())
            for src, c in log["calibration"].items():
                (nm if src.endswith("nmaist_tanzania") else kept).append((src, c))
        same = [c for _, c in kept if c["factor"] == 1.0 and not c["flagged"]]
        fs = sorted({round(c["factor"], 3) for _, c in nm})
        out.append({"en": f"White cell calibration, run by each of the {len(scale_logs)} held-out models without labels, left "
                          f"{len(same)} of {len(kept)} held-out sites at their own scale and resized NM-AIST, photographed at "
                          f"about five times the magnification, by ×{fs[0]} to ×{fs[-1]}.",
                    "zh": f"{len(scale_logs)} 个留出模型各自在无标注条件下进行白细胞校准：{len(kept)} 个留出站点中有 {len(same)} 个保持原尺度；"
                          f"放大倍数约为其他数据集五倍的 NM-AIST 被缩放 ×{fs[0]} 至 ×{fs[-1]}。"})
    if app_calibration:
        t = json.loads(app_calibration.read_text())
        gap = max(abs(r["python"][0] - r["app"][0]) for r in t["per_factor"])
        out.append({"en": f"In the browser, the app calibrated on the same {t['fields']} NM-AIST photos as the Python procedure "
                          f"and chose the same factor, ×{t['app_factor']}; white cell counts per size differed by at most {gap}.",
                    "zh": f"在浏览器中，应用在与 Python 流程相同的 {t['fields']} 张 NM-AIST 照片上完成校准，选择了相同的缩放系数 "
                          f"×{t['app_factor']}；各尺寸下白细胞计数最多相差 {gap} 个。"})
    return out


def results_json(score_dirs: list[Path]) -> dict:
    """Primary test sets of docs/PROTOCOL_V2.md: held-out NLM and Colombia, and NM-AIST for every fold."""
    found = {}  # arm -> {fold run: report}
    for d in score_dirs:
        for f in sorted(d.glob("fold-*.json")):
            rep = json.loads(f.read_text())
            name = f.name[:-len(".json")]
            scaled = name.endswith(".scaled")
            name = name[:-len(".scaled")] if scaled else name
            v2model = name.split(".")[0].endswith("-v2")
            run = name.split(".")[0][:-len("-v2")] if v2model else name.split(".")[0]
            if rep.get("rule", "v1") == "v2":
                if v2model or scaled:
                    continue  # rule v2 was not adopted; only its first comparison is shown
                arm = "v1model-v2rule"
            else:
                arm = ("v2" if v2model else "v1") + ("-scaled" if scaled else "")
                if arm == "v2":
                    continue
            found.setdefault(arm, {})[run] = rep
    sets = []
    for held in ("nlm_bangladesh", "colombia_ins"):
        run = "fold-" + held.replace("_", "-")
        rows, counts = [], None
        for arm, en, zh in ARMS:
            rep = found.get(arm, {}).get(run, {}).get("results", {}).get(f"test/{held}")
            if rep is None:
                continue
            if arm != "v1" or counts is None:
                counts = (rep["negative_groups"], rep["positive_groups"])
            rows.append({"arm": en, "arm_zh": zh, "sensitivity": _v(rep, "sensitivity"),
                         "specificity": _v(rep, "specificity"), "auc": _v(rep, "auc")})
        if rows:
            n, z = NAMES[held]
            sets.append({"name": f"{n}, held out", "name_zh": f"{z}（留出）", "negatives": (counts or ("–", "–"))[0],
                         "positives": (counts or ("–", "–"))[1], "rows": rows})
    rows = []
    for arm, en, zh in ARMS:
        reps = [r["results"].get("test_only/nmaist_tanzania") for r in found.get(arm, {}).values()]
        reps = [r for r in reps if r]
        if len(reps) < 4:
            continue
        mean = lambda k: None if any(k not in r for r in reps) else [
            sum(r[k]["value"] for r in reps) / len(reps), min(r[k]["value"] for r in reps), max(r[k]["value"] for r in reps)]
        rows.append({"arm": en + " (mean of 4 models; range)", "arm_zh": zh + "（4 个模型均值；范围）",
                     "sensitivity": mean("sensitivity"), "specificity": mean("specificity"), "auc": mean("auc")})
        counts = (reps[0]["negative_groups"], reps[0]["positive_groups"])
    if rows:
        n, z = NAMES["nmaist_tanzania"]
        sets.append({"name": f"{n}, never trained on", "name_zh": f"{z}（从未训练）", "negatives": counts[0],
                     "positives": counts[1], "rows": rows})
    return {"sets": sets,
            "note": "Under the first rule, a unit without parasite boxes counted as uninfected; the blank-limit rule counts only "
                    "publisher-confirmed or fully annotated uninfected units, so the first row of each set rests on a different "
                    "reference. NM-AIST publishes photographs without slide identifiers, so its units are photographs, and its "
                    "rows show the mean over the four models with the range in small type. White cell calibration was "
                    "designed after NM-AIST revealed the magnification mismatch, so its NM-AIST row is exploratory; it left "
                    "every held-out site unchanged, and its confirmatory test is on sets not yet scored.",
            "note_zh": "初版规则把没有原虫标注框的单位计为阴性；空白限规则只计发布方确认或完整标注的阴性单位，因此每组第一行使用的参考标准不同。"
                       "NM-AIST 发布的照片没有玻片编号，因此其单位为照片；该组各行为四个模型的均值，小字为范围。"
                       "白细胞尺度校准是在 NM-AIST 暴露放大倍数不匹配之后设计的，因此其 NM-AIST 一行属于探索性结果；"
                       "它未改变任何留出站点，其验证性检验将在尚未评分的数据集上进行。"}


def sample_calibration(scale_log: Path | None) -> dict | None:
    """The NM-AIST microscope's calibration by change C for the app model (smearsense/scale.py), so that
    the bundled NM-AIST sample fields are read at the factor the validated procedure chose for them."""
    if scale_log is None:
        return None
    import math
    from smearsense.scale import FACTORS
    log = json.loads(scale_log.read_text())
    c = log["calibration"]["test_only/nmaist_tanzania"]
    k = min(range(len(FACTORS)), key=lambda i: abs(FACTORS[i] - c["factor"]))
    assert math.isclose(FACTORS[k], c["factor"]), c["factor"]
    stats = {str(min(range(len(FACTORS)), key=lambda i: abs(FACTORS[i] - float(f)))): [p["white_cells"], p["median_side_px"]]
             for f, p in c["probe"].items()}
    return {"k": k, "factor": c["factor"], "flagged": c["flagged"], "probe_images": c["probe_images"], "stats": stats,
            "photo_size": list(SAMPLE_SIZE),
            "reference": log["reference"], "from": f"{log['held_out']}: {scale_log.name}"}


SAMPLE_SIZE = (3840, 2160)


def pick_samples(n_each: int) -> list[tuple[str, bytes, str]]:
    """Fields from NM-AIST (CC0), chosen by hash of the file name, so the choice is fixed and blind to results.

    Only photos at NM-AIST's main resolution (3840 x 2160, 2064 of 2210) are used: a calibration
    belongs to one camera setting, and the 1640 x 922 photos are another."""
    from smearsense.store import SourceStore
    root = ROOT / "data" / "built" / "nmaist_tanzania"
    if not root.exists():
        return []
    store = SourceStore(root)
    ims = store.coco()["images"]
    out = []
    for status in ("infected", "uninfected"):
        group = sorted((im for im in ims if im.get("extra", {}).get("smear_status") == status
                        and (im["width"], im["height"]) == SAMPLE_SIZE),
                       key=lambda im: hashlib.sha256(im["file_name"].encode()).hexdigest())[:n_each]
        for im in group:
            out.append((Path(im["file_name"]).name, store._bytes(im["file_name"]), status))
    return out


def icons(dest: Path) -> None:
    from PIL import Image, ImageDraw
    for size in (192, 512):
        s = size / 64
        img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
        d = ImageDraw.Draw(img)
        d.rounded_rectangle([0, 0, size - 1, size - 1], radius=14 * s, fill="#0f3d3e")
        d.ellipse([11 * s, 11 * s, 53 * s, 53 * s], fill="#f4e6ef", outline="#17706f", width=round(3 * s))
        d.ellipse([17.5 * s, 19.5 * s, 30.5 * s, 32.5 * s], fill="#6b3fa0")
        d.ellipse([36.8 * s, 34.8 * s, 43.2 * s, 41.2 * s], outline="#c0392b", width=round(2.2 * s))
        d.ellipse([32.6 * s, 19.6 * s, 37.4 * s, 24.4 * s], outline="#c0392b", width=round(1.8 * s))
        img.save(dest / f"icon-{size}.png")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", type=Path, required=True)
    ap.add_argument("--constants", type=Path, required=True, help="score file of the app model, rule v1")
    ap.add_argument("--version", required=True)
    ap.add_argument("--recipe", required=True)
    ap.add_argument("--trained-on", nargs="+", required=True)
    ap.add_argument("--scores", type=Path, nargs="*", default=[], help="folders of fold score files for the evidence table")
    ap.add_argument("--val-pred", type=Path, required=True, help="the app model's validation predictions folder")
    ap.add_argument("--ort", type=Path, required=True, help="onnxruntime-web dist folder")
    ap.add_argument("--samples", type=int, default=3, help="sample fields per smear status")
    ap.add_argument("--scale-logs", type=Path, nargs="*", default=[], help="SCALE_LOG.json of every fold, for the checks")
    ap.add_argument("--app-calibration", type=Path, default=None, help="output of tests/js/browser_calibration.mjs")
    ap.add_argument("--sample-calibration", type=Path, default=None,
                    help="SCALE_LOG.json of the app model (kaggle/scale_fold.py): the NM-AIST factor for the sample slides")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)

    out = a.out
    if out.exists():
        shutil.rmtree(out)
    shutil.copytree(ROOT / "app", out)
    scan = out / "scan"
    (scan / "model").mkdir(parents=True)
    (scan / "vendor").mkdir()
    (scan / "samples").mkdir()
    shutil.copy2(a.onnx, scan / "model" / a.onnx.name)
    for f in ORT_FILES:
        shutil.copy2(a.ort / f, scan / "vendor" / f)
    samples = []
    for name, data, status in pick_samples(a.samples):
        (scan / "samples" / name).write_bytes(data)
        samples.append({"file": name, "status": status, "source": "NM-AIST Tanzania (CC0)"})
    names = [NAMES.get(k, (k,))[0] for k in a.trained_on]
    m = model_json(a.onnx, a.constants, a.version, a.recipe, names, samples, a.val_pred)
    m["sample_calibration"] = sample_calibration(a.sample_calibration)
    if m["sample_calibration"]:  # the log must come from this model: same validated white cell sizes
        ref, mine = m["sample_calibration"]["reference"], m["wbc_scale"]
        if not all(abs(x - y) < 0.5 for x, y in zip(ref["range_px"], mine["range_px"])) or ref["wbc_threshold"] != m["thresholds"]["wbc"]:
            raise SystemExit(f"{a.sample_calibration} belongs to another model: {ref['range_px']} vs {mine['range_px']}")
    (scan / "model" / "model.json").write_text(json.dumps(m, indent=1))
    res = results_json(a.scores)
    res["checks"] = checks_json(a.onnx.with_suffix(".json"), a.scale_logs, a.app_calibration)
    (out / "results.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    icons(scan)
    digest = hashlib.sha256()
    for p in sorted(out.rglob("*")):
        if p.is_file():
            digest.update(p.relative_to(out).as_posix().encode())
            digest.update(sha256(p).encode())
    sw = scan / "sw.js"
    sw.write_text(sw.read_text().replace("__BUILD__", digest.hexdigest()[:12]))
    print(json.dumps({"out": str(out), "build": digest.hexdigest()[:12], "model": m["version"], "samples": len(samples),
                      "evidence_sets": len(json.loads((out / "results.json").read_text(encoding="utf-8"))["sets"])}, indent=1))


if __name__ == "__main__":
    main()
