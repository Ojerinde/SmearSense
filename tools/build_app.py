"""Assemble the SmearSense website and phone app into one static folder.

    python tools/build_app.py --onnx build/app_model/smearsense.onnx \
        --constants build/scores/fold-x.json --version <label> --recipe v2 \
        --trained-on colombia_ins lacuna_ghana nlm_bangladesh shaka_tanzania \
        --val-pred <validation predictions> --ort build/ortweb/package/dist --out build/site
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

ORT_FILES = ["ort.all.min.js", "ort-wasm-simd-threaded.jsep.mjs", "ort-wasm-simd-threaded.jsep.wasm",
             "ort-wasm-simd-threaded.mjs", "ort-wasm-simd-threaded.wasm"]
NAMES = {
    "colombia_ins": ("Colombia", "哥伦比亚"),
    "lacuna_ghana": ("Ghana", "加纳"),
    "nlm_bangladesh": ("Bangladesh", "孟加拉国"),
    "shaka_tanzania": ("Tanzania (Mkapa)", "坦桑尼亚（Mkapa）"),
    "nmaist_tanzania": ("Tanzania (NM-AIST)", "坦桑尼亚（NM-AIST）"),
    "bowen_nigeria": ("Nigeria (Bowen)", "尼日利亚（Bowen）"),
    "lacuna_uganda": ("Uganda", "乌干达"),
}
ARMS = [
    ("v1", "Detector", "检测器"),
    ("v1-scaled", "Detector with calibration", "检测器 + 尺度校准"),
    ("v2", "MixStyle detector", "MixStyle 检测器"),
    ("v2-scaled", "MixStyle detector with calibration", "MixStyle 检测器 + 尺度校准"),
]
NMAIST = "test_only/nmaist_tanzania"
FOLDS = ("colombia_ins", "lacuna_ghana", "nlm_bangladesh", "shaka_tanzania")
SAMPLE_SIZE = (3840, 2160)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def wbc_scale(val_pred: Path, t_wbc: float) -> dict:
    """Median predicted white blood cell side per validation source, at the model's threshold."""
    import numpy as np
    from smearsense.scale import wbc_sides
    from smearsense.score import read_predictions

    medians = {}
    for f in sorted(val_pred.glob("*.jsonl.gz")):
        sides = [wbc_sides(p, t_wbc) for p in read_predictions(f).values()]
        sides = np.concatenate(sides) if sides else np.zeros(0)
        if len(sides):
            medians[f.name.split(".")[0]] = float(np.median(sides))
    if not medians:
        raise SystemExit(f"no white blood cell predictions in {val_pred}")
    return {"per_source_median_px": medians, "range_px": [min(medians.values()), max(medians.values())]}


def model_json(a: argparse.Namespace, samples: list[dict]) -> dict:
    """The app model's constants, copied from its rule v1 score file."""
    th = read_json(a.constants)["thresholds_from_validation"]
    if th.get("rule", "v1") != "v1" or th.get("slide_cutoff") is None:
        raise SystemExit(f"{a.constants} is not a rule v1 score file with a slide cut-off")
    return {
        "version": a.version, "recipe": a.recipe, "rule": "v1",
        "onnx": a.onnx.name, "onnx_sha256": sha256(a.onnx),
        "thresholds": {"parasite": th["parasite"], "wbc": th["wbc"]},
        "slide_cutoff": th["slide_cutoff"], "temperature": th["temperature"],
        "refer_below_confidence": th["refer_below_confidence"], "alpha": th["alpha"],
        "trained_on": [NAMES.get(k, (k,))[0] for k in a.trained_on],
        "constants_from": a.constants.name, "samples": samples,
        "wbc_scale": wbc_scale(a.val_pred, th["wbc"]),
    }


def factor_index(factor: float) -> int:
    from smearsense.scale import FACTORS

    k = min(range(len(FACTORS)), key=lambda i: abs(FACTORS[i] - factor))
    if not math.isclose(FACTORS[k], factor, rel_tol=1e-3):
        raise SystemExit(f"{factor} is not a calibration factor")
    return k


def sample_calibration(scale_log: Path, model: dict) -> dict:
    """NM-AIST's change C calibration for the app model, used by the sample slides."""
    log = read_json(scale_log)
    ref, calib = log["reference"], log["calibration"][NMAIST]
    same_model = ref["wbc_threshold"] == model["thresholds"]["wbc"] and all(
        abs(x - y) < 0.5 for x, y in zip(ref["range_px"], model["wbc_scale"]["range_px"]))
    if not same_model:
        raise SystemExit(f"{scale_log} belongs to another model")
    return {
        "k": factor_index(calib["factor"]), "factor": calib["factor"], "flagged": calib["flagged"],
        "probe_images": calib["probe_images"], "photo_size": list(SAMPLE_SIZE),
        "stats": {str(factor_index(float(f))): [p["white_cells"], p["median_side_px"]]
                  for f, p in calib["probe"].items()},
    }


def metric(report: dict | None, key: str) -> list | None:
    if not report or key not in report:
        return None
    m = report[key]
    return [m["value"], m["ci95"][0], m["ci95"][1]]


def mean_metric(reports: list[dict], key: str) -> list | None:
    if any(key not in r for r in reports):
        return None
    values = [r[key]["value"] for r in reports]
    return [sum(values) / len(values), min(values), max(values)]


def fold_run(source: str) -> str:
    return "fold-" + source.replace("_", "-")


def arm_of(score_file: Path) -> tuple[str, str] | None:
    """(arm, fold run) of a score file named <run>[-v2][.<rule>][.scaled].json; None for rule v2 files."""
    parts = score_file.name[:-len(".json")].split(".")
    run, tags = parts[0], set(parts[1:])
    if "v2" in tags:
        return None
    model = "v2" if run.endswith("-v2") else "v1"
    return model + ("-scaled" if "scaled" in tags else ""), run.removesuffix("-v2")


def results_json(score_dirs: list[Path]) -> dict:
    """Held-out NLM and Colombia, and NM-AIST over every fold."""
    found = {}
    for folder in score_dirs:
        for f in sorted(folder.glob("fold-*.json")):
            if key := arm_of(f):
                arm, run = key
                found.setdefault(arm, {})[run] = read_json(f)

    sets = []
    for held in ("nlm_bangladesh", "colombia_ins"):
        run = fold_run(held)
        rows, counts = [], None
        for arm, en, zh in ARMS:
            report = found.get(arm, {}).get(run, {}).get("results", {}).get(f"test/{held}")
            if report:
                counts = (report["negative_groups"], report["positive_groups"])
                rows.append({"arm": en, "arm_zh": zh, **{k: metric(report, k)
                            for k in ("sensitivity", "specificity", "auc")}})
        if rows:
            en, zh = NAMES[held]
            sets.append({"name": f"{en}, held out", "name_zh": f"{zh}（留出）",
                         "negatives": counts[0], "positives": counts[1], "rows": rows})

    rows, counts = [], None
    for arm, en, zh in ARMS:
        reports = [r["results"][NMAIST] for r in found.get(arm, {}).values() if NMAIST in r["results"]]
        if len(reports) == 4:
            counts = (reports[0]["negative_groups"], reports[0]["positive_groups"])
            rows.append({"arm": en, "arm_zh": zh, **{k: mean_metric(reports, k)
                        for k in ("sensitivity", "specificity", "auc")}})
    if rows:
        en, zh = NAMES["nmaist_tanzania"]
        sets.append({"name": f"{en}, never trained on", "name_zh": f"{zh}（从未训练）",
                     "negatives": counts[0], "positives": counts[1], "rows": rows, "mean": True})
    return {"sets": sets, "held_out": held_out_json(found), "nmaist_auc": nmaist_auc_json(found)}


def report_of(found: dict, arm: str, source: str, key: str) -> dict | None:
    return found.get(arm, {}).get(fold_run(source), {}).get("results", {}).get(key)


def held_out_json(found: dict) -> list[dict]:
    """Object F1 and slide AUC of the MixStyle detector on each source it was not trained on."""
    rows = []
    for source in FOLDS:
        if report := report_of(found, "v2", source, f"test/{source}"):
            en, zh = NAMES[source]
            rows.append({"name": en, "name_zh": zh, "parasite_f1": report["parasite_objects"]["f1"]["value"],
                         "wbc_f1": report["wbc_objects"]["f1"]["value"], "auc": report["auc"]["value"]})
    return rows


def nmaist_auc_json(found: dict) -> list[dict]:
    """NM-AIST slide AUC of each MixStyle fold model, before and after scale calibration."""
    rows = []
    for source in FOLDS:
        before, after = (report_of(found, arm, source, NMAIST) for arm in ("v2", "v2-scaled"))
        if before and after:
            en, zh = NAMES[source]
            rows.append({"without": en, "without_zh": zh,
                         "before": before["auc"]["value"], "after": after["auc"]["value"]})
    return rows


def checks_json(export_report: Path, scale_logs: list[Path], app_calibration: Path | None,
                criterion2: Path | None) -> list[dict]:
    """Measured checks of the pipeline and the app, each written from its own output file."""
    gap = read_json(export_report)["check"]["max_score_difference"]
    checks = [{
        "en": f"The phone runs the trained network itself: exported scores match PyTorch to {gap:.1e}.",
        "zh": f"手机运行的就是训练好的网络：导出后的得分与 PyTorch 相差不超过 {gap:.1e}。",
    }]
    if scale_logs:
        held, nmaist = [], []
        for f in scale_logs:
            log = read_json(f)
            calibration = log["calibration"]
            held.append(calibration[f"test/{log['held_out']}"])
            nmaist.append(calibration[NMAIST])
        unchanged = sum(c["factor"] == 1.0 and not c["flagged"] for c in held)
        lo, hi = min(c["factor"] for c in nmaist), max(c["factor"] for c in nmaist)
        checks.append({
            "en": f"Calibration left {unchanged} of {len(held)} held-out sites unchanged and resized NM-AIST "
                  f"by ×{lo:.2f} to ×{hi:.2f}.",
            "zh": f"尺度校准使 {len(held)} 个留出站点中的 {unchanged} 个保持不变，并将 NM-AIST 缩放 ×{lo:.2f} 至 ×{hi:.2f}。",
        })
    if app_calibration:
        test = read_json(app_calibration)
        fields, factor = test["fields"], test["app_factor"]
        checks.append({
            "en": f"On the same {fields} photos, the app chose the same scale as the Python pipeline (×{factor}).",
            "zh": f"在相同的 {fields} 张照片上，应用选择的尺度与 Python 流程相同（×{factor}）。",
        })
    if criterion2:
        mean = read_json(criterion2)["mean"]
        lo, hi = mean["ci95"]
        verdict = ("passed", "通过") if mean["change_b_helps"] else ("did not pass", "未通过")
        checks.append({
            "en": f"Style mixing in training {verdict[0]} its pre-registered test: mean AUC {mean['difference']:+.3f} "
                  f"(95% interval {lo:+.3f} to {hi:+.3f}).",
            "zh": f"训练中的风格混合{verdict[1]}预注册检验：平均 AUC 变化 {mean['difference']:+.3f}"
                  f"（95% 区间 {lo:+.3f} 至 {hi:+.3f}）。",
        })
    return checks


def pick_samples(n_each: int) -> list[tuple[str, bytes, str]]:
    """NM-AIST fields (CC0) at its main resolution, chosen by hash of the file name."""
    from smearsense.store import SourceStore

    root = ROOT / "data" / "built" / "nmaist_tanzania"
    if not root.exists():
        return []
    store = SourceStore(root)
    images = [im for im in store.coco()["images"] if (im["width"], im["height"]) == SAMPLE_SIZE]
    picked = []
    for status in ("infected", "uninfected"):
        group = [im for im in images if im.get("extra", {}).get("smear_status") == status]
        group.sort(key=lambda im: hashlib.sha256(im["file_name"].encode()).hexdigest())
        picked += [(Path(im["file_name"]).name, store._bytes(im["file_name"]), status) for im in group[:n_each]]
    return picked


def icons(dest: Path) -> None:
    from PIL import Image, ImageDraw

    for size in (192, 512):
        s = size / 64
        img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
        draw = ImageDraw.Draw(img)
        draw.rounded_rectangle([0, 0, size - 1, size - 1], radius=14 * s, fill="#0b3c49")
        draw.ellipse([11 * s, 11 * s, 53 * s, 53 * s], fill="#f4eef2")
        draw.ellipse([17.5 * s, 19.5 * s, 30.5 * s, 32.5 * s], fill="#6b4e8c")
        draw.ellipse([36.8 * s, 34.8 * s, 43.2 * s, 41.2 * s], outline="#c0392b", width=round(2.2 * s))
        img.save(dest / f"icon-{size}.png")


def stamp_build(out: Path) -> str:
    digest = hashlib.sha256()
    for p in sorted(out.rglob("*")):
        if p.is_file():
            digest.update(p.relative_to(out).as_posix().encode())
            digest.update(sha256(p).encode())
    build = digest.hexdigest()[:12]
    sw = out / "scan" / "sw.js"
    sw.write_text(sw.read_text().replace("__BUILD__", build))
    return build


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", type=Path, required=True)
    ap.add_argument("--constants", type=Path, required=True, help="rule v1 score file of the app model")
    ap.add_argument("--version", required=True)
    ap.add_argument("--recipe", required=True)
    ap.add_argument("--trained-on", nargs="+", required=True)
    ap.add_argument("--val-pred", type=Path, required=True, help="the app model's validation predictions")
    ap.add_argument("--ort", type=Path, required=True, help="onnxruntime-web dist folder")
    ap.add_argument("--scores", type=Path, nargs="*", default=[], help="folders of fold score files")
    ap.add_argument("--samples", type=int, default=5, help="sample fields per smear status")
    ap.add_argument("--sample-calibration", type=Path, help="the app model's SCALE_LOG.json")
    ap.add_argument("--scale-logs", type=Path, nargs="*", default=[], help="SCALE_LOG.json of every fold")
    ap.add_argument("--app-calibration", type=Path, help="output of tests/js/browser_calibration.mjs")
    ap.add_argument("--criterion2", type=Path, help="output of tools/criterion2.py under the v1 rule")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)

    if a.out.exists():
        shutil.rmtree(a.out)
    shutil.copytree(ROOT / "app", a.out)
    scan = a.out / "scan"
    for folder in ("model", "vendor", "samples"):
        (scan / folder).mkdir()
    shutil.copy2(a.onnx, scan / "model" / a.onnx.name)
    for f in ORT_FILES:
        shutil.copy2(a.ort / f, scan / "vendor" / f)

    samples = []
    for name, data, status in pick_samples(a.samples):
        (scan / "samples" / name).write_bytes(data)
        samples.append({"file": name, "status": status, "source": "NM-AIST Tanzania (CC0)"})

    model = model_json(a, samples)
    if a.sample_calibration:
        model["sample_calibration"] = sample_calibration(a.sample_calibration, model)
    (scan / "model" / "model.json").write_text(json.dumps(model, indent=1))

    results = results_json(a.scores)
    results["checks"] = checks_json(a.onnx.with_suffix(".json"), a.scale_logs, a.app_calibration, a.criterion2)
    (a.out / "results.json").write_text(json.dumps(results, indent=1, ensure_ascii=False), encoding="utf-8")

    icons(scan)
    build = stamp_build(a.out)
    print(json.dumps({"out": str(a.out), "build": build, "model": model["version"],
                      "samples": len(samples), "evidence_sets": len(results["sets"])}, indent=1))


if __name__ == "__main__":
    main()
