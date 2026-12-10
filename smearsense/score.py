"""Score saved predictions (evaluate.py) for one fold. Runs on a CPU.

Every operating threshold is chosen on the validation groups of the training sources
and then applied unchanged to the held-out and test-only sources.

Object matching. A prediction matches an annotated object when its centre lies within
half the object's size (half the square root of the box area) of the object's centre;
predictions are matched greedily in order of score, each object at most once.
Centre distance is used because the NLM white blood cells were marked as points and
their boxes were recovered from the nucleus (docs/METHODS.md). A prediction that
matches only an object flagged ``ignore`` counts as neither a true nor a false
positive. Greedy matching in score order means the matching at any threshold is the
matching at the lowest threshold restricted to the higher scores, so it is computed
once per image.

Thresholds (validation only).
* Parasite and white blood cell score thresholds: the values that maximise F1.
* Slide rule: a slide (or patient, or photograph when no slide is recorded) is called
  positive when its predicted parasites per field reach a cut-off, chosen to maximise
  Youden's J over the validation groups. The reference is positive when any of its
  fields has an annotated parasite.

Reported per source, with 95% intervals from the cluster bootstrap, which resamples
whole groups because fields of one slide are not independent (Field and Welsh,
JRSS-B 2007): object precision, recall and F1; slide sensitivity and specificity;
the area under the ROC curve of the slide score; and, for sources whose white blood
cells are labelled exhaustively, the share of slides whose estimated parasite density
(parasites per white blood cell times 8,000 per microlitre, WHO MM-SOP-09) lies within
25% of the reference density, the WHO competence criterion for parasite counts.
COCO average precision is reported as a point value for model development.

Slide confidence and referral (validation only).
* Each slide's call is turned into a probability by temperature scaling (Guo et al.,
  ICML 2017), the one-parameter form of Platt scaling, applied to the slide logit
  z = log((n + 0.5) / (c f + 0.5)): n predicted parasites over f fields against the
  count c f that the slide cut-off c implies, with the Haldane-Anscombe half added to
  both counts so slides without detections stay finite. z = 0 exactly at the cut-off,
  so calibration changes neither the call nor the ranking of slides.
* A slide is referred to a microscopist when the confidence in its call,
  max(p, 1 - p), is below a threshold set by conformal risk control (Angelopoulos et
  al., ICLR 2024) on the infected validation slides. The loss of an infected slide is
  1 when it is called negative and not referred. The threshold is the lowest that keeps
  the corrected risk (n R + 1) / (n + 1) at or below ALPHA = 0.10, the complement of
  the 90% detection floor of WHO microscopist Level 1. The guarantee holds for slides
  exchangeable with the validation slides; on a new site it is a claim to be tested,
  and the realised rate is reported for every held-out and test-only source.
* Calibration error is the expected calibration error over 10 equal-width confidence
  bins (Guo et al. 2017), reported with the Brier score.

Rule v2 (docs/PROTOCOL_V2.md, ``--rule v2``) changes the slide decision only.
* Reference: a unit without annotated parasites is uninfected only when its source
  annotates every parasite in every field (``EXHAUSTIVE``) or its publisher records it
  as uninfected; otherwise it has no reference and is not scored.
* Blank fields: validation fields of exhaustive sources with no annotated parasite.
  False parasite rate per white blood cell lam = sum(false parasites) / sum(predicted
  white blood cells); dispersion phi = Pearson statistic / (m - 1), floored at 1
  (quasi-Poisson, McCullagh and Nelder 1989).
* A unit with W predicted white blood cells (at least 1) and n predicted parasites is
  called infected when P(N >= n) < 0.05 for N negative binomial with mean lam W and
  variance phi lam W (Poisson when phi = 1), the limit-of-blank rule of CLSI EP17-A2.
  The slide score is z = ln 0.05 - ln P(N >= n), positive exactly when the unit is
  called infected; temperature scaling and referral act on z.
"""
from __future__ import annotations

import argparse
import gzip
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from . import sources as S
from .schema import PARASITE, WBC
from .store import find_sources

LABEL = {PARASITE: 0, WBC: 1}
DENSITY_SOURCES = {"nlm_bangladesh", "colombia_ins"}  # white blood cells labelled in every field
EXHAUSTIVE = {"nlm_bangladesh", "colombia_ins"}  # every parasite in every field annotated: absence is a finding
BLANK_LEVEL = 0.05  # CLSI EP17-A2: the limit of blank is the 95th percentile of blank readings
RULES = ("v1", "v2")
WBC_PER_UL = 8000
FLOOR = 0.05
ALPHA = 0.10
ECE_BINS = 10
GRID = np.round(np.arange(FLOOR, 0.96, 0.01), 2)
B = 2000


# ------------------------------------------------------------------ inputs


def read_predictions(path: Path) -> dict[int, dict]:
    out = {}
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            out[r["image_id"]] = {"boxes": np.asarray(r["boxes"], float).reshape(-1, 4),
                                  "scores": np.asarray(r["scores"], float), "labels": np.asarray(r["labels"], int)}
    return out


def labels(root: Path) -> dict:
    """A built source's annotations.json; scoring needs no images."""
    with open(Path(root) / "annotations.json", encoding="utf-8") as f:
        return json.load(f)


def ground_truth(coco: dict) -> dict[int, dict]:
    gt = {im["id"]: {"boxes": [], "labels": [], "ignore": []} for im in coco["images"]}
    for a in coco["annotations"]:
        x, y, w, h = a["bbox"]
        g = gt[a["image_id"]]
        g["boxes"].append([x, y, x + w, y + h])
        g["labels"].append(LABEL[a["category_id"]])
        g["ignore"].append(bool(a["ignore"]))
    return {k: {"boxes": np.asarray(v["boxes"], float).reshape(-1, 4), "labels": np.asarray(v["labels"], int),
                "ignore": np.asarray(v["ignore"], bool)} for k, v in gt.items()}


# ------------------------------------------------------------------ matching


def match(pred: dict, gt: dict, label: int) -> tuple[np.ndarray, np.ndarray, int]:
    """Greedy centre matching for one class in one image.

    Returns scores of predictions (>= FLOOR) sorted descending, an outcome per
    prediction (1 true positive, 0 false positive, -1 matched an ignored object),
    and the number of non-ignored objects.
    """
    sel = (pred["labels"] == label) & (pred["scores"] >= FLOOR)
    pb, ps = pred["boxes"][sel], pred["scores"][sel]
    order = np.argsort(-ps, kind="stable")
    pb, ps = pb[order], ps[order]
    gsel = gt["labels"] == label
    gb, gign = gt["boxes"][gsel], gt["ignore"][gsel]
    n_obj = int((~gign).sum())
    outcome = np.zeros(len(ps), int)
    if len(gb) and len(pb):
        gc = (gb[:, :2] + gb[:, 2:]) / 2
        radius = 0.5 * np.sqrt(np.clip((gb[:, 2] - gb[:, 0]) * (gb[:, 3] - gb[:, 1]), 1, None))
        pc = (pb[:, :2] + pb[:, 2:]) / 2
        d = np.linalg.norm(pc[:, None, :] - gc[None, :, :], axis=2)
        ok = d <= radius[None, :]
        taken = np.zeros(len(gb), bool)
        for i in range(len(pb)):
            cand = np.nonzero(ok[i] & ~taken)[0]
            if len(cand):
                j = cand[np.argmin(d[i, cand])]
                taken[j] = True
                outcome[i] = -1 if gign[j] else 1
    return ps, outcome, n_obj


def counts_at(ps: np.ndarray, outcome: np.ndarray, n_obj: int, t: float) -> tuple[int, int, int]:
    above = ps >= t
    tp = int(((outcome == 1) & above).sum())
    fp = int(((outcome == 0) & above).sum())
    return tp, fp, n_obj - tp


def f1(tp, fp, fn) -> float:
    return 2 * tp / max(1, 2 * tp + fp + fn)


# ------------------------------------------------------------------ per-image table


def image_table(images: list[dict], preds: dict[int, dict], gt: dict[int, dict] | None) -> list[dict]:
    """One row per image: matching results for both classes, counts and group."""
    rows = []
    for im in images:
        p = preds.get(im["id"])
        if p is None:
            raise ValueError(f"no prediction for image {im['id']} ({im['file_name']})")
        row = {"id": im["id"], "group": im["group_id"], "extra": im.get("extra", {})}
        for label in (0, 1):
            sel = (p["labels"] == label) & (p["scores"] >= FLOOR)
            row[f"pred_scores_{label}"] = np.sort(p["scores"][sel])[::-1]
            if gt is not None:
                ps, out, n = match(p, gt[im["id"]], label)
                row[f"m_{label}"] = (ps, out, n)
                row[f"gt_n_{label}"] = n
        rows.append(row)
    return rows


def object_counts(rows, label, t) -> np.ndarray:
    return np.array([counts_at(*r[f"m_{label}"], t) for r in rows]).reshape(-1, 3)


def best_threshold(rows, label) -> float:
    if not rows:
        raise ValueError("no validation rows")
    best, best_t = -1.0, GRID[0]
    for t in GRID:
        c = object_counts(rows, label, t).sum(0)
        v = f1(*c)
        if v > best:
            best, best_t = v, t
    return float(best_t)


def n_above(row, label, t) -> int:
    return int((row[f"pred_scores_{label}"] >= t).sum())


# ------------------------------------------------------------------ groups


def group_table(rows, t_par, t_wbc, has_gt: bool, status_key: str | None = None,
                exhaustive: bool = True) -> dict[str, dict]:
    """Per unit: fields, predicted and annotated counts, and the reference.

    ``exhaustive`` False (rule v2 for sources that may leave parasites unannotated)
    leaves units without annotated parasites without a reference (``positive`` None).
    """
    g = defaultdict(lambda: {"fields": 0, "pred_par": 0, "pred_wbc": 0, "gt_par": 0, "gt_wbc": 0, "status": None})
    for r in rows:
        x = g[r["group"]]
        x["fields"] += 1
        x["pred_par"] += n_above(r, 0, t_par)
        x["pred_wbc"] += n_above(r, 1, t_wbc)
        if has_gt:
            x["gt_par"] += r["gt_n_0"]
            x["gt_wbc"] += r["gt_n_1"]
        if status_key:
            s = r["extra"].get(status_key)
            if x["status"] not in (None, s):
                raise ValueError(f"group {r['group']} mixes {status_key} values")
            x["status"] = s
    for x in g.values():
        x["score"] = x["pred_par"] / x["fields"]
        if status_key:
            x["positive"] = {"infected": True, "uninfected": False}.get(x["status"])
        else:
            x["positive"] = (True if x["gt_par"] > 0 else (False if exhaustive else None)) if has_gt else None
    return dict(g)


def youden_cutoff(groups: dict[str, dict]) -> float | None:
    pos = np.array([x["score"] for x in groups.values() if x["positive"] is True])
    neg = np.array([x["score"] for x in groups.values() if x["positive"] is False])
    if not len(pos) or not len(neg):
        return None
    best, cut = -1.0, None
    for c in np.unique(np.concatenate([pos, neg])):
        j = (pos >= c).mean() - (neg >= c).mean()
        if j > best:
            best, cut = j, float(c)
    return cut


def auc(pos: np.ndarray, neg: np.ndarray) -> float:
    """Probability that a positive group scores above a negative one (ties count half)."""
    if not len(pos) or not len(neg):
        return float("nan")
    diff = pos[:, None] - neg[None, :]
    return float((diff > 0).mean() + 0.5 * (diff == 0).mean())


# ------------------------------------------------------------------ rule v2: cut-off from blank fields


def fit_blank(rows, t_par: float, t_wbc: float) -> dict:
    """False parasite rate per predicted white blood cell on blank fields, and its dispersion."""
    blank = [r for r in rows if r["gt_n_0"] == 0]
    if len(blank) < 2:
        raise ValueError("rule v2 needs blank validation fields from an exhaustively annotated source")
    fp = np.array([counts_at(*r["m_0"], t_par)[1] for r in blank], float)
    w = np.array([max(1, n_above(r, 1, t_wbc)) for r in blank], float)
    lam = fp.sum() / w.sum()
    mu = np.maximum(lam * w, 1e-12)
    phi = max(1.0, float(((fp - mu) ** 2 / mu).sum() / (len(blank) - 1)))
    return {"rate_per_wbc": float(lam), "dispersion": phi, "fields": len(blank),
            "false_parasites": int(fp.sum()), "white_cells": int(w.sum())}


def log_tail(n: int, w: int, blank: dict) -> float:
    """ln P(N >= n) for a blank unit with w predicted white blood cells."""
    from scipy.stats import nbinom, poisson

    if n <= 0:
        return 0.0
    mu = max(blank["rate_per_wbc"] * max(1, w), 1e-12)
    phi = blank["dispersion"]
    if phi <= 1.0 + 1e-9:
        v = poisson.logsf(n - 1, mu)
    else:
        v = nbinom.logsf(n - 1, mu / (phi - 1), 1 / phi)
    return float(max(v, -700.0))  # keep exp() finite


def unit_z(x: dict, th: dict) -> float:
    """Slide logit: v1 compares parasites per field with the cut-off; v2 is ln 0.05 - ln P(N >= n)."""
    if th.get("rule", "v1") == "v2":
        return float(np.log(BLANK_LEVEL) - log_tail(x["pred_par"], x["pred_wbc"], th["blank"]))
    return slide_logit(x["pred_par"], x["fields"], th["slide_cutoff"])


def unit_score(x: dict, th: dict) -> float:
    return unit_z(x, th) if th.get("rule", "v1") == "v2" else x["score"]


def unit_call(x: dict, th: dict) -> bool:
    if th.get("rule", "v1") == "v2":
        return unit_z(x, th) > 0
    return x["score"] >= th["slide_cutoff"]


# ------------------------------------------------------------------ slide confidence and referral


def slide_logit(n_par: float, fields: int, cut: float) -> float:
    return float(np.log((n_par + 0.5) / (cut * fields + 0.5)))


def fit_temperature(z: np.ndarray, y: np.ndarray) -> float:
    """Temperature minimising the negative log-likelihood of sigmoid(z / T)."""
    from scipy.optimize import minimize_scalar

    z, y = np.asarray(z, float), np.asarray(y, float)

    def nll(log_t):
        a = z / np.exp(log_t)
        return float(np.mean(np.logaddexp(0, a) - y * a))
    return float(np.exp(minimize_scalar(nll, bounds=(-6, 6), method="bounded").x))


def calibrated(groups: dict[str, dict], th: dict, temperature: float) -> None:
    """Add the slide probability ``p`` and the confidence in the call ``conf`` to each group."""
    for x in groups.values():
        z = unit_z(x, th)
        x["p"] = float(1 / (1 + np.exp(-np.clip(z / temperature, -700, 700))))
        x["conf"] = max(x["p"], 1 - x["p"])
        x["call"] = unit_call(x, th)


def ece(p: np.ndarray, y: np.ndarray, bins: int = ECE_BINS) -> float:
    """Expected calibration error of the call max(p, 1 - p) (Guo et al. 2017)."""
    p, y = np.asarray(p, float), np.asarray(y, bool)
    if not len(p):
        return float("nan")
    conf = np.maximum(p, 1 - p)
    correct = (p >= 0.5) == y
    idx = np.minimum((conf * bins).astype(int), bins - 1)
    return float(sum(abs(correct[idx == b].mean() - conf[idx == b].mean()) * (idx == b).mean()
                     for b in range(bins) if (idx == b).any()))


def crc_threshold(conf: np.ndarray, missed: np.ndarray, alpha: float = ALPHA) -> float:
    """Conformal risk control: the smallest referral threshold lam (refer when conf < lam)
    with (n R(lam) + 1) / (n + 1) <= alpha, where R is the mean loss over the n calibration
    slides and the loss is bounded by 1. Returns inf when even referring every slide does
    not meet the bound (too few calibration slides)."""
    conf, missed = np.asarray(conf, float), np.asarray(missed, bool)
    n = len(conf)
    for lam in [0.0] + [float(np.nextafter(c, np.inf)) for c in np.unique(conf)]:
        risk = float((missed & (conf >= lam)).sum()) / max(1, n)
        if (n * risk + 1) / (n + 1) <= alpha:
            return lam
    return float("inf")


def fit_referral(val_groups: dict[str, dict], th: dict) -> dict:
    keys = [k for k, x in val_groups.items() if x["positive"] is not None]
    z = np.array([unit_z(val_groups[k], th) for k in keys])
    y = np.array([val_groups[k]["positive"] for k in keys], bool)
    t = fit_temperature(z, y)
    calibrated(val_groups, th, t)
    pos = [val_groups[k] for k in keys if val_groups[k]["positive"]]
    lam = crc_threshold(np.array([x["conf"] for x in pos]), np.array([not x["call"] for x in pos]))
    return {"temperature": round(t, 4), "alpha": ALPHA, "refer_below_confidence": lam,
            "calibration_infected_slides": len(pos)}


# ------------------------------------------------------------------ bootstrap


def bootstrap(keys: list[str], stat, b: int = B, seed: int = 0) -> tuple[float, float, float]:
    """Point value and 95% percentile interval, resampling groups with replacement."""
    est = stat(keys)
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(b):
        v = stat([keys[i] for i in rng.integers(0, len(keys), len(keys))])
        if v == v:  # skip undefined resamples (for example no negatives drawn)
            vals.append(v)
    if not vals:
        return est, float("nan"), float("nan")
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float(est), float(lo), float(hi)


def ci(t: tuple[float, float, float]) -> dict:
    return {"value": round(t[0], 4), "ci95": [round(t[1], 4), round(t[2], 4)]}


# ------------------------------------------------------------------ COCO AP


def coco_ap(coco: dict, preds: dict[int, dict]) -> dict:
    from faster_coco_eval import COCO, COCOeval_faster

    gt = {"images": [{"id": im["id"], "width": im["width"], "height": im["height"]} for im in coco["images"]],
          "annotations": [{"id": a["id"], "image_id": a["image_id"], "category_id": LABEL[a["category_id"]],
                           "bbox": a["bbox"], "area": a["area"], "iscrowd": int(a["ignore"])} for a in coco["annotations"]],
          "categories": [{"id": 0, "name": "parasite"}, {"id": 1, "name": "wbc"}]}
    dets = [{"image_id": i, "category_id": int(l), "score": float(s),
             "bbox": [float(b[0]), float(b[1]), float(b[2] - b[0]), float(b[3] - b[1])]}
            for i, p in preds.items() for b, s, l in zip(p["boxes"], p["scores"], p["labels"])]
    out = {}
    if not dets or not gt["annotations"]:
        return out
    cg = COCO()
    cg.dataset = gt
    cg.createIndex()
    cd = cg.loadRes(dets)
    for cat, name in ((0, "parasite"), (1, "wbc")):
        if not any(a["category_id"] == cat for a in gt["annotations"]):
            continue
        e = COCOeval_faster(cg, cd, "bbox", print_function=lambda *a, **k: None)
        e.params.catIds = [cat]
        e.params.maxDets = [1, 10, 1000]  # dense fields hold far more than COCO's 100 objects
        e.evaluate()
        e.accumulate()
        e.summarize()
        out[name] = {"AP": round(float(e.stats[0]), 4), "AP50": round(float(e.stats[1]), 4)}
    return out


# ------------------------------------------------------------------ report


def score_source(key: str, coco: dict, preds: dict[int, dict], th: dict, labelled: bool) -> dict:
    images = coco["images"]
    rows = image_table(images, preds, ground_truth(coco) if labelled else None)
    status_key = None if labelled else "smear_status"
    v2 = th.get("rule", "v1") == "v2"
    groups = group_table(rows, th["parasite"], th["wbc"], labelled, status_key,
                         exhaustive=(key in EXHAUSTIVE) if v2 else True)
    keys = sorted(groups)
    rep = {"images": len(images), "groups": len(groups), "thresholds": th}

    if labelled:
        by_group = defaultdict(list)
        for r in rows:
            by_group[r["group"]].append(r)
        for label, name in ((0, "parasite"), (1, "wbc")):
            if not sum(r[f"gt_n_{label}"] for r in rows):
                continue
            t = th[name]
            per = {g: object_counts(rs, label, t).sum(0) for g, rs in by_group.items()}
            tot = lambda ks: np.sum([per[k] for k in ks], axis=0)
            prec = lambda ks: (lambda c: c[0] / max(1, c[0] + c[1]))(tot(ks))
            rec = lambda ks: (lambda c: c[0] / max(1, c[0] + c[2]))(tot(ks))
            rep[f"{name}_objects"] = {"precision": ci(bootstrap(keys, prec)), "recall": ci(bootstrap(keys, rec)),
                                      "f1": ci(bootstrap(keys, lambda ks: f1(*tot(ks)))),
                                      "counts_tp_fp_fn": tot(keys).tolist()}
        rep["coco_ap"] = coco_ap(coco, preds)

    pos_keys = [k for k in keys if groups[k]["positive"] is True]
    neg_keys = [k for k in keys if groups[k]["positive"] is False]
    decides = v2 or th.get("slide_cutoff") is not None
    if decides:
        call = {k: unit_call(groups[k], th) for k in pos_keys + neg_keys}
        if pos_keys:
            rep["sensitivity"] = ci(bootstrap(pos_keys, lambda ks: np.mean([call[k] for k in ks])))
        if neg_keys:
            rep["specificity"] = ci(bootstrap(neg_keys, lambda ks: np.mean([not call[k] for k in ks])))
    if pos_keys and neg_keys:
        sval = {k: unit_score(groups[k], th) for k in pos_keys + neg_keys}
        sc = lambda ks, want: np.array([sval[k] for k in ks if groups[k]["positive"] is want])
        rep["auc"] = ci(bootstrap(pos_keys + neg_keys, lambda ks: auc(sc(ks, True), sc(ks, False))))
    rep["positive_groups"], rep["negative_groups"] = len(pos_keys), len(neg_keys)

    if decides and "temperature" in th:
        calibrated(groups, th, th["temperature"])
        lam = th["refer_below_confidence"]
        lab = [k for k in keys if groups[k]["positive"] is not None]
        p = np.array([groups[k]["p"] for k in lab])
        y = np.array([groups[k]["positive"] for k in lab], bool)
        p_raw = np.array([1 / (1 + np.exp(-np.clip(unit_z(groups[k], th), -700, 700))) for k in lab])
        referred = lambda k: groups[k]["conf"] < lam
        kept = [k for k in lab if not referred(k)]
        rep["calibration"] = {"ece": round(ece(p, y), 4), "ece_uncalibrated": round(ece(p_raw, y), 4),
                              "brier": round(float(np.mean((p - y) ** 2)), 4) if len(p) else None}
        rep["referral"] = {"rate": ci(bootstrap(lab, lambda ks: np.mean([referred(k) for k in ks]))) if lab else None}
        if pos_keys:
            # infected slides called negative and not referred: the risk the threshold controls
            rep["referral"]["missed_not_referred"] = ci(bootstrap(
                pos_keys, lambda ks: np.mean([not groups[k]["call"] and not referred(k) for k in ks])))
        kp = [k for k in kept if groups[k]["positive"] is True]
        kn = [k for k in kept if groups[k]["positive"] is False]
        if kp:
            rep["referral"]["sensitivity_not_referred"] = ci(bootstrap(kp, lambda ks: np.mean([groups[k]["call"] for k in ks])))
        if kn:
            rep["referral"]["specificity_not_referred"] = ci(bootstrap(kn, lambda ks: np.mean([not groups[k]["call"] for k in ks])))

    if labelled and key in DENSITY_SOURCES:
        dk = [k for k in pos_keys if groups[k]["gt_wbc"] > 0]

        def within(ks):
            ok = []
            for k in ks:
                x = groups[k]
                ref = x["gt_par"] / x["gt_wbc"] * WBC_PER_UL
                est = x["pred_par"] / x["pred_wbc"] * WBC_PER_UL if x["pred_wbc"] else float("inf")
                ok.append(abs(est - ref) <= 0.25 * ref)
            return float(np.mean(ok)) if ok else float("nan")
        if dk:
            rep["density_within_25pct"] = ci(bootstrap(dk, within))
            rep["density_groups"] = len(dk)
    return rep


def validation_thresholds(pred_dir: Path, roots: list[Path]) -> dict:
    """Parasite and white blood cell score thresholds (F1 on the fold's validation predictions)."""
    found = find_sources(roots)
    rows = []
    for f in sorted((Path(pred_dir) / "val").glob("*.jsonl.gz")):
        coco = labels(found[f.name.split(".")[0]])
        preds = read_predictions(f)
        rows += image_table([im for im in coco["images"] if im["id"] in preds], preds, ground_truth(coco))
    return {"parasite": best_threshold(rows, 0), "wbc": best_threshold(rows, 1)}


def score_fold(pred_dir: Path, roots: list[Path], out: Path, rule: str = "v1", scaled: Path | None = None) -> dict:
    """``scaled`` (change C): a folder of ``<split>_scaled`` predictions; a source found there is
    scored from its scale-calibrated predictions, any other from the originals."""
    if rule not in RULES:
        raise ValueError(f"rule must be one of {RULES}")
    found = find_sources(roots)
    pred_dir = Path(pred_dir)
    # 1. thresholds from validation groups of the training sources
    val_rows, val_groups = {}, {}
    for f in sorted((pred_dir / "val").glob("*.jsonl.gz")):
        key = f.name.split(".")[0]
        coco = labels(found[key])
        preds = read_predictions(f)
        images = [im for im in coco["images"] if im["id"] in preds]
        val_rows[key] = image_table(images, preds, ground_truth(coco))
    t_par, t_wbc = best_threshold([r for rs in val_rows.values() for r in rs], 0), best_threshold([r for rs in val_rows.values() for r in rs], 1)
    for key, rows in val_rows.items():
        ex = (key in EXHAUSTIVE) if rule == "v2" else True
        for g, x in group_table(rows, t_par, t_wbc, True, exhaustive=ex).items():
            val_groups[f"{key}:{g}"] = x
    if rule == "v2":
        blank_rows = [r for k, rs in val_rows.items() if k in EXHAUSTIVE for r in rs]
        th = {"rule": "v2", "parasite": t_par, "wbc": t_wbc, "blank": fit_blank(blank_rows, t_par, t_wbc),
              "blank_level": BLANK_LEVEL}
        th.update(fit_referral(val_groups, th))
    else:
        th = {"parasite": t_par, "wbc": t_wbc, "slide_cutoff": youden_cutoff(val_groups)}
        if th["slide_cutoff"] is not None:
            th.update(fit_referral(val_groups, th))
    report = {"rule": rule, "thresholds_from_validation": th, "validation_sources": sorted(val_rows), "results": {}}
    # 2. apply unchanged to the held-out and test-only sources
    splits = ("test", "test_only") if (rule == "v2" or scaled) else ("test", "test_bnadapt", "test_only", "test_only_bnadapt")
    report["scaled_sources"] = []
    for split in splits:
        for f in sorted((pred_dir / split).glob("*.jsonl.gz")) if (pred_dir / split).exists() else []:
            key = f.name.split(".")[0]
            if scaled is not None and (Path(scaled) / f"{split}_scaled" / f.name).exists():
                f = Path(scaled) / f"{split}_scaled" / f.name
                report["scaled_sources"].append(f"{split}/{key}")
            coco = labels(found[key])
            labelled = S.get(key).labels.startswith("box")
            report["results"][f"{split}/{key}"] = score_source(key, coco, read_predictions(f), th, labelled)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1, default=float))
    return report


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", type=Path, required=True, help="predictions folder written by evaluate.py")
    ap.add_argument("--roots", type=Path, nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--rule", choices=RULES, default="v1", help="slide decision: v1, or v2 (docs/PROTOCOL_V2.md)")
    ap.add_argument("--scaled", type=Path, help="folder holding <split>_scaled predictions (change C)")
    a = ap.parse_args(argv)
    rep = score_fold(a.pred, a.roots, a.out, a.rule, a.scaled)
    print(json.dumps(rep["thresholds_from_validation"]))
    for k, v in rep["results"].items():
        print(k, {m: v[m] for m in ("sensitivity", "specificity", "auc", "density_within_25pct", "referral") if m in v})


if __name__ == "__main__":
    main()
