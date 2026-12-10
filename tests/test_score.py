"""Scoring logic on synthetic slides with known answers."""
import numpy as np

from smearsense import score as SC


def _coco():
    # Slide A (positive): two fields, 4 parasites, 4 white blood cells. Slide B (negative): one field, 3 WBC.
    images = [{"id": 1, "group_id": "A", "width": 500, "height": 500, "file_name": "a1"},
              {"id": 2, "group_id": "A", "width": 500, "height": 500, "file_name": "a2"},
              {"id": 3, "group_id": "B", "width": 500, "height": 500, "file_name": "b1"}]
    anns, n = [], 0
    def add(img, x, y, s, cat, ignore=0):
        nonlocal n
        n += 1
        anns.append({"id": n, "image_id": img, "category_id": cat, "bbox": [x, y, s, s], "area": s * s, "ignore": ignore})
    for x in (10, 100, 200):
        add(1, x, 10, 40, 1)
    add(2, 300, 300, 40, 1)
    add(2, 400, 400, 40, 1, ignore=1)
    for x in (10, 100):
        add(1, x, 300, 90, 2)
        add(2, x, 300, 90, 2)
    for x in (10, 100, 200):
        add(3, x, 300, 90, 2)
    return {"images": images, "annotations": anns}


def _perfect(coco, drop=0, extra=0):
    preds = {im["id"]: {"boxes": [], "scores": [], "labels": []} for im in coco["images"]}
    k = 0
    for a in coco["annotations"]:
        k += 1
        if a["category_id"] == 1 and k <= drop:
            continue
        x, y, w, h = a["bbox"]
        p = preds[a["image_id"]]
        p["boxes"].append([x + 3, y - 2, x + w + 3, y + h - 2])  # small offset, centre still inside radius
        p["scores"].append(0.9)
        p["labels"].append(SC.LABEL[a["category_id"]])
    for _ in range(extra):  # confident false positives on the negative slide
        preds[3]["boxes"].append([450, 20, 480, 50]); preds[3]["scores"].append(0.8); preds[3]["labels"].append(0)
    return {i: {k: np.asarray(v, float if k != "labels" else int).reshape((-1, 4) if k == "boxes" else (-1,))
                for k, v in p.items()} for i, p in preds.items()}


def test_perfect_detector_scores_perfectly():
    coco = _coco()
    gt, preds = SC.ground_truth(coco), _perfect(coco)
    rows = SC.image_table(coco["images"], preds, gt)
    t = SC.best_threshold(rows, 0)
    tp, fp, fn = SC.object_counts(rows, 0, t).sum(0)
    assert (tp, fp, fn) == (4, 0, 0)  # the ignored parasite is neither found nor missed
    groups = SC.group_table(rows, t, SC.best_threshold(rows, 1), True)
    assert groups["A"]["positive"] and not groups["B"]["positive"]
    assert SC.youden_cutoff(groups) is not None
    rep = SC.score_source("nlm_bangladesh", coco, preds, {"parasite": t, "wbc": 0.5, "slide_cutoff": SC.youden_cutoff(groups)}, True)
    assert rep["sensitivity"]["value"] == 1 and rep["specificity"]["value"] == 1
    assert rep["density_within_25pct"]["value"] == 1
    assert rep["parasite_objects"]["f1"]["value"] == 1


def test_misses_and_false_positives_are_counted():
    coco = _coco()
    rows = SC.image_table(coco["images"], _perfect(coco, drop=2, extra=3), SC.ground_truth(coco))
    tp, fp, fn = SC.object_counts(rows, 0, 0.5).sum(0)
    assert (tp, fp, fn) == (2, 3, 2)


def test_auc_and_bootstrap():
    assert SC.auc(np.array([3.0, 2.0]), np.array([1.0, 2.0])) == 0.875
    est, lo, hi = SC.bootstrap(list("abcdefghij"), lambda ks: float(np.mean([k < "f" for k in ks])), b=500)
    assert est == 0.5 and lo < 0.5 < hi


def test_slide_logit_is_zero_at_the_cutoff_and_monotone():
    assert SC.slide_logit(10, 5, 2.0) == 0.0
    assert SC.slide_logit(11, 5, 2.0) > 0 > SC.slide_logit(9, 5, 2.0)
    assert np.isfinite(SC.slide_logit(0, 5, 0.0))


def test_temperature_recovers_a_known_scale():
    rng = np.random.default_rng(0)
    z = rng.normal(0, 3, 20000)
    y = rng.random(len(z)) < 1 / (1 + np.exp(-z / 2.0))  # true temperature 2
    assert abs(SC.fit_temperature(z, y) - 2.0) < 0.1


def test_ece_is_zero_for_calibrated_and_large_for_overconfident():
    rng = np.random.default_rng(1)
    p = rng.random(50000)
    y = rng.random(len(p)) < p
    assert SC.ece(p, y) < 0.01
    assert SC.ece(np.where(p >= 0.5, 0.999, 0.001), y) > 0.2


def test_crc_threshold_meets_the_corrected_bound():
    rng = np.random.default_rng(2)
    conf = rng.uniform(0.5, 1, 200)
    missed = rng.random(200) < 1.6 * (1 - conf)  # low confidence calls are wrong more often
    lam = SC.crc_threshold(conf, missed, alpha=0.1)
    risk = (missed & (conf >= lam)).mean()
    assert (200 * risk + 1) / 201 <= 0.1
    # the next lower candidate threshold breaks the bound, so lam refers no more slides than needed
    lower = conf[conf < lam].max() if (conf < lam).any() else None
    if lower is not None:
        r2 = (missed & (conf >= lower)).mean()
        assert (200 * r2 + 1) / 201 > 0.1
    assert SC.crc_threshold(conf[:5], missed[:5], alpha=0.1) == float("inf")  # 5 slides cannot certify 10%


# ------------------------------------------------------------------ rule v2 (docs/PROTOCOL_V2.md)


def test_v2_reference_needs_exhaustive_annotation():
    rows = [{"group": "u", "extra": {}, "pred_scores_0": np.array([]), "pred_scores_1": np.array([0.9]),
             "gt_n_0": 0, "gt_n_1": 1}]
    assert SC.group_table(rows, 0.5, 0.5, True)["u"]["positive"] is False  # v1: no box means uninfected
    assert SC.group_table(rows, 0.5, 0.5, True, exhaustive=False)["u"]["positive"] is None  # v2, e.g. Ghana


def _blank_rows(fp_per_field, wbc_per_field):
    rows = []
    for fp, w in zip(fp_per_field, wbc_per_field):
        ps = np.full(fp, 0.9)
        rows.append({"gt_n_0": 0, "m_0": (ps, np.zeros(fp, int), 0), "pred_scores_1": np.full(w, 0.9)})
    return rows


def test_v2_blank_rate_and_dispersion():
    # equal counts: no extra variation, so the dispersion floors at 1 (Poisson)
    b = SC.fit_blank(_blank_rows([1, 1, 1, 1], [20, 20, 20, 20]), 0.5, 0.5)
    assert b["rate_per_wbc"] == 4 / 80 and b["dispersion"] == 1.0 and b["fields"] == 4
    # clumped false parasites: overdispersed
    c = SC.fit_blank(_blank_rows([0, 0, 0, 8], [20, 20, 20, 20]), 0.5, 0.5)
    assert c["rate_per_wbc"] == 8 / 80 and c["dispersion"] > 1


def test_v2_call_is_the_blank_tail_test():
    from scipy.stats import poisson
    th = {"rule": "v2", "blank": {"rate_per_wbc": 0.01, "dispersion": 1.0}}
    # 200 white cells: a blank unit expects 2 false parasites; P(N >= 6) < 0.05 <= P(N >= 5)
    assert poisson.sf(4, 2.0) >= 0.05 > poisson.sf(5, 2.0)
    assert not SC.unit_call({"pred_par": 5, "pred_wbc": 200}, th)
    assert SC.unit_call({"pred_par": 6, "pred_wbc": 200}, th)
    z5, z6 = SC.unit_z({"pred_par": 5, "pred_wbc": 200}, th), SC.unit_z({"pred_par": 6, "pred_wbc": 200}, th)
    assert z5 < 0 < z6
    # the same count in a unit with more white cells is weaker evidence
    assert SC.unit_z({"pred_par": 6, "pred_wbc": 400}, th) < z6
    assert SC.unit_z({"pred_par": 0, "pred_wbc": 200}, th) == np.log(0.05)
    # overdispersion raises the count needed
    thd = {"rule": "v2", "blank": {"rate_per_wbc": 0.01, "dispersion": 3.0}}
    assert not SC.unit_call({"pred_par": 6, "pred_wbc": 200}, thd)


# ------------------------------------------------------------------ change C: site scale calibration


def test_scale_choice_keeps_in_range_sites_and_rescales_others():
    from smearsense.scale import choose
    ref = {"range_px": [80.0, 136.0], "target_px": (80 * 136) ** 0.5}
    # in range at full size: unchanged, even if another factor lies closer to the target
    assert choose({1.0: (50, 130.0), 0.7071: (50, 104.0)}, ref) == (1.0, False)
    # five times too large: the factor whose cells come out nearest the target
    stats = {1.0: (40, 520.0), 0.5: (40, 250.0), 0.25: (30, 125.0), 0.1768: (25, 96.0), 0.125: (10, 70.0)}
    assert choose(stats, ref) == (0.1768, False)
    # too few white cells anywhere: unchanged and flagged
    assert choose({1.0: (3, 400.0), 0.5: (5, 200.0)}, ref) == (1.0, True)


def test_scale_reference_from_validation_predictions(tmp_path):
    import gzip, json
    from smearsense.scale import reference
    for key, side in (("a", 80), ("b", 125)):
        with gzip.open(tmp_path / f"{key}.jsonl.gz", "wt") as f:
            f.write(json.dumps({"image_id": 1, "boxes": [[0, 0, side, side], [0, 0, 10, 10]], "scores": [0.9, 0.9], "labels": [1, 0]}) + "\n")
    r = reference(tmp_path, 0.5)
    assert r["range_px"] == [80.0, 125.0] and abs(r["target_px"] - 100.0) < 1e-9


def test_scaled_prediction_maps_boxes_back():
    import torch
    from PIL import Image
    from smearsense.predict import Detector
    det = object.__new__(Detector)
    det._run = lambda tiles: [{"boxes": torch.tensor([[100.0, 100.0, 200.0, 200.0]]), "scores": torch.tensor([0.9]),
                               "labels": torch.tensor([1])} for _ in tiles]
    p = det.predict(Image.new("RGB", (1280, 1280)), scale=0.5)  # resized to one 640 px tile
    assert np.allclose(p["boxes"], [[200, 200, 400, 400]])
