"""Tests for the data layer. Synthetic cases always run; real-data cases run when the
source files are present under data/raw (they are skipped otherwise)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from smearsense import schema, splits
from smearsense import sources as S
from smearsense.convert import colombia, shaka
from smearsense.fetch import ChecksumError, verify

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"


# ------------------------------------------------------------------ schema

def test_clip_box_keeps_visible_part_and_drops_empty():
    b = schema.clip_box(schema.Box(-5, 10, 20, 20, schema.PARASITE), 100, 100)
    assert (b.x, b.y, b.w, b.h) == (0, 10, 15, 20)
    assert schema.clip_box(schema.Box(120, 10, 20, 20, schema.WBC), 100, 100) is None


def test_validate_rejects_parasite_on_negative_image():
    rec = schema.ImageRecord("a.jpg", 100, 100, "s", "s:g", "slide", "negative",
                             boxes=[schema.Box(1, 1, 5, 5, schema.PARASITE)])
    with pytest.raises(schema.SchemaError):
        schema.validate(rec)


def test_to_coco_round_trip_counts():
    recs = [schema.ImageRecord("a.jpg", 100, 100, "s", "s:1", "slide", None,
                               boxes=[schema.Box(1, 1, 5, 5, schema.PARASITE), schema.Box(10, 10, 9, 9, schema.WBC),
                                      schema.Box(20, 20, 5, 5, schema.PARASITE, ignore=1)])]
    s = schema.summarise(schema.to_coco(recs, {}))
    assert s == {"images": 1, "groups": 1, "group_kind": ["slide"], "parasite_boxes": 1,
                 "wbc_boxes": 1, "ignored_boxes": 1}


# ------------------------------------------------------------------ registry and verification

def test_registry_roles_and_licences():
    assert set(S.loso_keys()) == {"nlm_bangladesh", "lacuna_uganda", "lacuna_ghana", "shaka_tanzania", "colombia_ins"}
    assert "ucl_ibadan" not in S.test_keys()
    assert "ucl_ibadan" in S.test_keys(allow_noncommercial=True)
    for s in S.SOURCES.values():
        for f in s.files:
            assert f.url.startswith("https://"), f


def test_verify_detects_corruption(tmp_path):
    p = tmp_path / "x.bin"
    p.write_bytes(b"hello")
    good = S.RemoteFile("x.bin", "https://example.org/x", 5, md5="5d41402abc4b2a76b9719d911017c592")
    verify(p, good, {})
    with pytest.raises(ChecksumError):
        verify(p, S.RemoteFile("x.bin", "https://example.org/x", 5, md5="0" * 32), {})
    lock = {}
    verify(p, S.RemoteFile("x.bin", "https://example.org/y"), lock)  # pins on first sight
    p.write_bytes(b"hellO")
    with pytest.raises(ChecksumError):
        verify(p, S.RemoteFile("x.bin", "https://example.org/y"), lock)


# ------------------------------------------------------------------ splits

def test_folds_and_group_disjointness():
    folds = splits.make_folds(["a", "b", "c"], ["n"])
    assert [f.held_out for f in folds] == ["a", "b", "c"]
    ims = [{"source": s, "group_id": f"{s}:{g}"} for s in "abcn" for g in range(200) for _ in range(3)]
    parts = splits.split_images(ims, folds[0], 0.2)
    assert {im["source"] for im in parts["test"]} == {"a"}
    assert {im["source"] for im in parts["test_only"]} == {"n"}
    frac = len({im["group_id"] for im in parts["val"]}) / 400
    assert 0.12 < frac < 0.28
    v1 = {im["group_id"] for im in parts["val"]}
    v2 = {im["group_id"] for im in splits.split_images(list(reversed(ims)), folds[0], 0.2)["val"]}
    assert v1 == v2


# ------------------------------------------------------------------ real data (skipped when absent)

UNPACKED = ROOT / "data" / "unpacked"
SHAKA = UNPACKED / "shaka_tanzania" / "COCO_mkapa_train" / "output.json"
COLOMBIA_CSV = RAW / "colombia_ins" / "data_base_malaria.csv"


@pytest.mark.skipif(not SHAKA.exists(), reason="Shaka archive not unpacked")
def test_shaka_real():
    recs = shaka.convert(UNPACKED / "shaka_tanzania")
    coco = schema.to_coco(recs, {})
    s = schema.summarise(coco)
    assert s["images"] == 5453
    assert s["parasite_boxes"] + s["wbc_boxes"] + s["ignored_boxes"] <= 24255
    assert s["groups"] == 611  # mapper.csv lists 613 photographs; IMG_4462 and IMG_4464 have no tiles
    assert s["ignored_boxes"] == 1


@pytest.mark.skipif(not COLOMBIA_CSV.exists(), reason="Colombia CSV not downloaded")
def test_colombia_real_csv(monkeypatch):
    # Database.pdf states every image is 2452 x 2056; use it when the PNGs are not yet local.
    if not (RAW / "colombia_ins" / "images").exists():
        monkeypatch.setattr(colombia, "image_size", lambda p: (2452, 2056))
    recs = colombia.convert(RAW / "colombia_ins")
    s = schema.summarise(schema.to_coco(recs, {}))
    assert s["images"] == 1000 and s["groups"] == 100
    assert sum(r.image_label == "positive" for r in recs) == 702  # Database.pdf
    stages = [b.stage for r in recs for b in r.boxes if b.category_id == schema.PARASITE]
    assert len(stages) == 6188  # Database.pdf: 6,188 parasites
    # Box stage codes differ from the count columns (5,927/114/147) by six boxes; see colombia.py.
    assert (stages.count("trophozoite"), stages.count("schizont"), stages.count("gametocyte")) == (5928, 111, 149)
    assert s["wbc_boxes"] == 12712  # Database.pdf: 12,712 leukocytes
