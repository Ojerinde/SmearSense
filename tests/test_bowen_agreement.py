import csv
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import bowen_agreement as ba  # noqa: E402


def test_kappa_matches_a_worked_example():
    # 20 both thick, 15 both thin, 5 thick/thin, 10 thin/thick: observed 0.70,
    # chance (25*30 + 25*20) / 50**2 = 0.50, so kappa = (0.70 - 0.50) / 0.50 = 0.40
    pairs = [("thick", "thick")] * 20 + [("thin", "thin")] * 15 + [("thick", "thin")] * 5 + [("thin", "thick")] * 10
    assert ba.kappa(pairs) == pytest.approx(0.40)


def _review(path, who, marks):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["file_name", "site", "smear_status", "width", "height", "smear_type", "reviewer"])
        for name, t in marks.items():
            w.writerow([name, "Iwo", "infected", 10, 10, t, who])


def test_only_agreed_types_are_kept(tmp_path):
    _review(tmp_path / "a.csv", "A", {"x.jpg": "thick", "y.jpg": "thick", "z.jpg": "thin", "u.jpg": ""})
    _review(tmp_path / "b.csv", "B", {"x.jpg": "thick", "y.jpg": "thin", "z.jpg": "thin", "u.jpg": "thick"})
    ba.main(tmp_path / "a.csv", tmp_path / "b.csv", tmp_path / "out.csv")
    with open(tmp_path / "out.csv", newline="", encoding="utf-8") as f:
        got = {r["file_name"]: r["smear_type"] for r in csv.DictReader(f)}
    assert got == {"u.jpg": "unclear", "x.jpg": "thick", "y.jpg": "unclear", "z.jpg": "thin"}


def test_the_same_reviewer_twice_is_refused(tmp_path):
    _review(tmp_path / "a.csv", "A", {"x.jpg": "thick"})
    _review(tmp_path / "b.csv", "A", {"x.jpg": "thick"})
    with pytest.raises(SystemExit):
        ba.main(tmp_path / "a.csv", tmp_path / "b.csv", tmp_path / "out.csv")
