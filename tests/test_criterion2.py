import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import criterion2  # noqa: E402


def _write(folder: Path, shift: float) -> Path:
    folder.mkdir()
    units = {str(i): [i + (shift if i % 2 else 0.0), bool(i % 2)] for i in range(20)}
    for fold in criterion2.FOLDS:
        results = {key: {"units": units} for pairs in criterion2.PRIMARY.values() for f, key in pairs if f == fold}
        (folder / f"{fold}.json").write_text(json.dumps({"results": results}))
    return folder


def _run(tmp_path, capsys, shift1, shift2):
    criterion2.main(["--run1", str(_write(tmp_path / "a", shift1)), "--run2", str(_write(tmp_path / "b", shift2))])
    return json.loads(capsys.readouterr().out)["mean"]


def test_same_runs_do_not_help(tmp_path, capsys):
    mean = _run(tmp_path, capsys, 0.0, 0.0)
    assert mean["difference"] == 0 and not mean["change_b_helps"]


def test_better_separation_helps(tmp_path, capsys):
    mean = _run(tmp_path, capsys, -5.0, 30.0)
    assert mean["run2"] == 1.0 and mean["change_b_helps"]


def test_different_units_are_refused(tmp_path):
    a = _write(tmp_path / "a", 0.0)
    b = _write(tmp_path / "b", 0.0)
    data = json.loads((b / "fold-colombia-ins.json").read_text())
    data["results"]["test/colombia_ins"]["units"].pop("0")
    (b / "fold-colombia-ins.json").write_text(json.dumps(data))
    with pytest.raises(SystemExit):
        criterion2.main(["--run1", str(a), "--run2", str(b)])
