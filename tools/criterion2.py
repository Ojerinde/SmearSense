"""Criterion 2 of docs/PROTOCOL_V2.md: does run 2 (MixStyle) raise the mean AUC over the primary test sets?

Each primary set has equal weight; NM-AIST, scored by all four fold models, enters as their mean.
Units are resampled once per set and the same draw serves both runs and every fold model.

    python tools/criterion2.py --run1 build/scores_local/v1/rule-v1 --run2 build/scores_local/v2/rule-v1
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from smearsense.score import B, auc  # noqa: E402

FOLDS = ["fold-colombia-ins", "fold-lacuna-ghana", "fold-nlm-bangladesh", "fold-shaka-tanzania"]
PRIMARY = {"NLM held out": [("fold-nlm-bangladesh", "test/nlm_bangladesh")],
           "Colombia held out": [("fold-colombia-ins", "test/colombia_ins")],
           "NM-AIST": [(fold, "test_only/nmaist_tanzania") for fold in FOLDS]}


def units(folder: Path, fold: str, key: str) -> dict:
    return json.loads((folder / f"{fold}.json").read_text())["results"][key]["units"]


def load(run: Path) -> dict[str, list[dict]]:
    return {name: [units(run, fold, key) for fold, key in pairs] for name, pairs in PRIMARY.items()}


def set_auc(tables: list[dict], keys: list[str]) -> float:
    vals = []
    for t in tables:
        s = np.array([t[k][0] for k in keys])
        y = np.array([t[k][1] for k in keys], bool)
        vals.append(auc(s[y], s[~y]))
    return float(np.mean(vals))


def mean_auc(run: dict, draw: dict[str, list[str]]) -> float:
    return float(np.mean([set_auc(run[name], draw[name]) for name in PRIMARY]))


def evaluate(run1_dir: Path, run2_dir: Path) -> dict:
    run1, run2 = load(run1_dir), load(run2_dir)
    keys = {}
    for name in PRIMARY:
        found = {frozenset(t) for t in run1[name] + run2[name]}
        if len(found) != 1:
            raise SystemExit(f"{name}: the runs or fold models were scored on different units")
        keys[name] = sorted(found.pop())

    rng = np.random.default_rng(0)
    diffs = []
    for _ in range(B):
        draw = {name: [ks[i] for i in rng.integers(0, len(ks), len(ks))] for name, ks in keys.items()}
        d = mean_auc(run2, draw) - mean_auc(run1, draw)
        if d == d:
            diffs.append(d)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    result = {name: {"units": len(keys[name]), "run1": round(set_auc(run1[name], keys[name]), 4),
                     "run2": round(set_auc(run2[name], keys[name]), 4)} for name in PRIMARY}
    m1, m2 = mean_auc(run1, keys), mean_auc(run2, keys)
    result["mean"] = {"run1": round(m1, 4), "run2": round(m2, 4), "difference": round(m2 - m1, 4),
                      "ci95": [round(float(lo), 4), round(float(hi), 4)], "resamples": len(diffs),
                      "change_b_helps": bool(m2 > m1 and lo > 0)}
    return result


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run1", type=Path, required=True)
    ap.add_argument("--run2", type=Path, required=True)
    a = ap.parse_args(argv)
    print(json.dumps(evaluate(a.run1, a.run2), indent=1))


if __name__ == "__main__":
    main()
