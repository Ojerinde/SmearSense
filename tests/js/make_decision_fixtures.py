"""Write tests/js/decision_fixtures.json: cases of smearsense.score.slide_logit for tests/js/test_decision.mjs.

    python tests/js/make_decision_fixtures.py
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from smearsense.score import slide_logit  # noqa: E402

rng = np.random.default_rng(20261210)
cases = []
for _ in range(200):
    n_par = int(rng.integers(0, 400))
    fields = int(rng.integers(1, 120))
    cutoff = round(float(rng.uniform(0.05, 10)), 4)
    z = slide_logit(n_par, fields, cutoff)
    cases.append({"n": n_par, "fields": fields, "cutoff": cutoff, "z": z, "call": z >= 0})

out = Path(__file__).with_name("decision_fixtures.json")
out.write_text(json.dumps(cases), encoding="utf-8")
print(f"{len(cases)} cases -> {out}")
