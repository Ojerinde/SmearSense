"""Write tests/js/scale_fixtures.json: cases of smearsense.scale.choose for tests/js/test_scale.mjs.

    python tests/js/make_scale_fixtures.py
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from smearsense.scale import FACTORS, MIN_WBC, choose  # noqa: E402

rng = np.random.default_rng(20261210)
cases = []
for i in range(400):
    lo = float(rng.uniform(60, 120))
    hi = lo * float(rng.uniform(1.0, 2.0))
    ref = {"range_px": [lo, hi], "target_px": math.sqrt(lo * hi)}
    true_side = float(np.exp(rng.uniform(np.log(30), np.log(800))))  # white cell side at f = 1
    sides, stats = {}, {}
    for k, f in enumerate(FACTORS):
        n = int(rng.integers(0, 3 * MIN_WBC)) if i % 7 else int(rng.integers(0, MIN_WBC + 2))
        s = (true_side * f * np.exp(rng.normal(0, 0.15, n))).round(3).tolist()
        sides[k] = s
        stats[f] = (len(s), float(np.median(s)) if s else 0.0)
    f, flagged = choose(stats, ref)
    cases.append({"ref": ref, "sides": sides, "k": FACTORS.index(f), "flagged": flagged,
                  "medians": [stats[f_][1] for f_ in FACTORS]})
out = Path(__file__).with_name("scale_fixtures.json")
out.write_text(json.dumps(cases))
print(len(cases), "cases;", sum(c["flagged"] for c in cases), "flagged;",
      sum(c["k"] == 0 and not c["flagged"] for c in cases), "kept at f = 1")
