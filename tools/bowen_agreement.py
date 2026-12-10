"""Combine two independent Bowen smear-type reviews into the file the converter reads.

    python tools/bowen_agreement.py review_a.csv review_b.csv data/raw/bowen_nigeria/bowen_review.csv

Each input is a CSV downloaded from the review page by one reviewer. The output keeps a
smear type only where both reviewers gave it; every disagreement and every image one
of them left unmarked becomes "unclear", which the converter drops, so a field enters
the test set as thick only when two people agreed. Agreement is reported as Cohen's
kappa (Cohen, Educational and Psychological Measurement 1960) on the images both
marked, with the disagreements listed for the reviewers to look at together.
"""
from __future__ import annotations

import csv
import sys
from collections import Counter
from pathlib import Path

TYPES = ("thick", "thin", "unclear")
FIELDS = ["file_name", "site", "smear_status", "width", "height", "smear_type"]


def read(path: Path) -> dict[str, dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return {r["file_name"]: r for r in csv.DictReader(f)}


def kappa(pairs: list[tuple[str, str]]) -> float:
    n = len(pairs)
    observed = sum(a == b for a, b in pairs) / n
    ca, cb = Counter(a for a, _ in pairs), Counter(b for _, b in pairs)
    expected = sum(ca[t] * cb[t] for t in TYPES) / n ** 2
    return 1.0 if expected == 1 else (observed - expected) / (1 - expected)


def main(a_path: str, b_path: str, out_path: str) -> None:
    a, b = read(Path(a_path)), read(Path(b_path))
    if set(a) != set(b):
        raise SystemExit("the two files list different images; both must come from the same review page")
    who = {(next(iter(a.values())).get("reviewer") or "A"), (next(iter(b.values())).get("reviewer") or "B")}
    if len(who) < 2:
        raise SystemExit(f"both files name the same reviewer {who}; the reviews must be independent")
    pairs, merged, disagree = [], [], []
    for name in sorted(a):
        x, y = a[name]["smear_type"].strip().lower(), b[name]["smear_type"].strip().lower()
        if x and y:
            pairs.append((x, y))
        agreed = x if x and x == y else "unclear"
        if x != y:
            disagree.append((name, x or "unmarked", y or "unmarked"))
        merged.append({k: a[name][k] for k in FIELDS[:-1]} | {"smear_type": agreed})
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(merged)
    print(f"reviewers: {', '.join(sorted(who))}")
    print(f"both marked: {len(pairs)} of {len(a)}; agreement {sum(x == y for x, y in pairs) / max(1, len(pairs)):.3f}; "
          f"Cohen's kappa {kappa(pairs):.3f}" if pairs else "no image was marked by both reviewers")
    print("kept as:", dict(Counter(r["smear_type"] for r in merged)))
    for name, x, y in disagree:
        print(f"  differ: {name}: {x} / {y}")


if __name__ == "__main__":
    if len(sys.argv) != 4:
        raise SystemExit(__doc__)
    main(*sys.argv[1:])
