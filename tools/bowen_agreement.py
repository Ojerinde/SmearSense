"""Combine independent Bowen smear-type reviews into the file the converter reads.

A type is kept when the reference reader marks it and at least one other reviewer marks the same type;
every other image is unclear and is not scored.

    python tools/bowen_agreement.py data/raw/bowen_nigeria/bowen_review.csv reference.csv review.csv [review.csv ...]
"""
from __future__ import annotations

import csv
import sys
from collections import Counter
from itertools import combinations
from pathlib import Path

TYPES = ("thick", "thin", "unclear")
FIELDS = ["file_name", "site", "smear_status", "width", "height", "smear_type"]


def read(path: Path) -> dict[str, dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return {r["file_name"]: r for r in csv.DictReader(f)}


def reviewer(path: Path) -> str:
    return path.stem.rsplit("_", 1)[-1]


def kappa(pairs: list[tuple[str, str]]) -> float:
    n = len(pairs)
    observed = sum(a == b for a, b in pairs) / n
    ca, cb = Counter(a for a, _ in pairs), Counter(b for _, b in pairs)
    expected = sum(ca[t] * cb[t] for t in TYPES) / n ** 2
    return 1.0 if expected == 1 else (observed - expected) / (1 - expected)


def kept_type(reference: str, others: list[str]) -> str:
    return reference if reference in ("thick", "thin") and reference in others else "unclear"


def main(out_path: str, reference_path: str, *review_paths: str) -> None:
    paths = [Path(p) for p in (reference_path, *review_paths)]
    if len(paths) < 2 or len({p.resolve() for p in paths}) < len(paths):
        raise SystemExit("give the reference review and at least one other, each from a different file")
    reviews = [read(p) for p in paths]
    if any(set(r) != set(reviews[0]) for r in reviews):
        raise SystemExit("the files list different images; all must come from the same review page")
    marks = [{name: r[name]["smear_type"].strip().lower() for name in r} for r in reviews]
    names = [reviewer(p) for p in paths]

    merged = []
    for name in sorted(reviews[0]):
        smear_type = kept_type(marks[0][name], [m[name] for m in marks[1:]])
        merged.append({k: reviews[0][name][k] for k in FIELDS[:-1]} | {"smear_type": smear_type})
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(merged)

    print(f"reference: {names[0]}; others: {', '.join(names[1:])}")
    for (i, a), (j, b) in combinations(enumerate(marks), 2):
        pairs = [(a[n], b[n]) for n in a if a[n] and b[n]]
        agree = sum(x == y for x, y in pairs) / len(pairs)
        print(f"{names[i]} vs {names[j]}: {len(pairs)} marked by both, agreement {agree:.3f}, "
              f"Cohen's kappa {kappa(pairs):.3f}")
    kept = Counter((r["smear_type"], r["smear_status"]) for r in merged)
    print("kept as:", {f"{t} {s}": n for (t, s), n in sorted(kept.items())})


if __name__ == "__main__":
    if len(sys.argv) < 4:
        raise SystemExit(__doc__)
    main(*sys.argv[1:])
