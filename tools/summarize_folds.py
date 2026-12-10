"""Combine the per-fold score files into one leave-one-source-out table.

    python tools/summarize_folds.py <scores folder> [--out summary.json]

Each fold contributes its held-out source and the test-only sources it scored. For
every metric the table gives the value with its 95% bootstrap interval per fold, then
the mean and the range over folds, because the folds differ far more from one another
than the bootstrap intervals within a fold suggest.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

SLIDE = [("sensitivity", "Sensitivity"), ("specificity", "Specificity"), ("auc", "AUC")]
OBJECT = [("parasite_objects", "f1", "Parasite F1"), ("parasite_objects", "recall", "Parasite recall"),
          ("parasite_objects", "precision", "Parasite precision"), ("wbc_objects", "f1", "WBC F1")]


def value(entry):
    return entry["value"] if isinstance(entry, dict) else entry


def cell(entry) -> str:
    if entry is None:
        return "n/a"
    if isinstance(entry, dict) and "ci95" in entry:
        lo, hi = entry["ci95"]
        return f"{entry['value']:.2f} ({lo:.2f} to {hi:.2f})"
    return f"{float(entry):.2f}"


def rows_for(result: dict) -> dict[str, object]:
    out = {label: result.get(key) for key, label in SLIDE}
    for group, key, label in OBJECT:
        out[label] = result[group][key] if group in result else None
    out["Density within 25%"] = result.get("density_within_25pct")
    if "coco_ap" in result:
        out["Parasite AP50"] = result["coco_ap"].get("parasite", {}).get("AP50")
        out["WBC AP50"] = result["coco_ap"].get("wbc", {}).get("AP50")
    out["ECE"] = result["calibration"]["ece"]
    out["Referred"] = result["referral"]["rate"]
    out["Missed, not referred"] = result["referral"]["missed_not_referred"]
    return out


def table(title: str, per_fold: dict[str, dict]) -> tuple[str, dict]:
    folds = sorted(per_fold)
    metrics = list(dict.fromkeys(m for f in folds for m in per_fold[f]))
    lines = [f"### {title}", "", "| Metric | " + " | ".join(folds) + " | Mean | Range |",
             "|---|" + "---|" * (len(folds) + 2)]
    summary = {}
    for m in metrics:
        vals = [per_fold[f].get(m) for f in folds]
        nums = [float(value(v)) for v in vals if v is not None]
        mean = float(np.mean(nums)) if nums else None
        rng = (min(nums), max(nums)) if nums else None
        summary[m] = {"per_fold": dict(zip(folds, vals)), "mean": mean, "range": rng, "folds": len(nums)}
        lines.append(f"| {m} | " + " | ".join(cell(v) for v in vals)
                     + f" | {'n/a' if mean is None else f'{mean:.2f}'}"
                     + f" | {'n/a' if rng is None else f'{rng[0]:.2f} to {rng[1]:.2f}'} |")
    return "\n".join(lines), summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("scores", type=Path, help="folder of <run>.json files from smearsense.score")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    reports = {p.stem: json.loads(p.read_text()) for p in sorted(a.scores.glob("fold-*.json"))}
    if not reports:
        raise SystemExit(f"no fold-*.json in {a.scores}")
    sections = {}
    for split, title in (("test", "Held-out source"), ("test_bnadapt", "Held-out source, batch-norm adapted"),
                         ("test_only", "Test-only sources"), ("test_only_bnadapt", "Test-only sources, batch-norm adapted")):
        groups: dict[str, dict[str, dict]] = {}
        for run, rep in reports.items():
            for key, res in rep["results"].items():
                if key.split("/")[0] == split:
                    name = "held-out" if split.startswith("test") and not split.startswith("test_only") else key.split("/")[1]
                    groups.setdefault(name, {})[f"{run} ({key.split('/')[1]})" if name == "held-out" else run] = rows_for(res)
        for name, per_fold in groups.items():
            text, summary = table(f"{title}: {name}" if name != "held-out" else title, per_fold)
            print(text, end="\n\n")
            sections[f"{split}/{name}"] = summary
    thresholds = {run: rep["thresholds_from_validation"] for run, rep in reports.items()}
    print("### Thresholds fitted on validation", "", json.dumps(thresholds, indent=1), sep="\n")
    if a.out:
        a.out.write_text(json.dumps({"sections": sections, "thresholds": thresholds}, indent=1, default=float))


if __name__ == "__main__":
    main()
