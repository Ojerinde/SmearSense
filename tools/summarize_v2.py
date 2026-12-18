"""Tables of docs/PROTOCOL_V2.md outcomes for docs/RESULTS.md, read from the score files.

    python tools/summarize_v2.py --v1 build/scores_kaggle/scores --rule-v2 build/scores_v1model-v2rule/scores \
        --scaled build/scores_v1-scaled/scores --scale-logs build/scale_out/*/fold-*/SCALE_LOG.json \
        --runs build/scores_local --bowen-run v1

``--runs`` holds <run>/rule-<rule>/<fold>.json for run 1 (v1) and run 2 (v2), and <run>/scaled/<fold>.json
for the recipe criterion 2 picks.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from criterion2 import evaluate

FOLDS = [("fold-colombia-ins", "colombia_ins", "Colombia"), ("fold-lacuna-ghana", "lacuna_ghana", "Ghana"),
         ("fold-nlm-bangladesh", "nlm_bangladesh", "NLM"), ("fold-shaka-tanzania", "shaka_tanzania", "Shaka")]
NM = "test_only/nmaist_tanzania"
BOWEN = "test_only/bowen_nigeria"


def ci(m: dict | None) -> str:
    if not m:
        return "not scored"
    return f"{m['value']:.2f} ({m['ci95'][0]:.2f} to {m['ci95'][1]:.2f})"


def mean_range(ms: list[dict | None]) -> list[str]:
    v = [m["value"] for m in ms if m]
    return [f"{sum(v) / len(v):.2f}", f"{min(v):.2f} to {max(v):.2f}"] if len(v) == len(ms) else ["", ""]


def load(folder: Path, run: str, suffix: str) -> dict:
    return json.loads((folder / f"{run}{suffix}.json").read_text())["results"]


def table(rows: list[tuple[str, list]], head: list[str]) -> str:
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    out += ["| " + " | ".join([name] + cells) + " |" for name, cells in rows]
    return "\n".join(out)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--v1", type=Path, required=True)
    ap.add_argument("--rule-v2", type=Path, required=True)
    ap.add_argument("--scaled", type=Path, required=True)
    ap.add_argument("--scale-logs", type=Path, nargs="+", required=True)
    ap.add_argument("--runs", type=Path, help="local scores of run 1 and run 2 (change B) and of the chosen recipe")
    ap.add_argument("--bowen-run", choices=["v1", "v2"], help="recipe picked by criterion 2, scored on Bowen")
    a = ap.parse_args(argv)

    # change A: the v1 models under rule v2, on the primary sets with publisher or full-annotation negatives
    rows = []
    for key, name in [("test/nlm_bangladesh", "NLM held out"), ("test/colombia_ins", "Colombia held out")]:
        run = next(r for r, s, _ in FOLDS if key.endswith(s))
        v1, v2 = load(a.v1, run, "").get(key), load(a.rule_v2, run, ".v2").get(key)
        for metric in ("specificity", "auc"):
            rows.append((f"{name}, {metric}", [ci(v1.get(metric)), ci(v2.get(metric))]))
    for metric in ("specificity", "auc"):
        v1 = [load(a.v1, r, "").get(NM, {}).get(metric) for r, _, _ in FOLDS]
        v2 = [load(a.rule_v2, r, ".v2").get(NM, {}).get(metric) for r, _, _ in FOLDS]
        rows.append((f"NM-AIST, {metric}, mean of 4 models (range)",
                     [f"{mean_range(v1)[0]} ({mean_range(v1)[1]})", f"{mean_range(v2)[0]} ({mean_range(v2)[1]})"]))
    print("### Change A on the v1 models\n")
    print(table(rows, ["Set and metric", "v1 rule", "Rule v2 (blank limit)"]))

    # change C: factors
    print("\n### Factors chosen by change C\n")
    logs = {json.loads(f.read_text())["held_out"]: json.loads(f.read_text()) for f in a.scale_logs}
    rows = []
    for run, src, name in FOLDS:
        log = logs[src]
        rng = log["reference"]["range_px"]
        for key, c in log["calibration"].items():
            p1 = c["probe"]["1.0000"]
            pf = c["probe"][f"{c['factor']:.4f}"]
            cells = [key.split("/")[1], f"{rng[0]:.0f} to {rng[1]:.0f}",
                     f"{p1['white_cells']}, {p1['median_side_px']:.0f}",
                     f"×{c['factor']:.3g}", f"{pf['white_cells']}, {pf['median_side_px']:.0f}"]
            rows.append((f"Trained without {name}", cells))
    print(table(rows, ["Model", "Source", "Validated white cell range (px)", "At ×1: cells, median px", "Factor",
                       "At factor: cells, median px"]))

    # change C on NM-AIST
    print("\n### NM-AIST with change C (exploratory)\n")
    head = ["Metric"] + [f"Trained without {n}" for _, _, n in FOLDS] + ["Mean", "Range"]
    rows = []
    res = {r: load(a.scaled, r, ".scaled").get(NM, {}) for r, _, _ in FOLDS}
    for metric, label in [("sensitivity", "Sensitivity"), ("specificity", "Specificity"), ("auc", "AUC")]:
        ms = [res[r].get(metric) for r, _, _ in FOLDS]
        rows.append((label, [ci(m) for m in ms] + mean_range(ms)))
    ece = [res[r]["calibration"]["ece"] for r, _, _ in FOLDS]
    rows.append(("Calibration error (ECE)", [f"{e:.2f}" for e in ece] +
                 [f"{sum(ece) / 4:.2f}", f"{min(ece):.2f} to {max(ece):.2f}"]))
    for metric, label in [("rate", "Referred to a microscopist"),
                          ("missed_not_referred", "Infected, called negative, not referred")]:
        ms = [res[r]["referral"].get(metric) for r, _, _ in FOLDS]
        rows.append((label, [ci(m) for m in ms] + mean_range(ms)))
    print(table(rows, head))
    if a.runs:
        change_b(a.runs)
        mixstyle_models(a.runs)
    if a.runs and a.bowen_run:
        bowen(a.runs / a.bowen_run / "scaled")


def change_b(runs: Path) -> None:
    print("\n### Change B: MixStyle, run 1 against run 2 (AUC)\n")
    sets = [("NLM held out", "fold-nlm-bangladesh", "test/nlm_bangladesh"),
            ("Colombia held out", "fold-colombia-ins", "test/colombia_ins")]
    sets += [(f"NM-AIST, trained without {name}", run, NM) for run, _, name in FOLDS]
    rows = []
    for label, run, key in sets:
        rows.append((label, [ci(load(runs / arm / f"rule-{rule}", run, "").get(key, {}).get("auc"))
                             for rule in ("v1", "v2") for arm in ("v1", "v2")]))
    verdicts = {rule: evaluate(runs / "v1" / f"rule-{rule}", runs / "v2" / f"rule-{rule}")["mean"]
                for rule in ("v1", "v2")}
    rows.append(("Mean over primary sets", [f"{verdicts[rule][arm]:.2f}" for rule in ("v1", "v2")
                                            for arm in ("run1", "run2")]))
    print(table(rows, ["Set", "Run 1, v1 rule", "Run 2, v1 rule", "Run 1, rule v2", "Run 2, rule v2"]))
    for rule, v in verdicts.items():
        print(f"\nRule {rule}: run 2 minus run 1 {v['difference']:+.3f} "
              f"(95% paired interval {v['ci95'][0]:+.3f} to {v['ci95'][1]:+.3f}); "
              f"criterion 2 {'met' if v['change_b_helps'] else 'not met'}.")
    rows = []
    for run, src, name in FOLDS:
        if src in ("lacuna_ghana", "shaka_tanzania"):
            rows.append((f"{name} held out", [ci(load(runs / arm / "rule-v1", run, "").get(f"test/{src}", {})
                                                 .get("sensitivity")) for arm in ("v1", "v2")]))
    print("\nSensitivity where every unit is infected, v1 rule:\n")
    print(table(rows, ["Set", "Run 1", "Run 2"]))


def mixstyle_models(runs: Path) -> None:
    """The MixStyle models in the layout of the primary tables: held-out sources, then NM-AIST with change C."""
    head = ["Metric"] + [f"{n} held out" for _, _, n in FOLDS]
    held = {src: load(runs / "v2" / "rule-v1", run, "")[f"test/{src}"] for run, src, _ in FOLDS}
    rows = []
    for label, get in [("Sensitivity", lambda r: r.get("sensitivity")), ("Specificity", lambda r: r.get("specificity")),
                       ("AUC", lambda r: r.get("auc")), ("Parasite F1", lambda r: r["parasite_objects"]["f1"]),
                       ("White blood cell F1", lambda r: r["wbc_objects"]["f1"])]:
        rows.append((label, [ci(get(held[src])) for _, src, _ in FOLDS]))
    print("\n### MixStyle models: held-out source\n")
    print(table(rows, head))

    print("\n### MixStyle models: NM-AIST before and after change C\n")
    head = ["Metric", "Arm"] + [f"Trained without {n}" for _, _, n in FOLDS] + ["Mean"]
    arms = [("Original scale", runs / "v2" / "rule-v1"), ("With change C", runs / "v2" / "scaled")]
    rows = []
    for metric, label in [("sensitivity", "Sensitivity"), ("specificity", "Specificity"), ("auc", "AUC")]:
        for arm, folder in arms:
            ms = [load(folder, run, "")[NM][metric] for run, _, _ in FOLDS]
            rows.append((label, [arm] + [ci(m) for m in ms] + [f"{sum(m['value'] for m in ms) / len(ms):.2f}"]))
    print(table(rows, head))


def bowen(scaled: Path) -> None:
    print("\n### Bowen Nigeria, confirmatory\n")
    res = {r: load(scaled, r, "")[BOWEN] for r, _, _ in FOLDS}
    head = ["Metric"] + [f"Trained without {n}" for _, _, n in FOLDS] + ["Mean", "Range"]
    rows = []
    for metric, label in [("sensitivity", "Sensitivity"), ("specificity", "Specificity"), ("auc", "AUC")]:
        ms = [res[r].get(metric) for r, _, _ in FOLDS]
        rows.append((label, [ci(m) for m in ms] + mean_range(ms)))
    for metric, label in [("rate", "Referred to a microscopist"),
                          ("missed_not_referred", "Infected, called negative, not referred")]:
        ms = [res[r]["referral"].get(metric) for r, _, _ in FOLDS]
        rows.append((label, [ci(m) for m in ms] + mean_range(ms)))
    n = res[FOLDS[0][0]]
    print(f"{n['positive_groups']} infected and {n['negative_groups']} uninfected images.\n")
    print(table(rows, head))


if __name__ == "__main__":
    main()
