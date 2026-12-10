"""Leave-one-source-out folds and group-safe validation splits.

Protocol (fixed before any test image is scored):

* Fold k holds out every image of LOSO source k as the unseen-site test set. The
  model never sees that source during training, model choice or threshold setting,
  which is the deployment situation at a new clinic. This is the leave-one-domain-out
  protocol of domain generalisation benchmarks (Gulrajani and Lopez-Paz, ICLR 2021).
* From the remaining sources, a fixed fraction of groups (patients, slides or
  photographs) goes to validation. Assignment is a hash of the group id, so it does
  not depend on file order and never splits a group.
* Test-only sources (the Nigerian hold-outs) are scored once per fold and are never
  used for training or for any choice.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass


@dataclass(frozen=True)
class Fold:
    held_out: str
    train_sources: tuple[str, ...]
    test_only: tuple[str, ...]


def make_folds(loso: list[str], test_only: list[str]) -> list[Fold]:
    if len(loso) < 3:
        raise ValueError("leave-one-source-out needs at least three sources")
    return [Fold(k, tuple(s for s in loso if s != k), tuple(test_only)) for k in loso]


def fold_for(held_out: str, loso=None) -> Fold:
    """The fold that holds out ``held_out``; ``"none"`` trains on every source (final model).

    ``loso`` lists the leave-one-source-out sources of the run; by default all
    box-labelled sources in the registry.
    """
    from . import sources as S

    loso = list(loso) if loso else S.loso_keys()
    unknown = [k for k in loso if k not in S.loso_keys()]
    if unknown:
        raise ValueError(f"not leave-one-source-out sources: {unknown}")
    if held_out == "none":
        return Fold("none", tuple(loso), tuple(S.test_keys()))
    return {f.held_out: f for f in make_folds(loso, S.test_keys())}[held_out]


def in_validation(group_id: str, fraction: float, seed: int = 0) -> bool:
    """Deterministic group assignment: the same group always lands on the same side."""
    if not 0.0 < fraction < 1.0:
        raise ValueError("fraction must be between 0 and 1")
    digest = hashlib.sha256(f"{seed}:{group_id}".encode()).digest()
    return int.from_bytes(digest[:8], "big") / 2 ** 64 < fraction


def split_images(images: list[dict], fold: Fold, val_fraction: float = 0.15, seed: int = 0) -> dict[str, list[dict]]:
    """Partition COCO image records for one fold into train, val, test and test_only."""
    out = {"train": [], "val": [], "test": [], "test_only": []}
    for im in images:
        src = im["source"]
        if src == fold.held_out:
            out["test"].append(im)
        elif src in fold.test_only:
            out["test_only"].append(im)
        elif src in fold.train_sources:
            out["val" if in_validation(im["group_id"], val_fraction, seed) else "train"].append(im)
    check_disjoint(out)
    return out


def check_disjoint(parts: dict[str, list[dict]]) -> None:
    """Fail loudly if any group appears in two partitions."""
    seen: dict[str, str] = {}
    for name, ims in parts.items():
        for im in ims:
            g = im["group_id"]
            if seen.setdefault(g, name) != name:
                raise AssertionError(f"group {g} is in both {seen[g]} and {name}")
