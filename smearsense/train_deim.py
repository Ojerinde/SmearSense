"""Run DEIM's own train.py with the SmearSense plug-in registered.

    python -m smearsense.train_deim --deim <DEIM repo> -c config.yml -t coco_checkpoint.pth --use-amp --seed 0
    torchrun --nproc_per_node=2 -m smearsense.train_deim --deim <DEIM repo> -c config.yml ...

Every argument after ``--deim <path>`` goes to DEIM's train.py unchanged.
"""
from __future__ import annotations

import runpy
import sys
from pathlib import Path


def main() -> None:
    argv = sys.argv[1:]
    if len(argv) < 2 or argv[0] != "--deim":
        raise SystemExit("usage: python -m smearsense.train_deim --deim <DEIM repo> <train.py arguments>")
    deim = Path(argv[1]).resolve()
    sys.path.insert(0, str(deim))
    import engine  # noqa: F401  DEIM's registry must exist before the plug-in registers into it
    from . import deim_plugin  # noqa: F401
    sys.argv = [str(deim / "train.py"), *argv[2:]]
    runpy.run_path(str(deim / "train.py"), run_name="__main__")


if __name__ == "__main__":
    main()
