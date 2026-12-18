#!/usr/bin/env python3
"""Fit Thermal multi-region design weights or print the campaign dependencies."""

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / folder) for folder in ("src", "Case_ThermalChannel/src")]
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch

from channelthermal.inverse.multiregion_train import CONFIGURATIONS, SEEDS, campaign_schedule, train_multiregion
from honf_runtime.devices import resolve_device


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    parser = argparse.ArgumentParser(description=__doc__)
    if argv[:1] == ["schedule"]:
        parser.add_argument("--runs-root", required=True, type=Path)
        args = parser.parse_args(argv[1:])
        print(json.dumps(campaign_schedule(args.runs_root), indent=2, allow_nan=False))
        return

    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--bank", type=Path)
    parser.add_argument("--configuration", choices=CONFIGURATIONS)
    parser.add_argument("--seed", type=int, choices=SEEDS)
    parser.add_argument("--parents-root", type=Path)
    parser.add_argument("--parent", action="append", default=[], metavar="CONFIGURATION=CHECKPOINT")
    parser.add_argument("--stop-epoch", "--stop-after", dest="stop_after", type=int)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--technical", action="store_true")
    parser.add_argument("--no-progress", dest="disable_progress", action="store_true")
    args = parser.parse_args(argv)
    parents = {}
    for item in args.parent:
        name, sep, checkpoint = item.partition("=")
        if not sep or not name or not checkpoint or name in parents:
            parser.error(f"Expected one CONFIGURATION=CHECKPOINT per parent, got {item!r}")
        parents[name] = Path(checkpoint)
    del args.parent
    torch.set_num_threads(1)
    args.device = resolve_device(args.device)
    print(json.dumps(train_multiregion(**vars(args), parents=parents), allow_nan=False))


if __name__ == "__main__":
    main()
