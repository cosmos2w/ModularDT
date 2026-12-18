#!/usr/bin/env python3
"""Assess raw Round 7 checkpoints on the fixed FIT and internal action bank."""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / folder) for folder in ("src", "Case_ThermalChannel/src")]

import torch

from channelthermal.inverse.multiregion_diagnostics import EPOCHS, PANELS, run_diagnostics
from honf_inverse_core.assembly.multiregion_fit import SEEDS
from honf_inverse_core.assembly.multiregion_network import CONFIGURATIONS
from honf_runtime.devices import resolve_device


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bank", type=Path, required=True)
    parser.add_argument("--runs-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--configuration", action="append", choices=CONFIGURATIONS)
    parser.add_argument("--seed", action="append", type=int, choices=SEEDS)
    parser.add_argument("--epoch", action="append", type=int, choices=EPOCHS)
    parser.add_argument("--panel", action="append", choices=PANELS)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args(argv)
    if args.batch_size <= 0:
        parser.error("--batch-size must be positive")
    torch.set_num_threads(1)
    result = run_diagnostics(
        bank=args.bank, runs_root=args.runs_root, output=args.output,
        configurations=tuple(dict.fromkeys(args.configuration or CONFIGURATIONS)), seeds=tuple(dict.fromkeys(args.seed or SEEDS)),
        epochs=tuple(dict.fromkeys(args.epoch or EPOCHS)), panels=tuple(dict.fromkeys(args.panel or PANELS[:2])),
        device=resolve_device(args.device), batch_size=args.batch_size,
    )
    measured = sum(item["status"] == "measured" for item in result["results"])
    print(json.dumps(dict(
        measured=measured, unavailable=len(result["results"]) - measured,
        evidence=str(args.output / "diagnostics.json"), elapsed_seconds=result["elapsed_seconds"],
    ), allow_nan=False))


if __name__ == "__main__":
    main()
