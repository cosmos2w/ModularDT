#!/usr/bin/env python3
"""Prepare matched public panels or score one scheduled inverse milestone on CPU."""

import argparse
import json
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(PROJECT / path) for path in ("src", "Case_ThermalChannel/src")]

from channelthermal.inverse.constrained_assessment import assess, collect_results
from channelthermal.inverse.constrained_panels import prepare_panels
from channelthermal.inverse.local_assembly_data import LocalAssemblyProvider


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--round-root", type=Path, required=True)
    parser.add_argument("--round1-root", type=Path, required=True)
    parser.add_argument("--round2-root", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=6)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--prepare", action="store_true")
    action.add_argument("--summarize", action="store_true", help="Reduce the recorded terminal panels offline")
    action.add_argument("--epoch", type=int, choices=(100, 500, 1000))
    args = parser.parse_args()
    if args.prepare:
        provider = LocalAssemblyProvider(args.round1_root, args.round2_root / "support")
        prepare_panels(
            provider,
            args.round2_root / "assessment/epoch_1000",
            args.round_root / "support",
            args.round_root / "assessment",
        )
    elif args.summarize:
        from channelthermal.inverse.constrained_metrics import summarize_comparisons
        from honf_runtime.training_output import _atomic_json

        panel, records = collect_results(args.round_root, args.round1_root, args.round2_root, 1000)
        _atomic_json(args.round_root / "assessment/epoch_1000/paired.json", summarize_comparisons(panel, records))
    else:
        receipt = assess(args.round_root, args.round1_root, args.round2_root, args.epoch, args.workers)
        print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
