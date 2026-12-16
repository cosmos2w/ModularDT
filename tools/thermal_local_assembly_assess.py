#!/usr/bin/env python3
"""Record and replay the fixed Thermal Round-2 assessment panels."""

import argparse
import json
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(PROJECT / path) for path in ("src", "Case_ThermalChannel/src")]

import torch
from channelthermal.inverse.local_assembly_panels import run_assessment


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--round1-root", type=Path, required=True, help="Frozen factual bank and native teacher")
    parser.add_argument("--support-root", type=Path, required=True, help="Round-2 membership and private schedule")
    parser.add_argument("--output", type=Path, required=True, help="Round-2 evidence directory for this epoch")
    parser.add_argument("--milestone", type=int, choices=(100, 500, 1000), required=True)
    parser.add_argument("--checkpoint", type=Path, action="append", default=[])
    parser.add_argument("--workers", type=int, default=4, help="One native CPU reader per worker")
    parser.add_argument("--device", default="cpu", help="Device for the generator only")
    parser.add_argument("--controls", action="store_true", help="Run the once-only base and witness controls")
    parser.add_argument("--combine-only", action="store_true", help="Rebuild the shared summary from saved scores")
    args = parser.parse_args()
    if args.workers < 1 or (args.controls and args.milestone != 1000):
        parser.error("Use at least one worker and run the fixed controls with --milestone 1000")
    if not (args.checkpoint or args.controls or args.combine_only):
        parser.error("Supply --checkpoint, --controls, or --combine-only")
    if args.combine_only and (args.checkpoint or args.controls):
        parser.error("Combine saved scores with --combine-only as a separate command")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    result = run_assessment(
        args.round1_root,
        args.support_root,
        args.output,
        args.milestone,
        args.checkpoint,
        workers=args.workers,
        device=args.device,
        controls=args.controls,
        combine_only=args.combine_only,
    )
    print(
        json.dumps(
            {
                "epoch": args.milestone,
                "elapsed_seconds": result["command_elapsed_seconds"],
                "summary": str(args.output / "summary.json"),
                "models": list(result["models"]),
                "controls": bool(result["controls"]),
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
