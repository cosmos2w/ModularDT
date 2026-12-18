#!/usr/bin/env python3
"""Plan Round 7 Thermal layouts in physical units without evaluating a model."""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / folder) for folder in ("src", "Case_ThermalChannel/src")]

from channelthermal.inverse.multiregion_bank import build_plan


def _write_json(path, payload):
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(payload, stream, allow_nan=False, separators=(",", ":"))
        stream.write("\n")
    temporary.replace(path)


def _plan(args):
    if args.output.exists():
        raise FileExistsError(args.output)
    plan = build_plan(args.round6_root, workers=args.workers)
    args.output.mkdir(parents=True)
    _write_json(args.output / "cases.json", plan["cases"])
    _write_json(args.output / "bank_plan.json", plan)
    _write_json(args.output / "summary.json", plan["work"])
    print(json.dumps(plan["work"], sort_keys=True), flush=True)


def _visit(args):
    import torch
    from channelthermal.inverse.multiregion_visits import collect_visits
    from honf_runtime.devices import resolve_device

    torch.set_num_threads(1)
    result = collect_visits(
        args.plan, args.output, args.ledger, device=resolve_device(args.device),
        batch_size=args.batch_size, quota=args.quota,
    )
    print(json.dumps(result, sort_keys=True), flush=True)


def _ingest(args):
    from channelthermal.inverse.multiregion_visits import ingest_visits

    result = ingest_visits(args.plan, args.transcripts, args.output)
    print(json.dumps(result, sort_keys=True), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    planning = commands.add_parser("plan", help="Plan FIT physical layouts and exact directed actions")
    planning.add_argument("--round6-root", type=Path, required=True)
    planning.add_argument("--output", type=Path, required=True)
    planning.add_argument("--workers", type=int, default=1)
    planning.set_defaults(run=_plan)
    visiting = commands.add_parser("visit", help="Observe shared training paths from the frozen R6 policy")
    visiting.add_argument("--plan", type=Path, required=True)
    visiting.add_argument("--output", type=Path, required=True)
    visiting.add_argument("--ledger", type=Path, required=True)
    visiting.add_argument("--quota", type=int, default=3500)
    visiting.add_argument("--device", default="cpu")
    visiting.add_argument("--batch-size", type=int, default=4)
    visiting.set_defaults(run=_visit)
    ingest = commands.add_parser("ingest-visits", help="Join recorded visit paths with the original bank")
    ingest.add_argument("--plan", type=Path, required=True)
    ingest.add_argument("--transcripts", type=Path, required=True)
    ingest.add_argument("--output", type=Path, required=True)
    ingest.set_defaults(run=_ingest)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
