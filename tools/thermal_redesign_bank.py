#!/usr/bin/env python3
"""Plan and materialize the shared Round 6 Thermal FIT bank."""

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / folder) for folder in ("src", "Case_ThermalChannel/src")]

from channelthermal.inverse.redesign_bank_plan import build_plan

from honf_runtime.run_store import atomic_write_json


def _plan(args):
    destination = args.output
    if destination.exists():
        raise ValueError(f"The plan output already exists at {destination}")
    if destination.resolve().is_relative_to(args.audit_inputs.resolve().parent):
        raise ValueError("Write the development plan outside the read-only physical audit")
    plan = build_plan(args.round5_root, args.round1_root, args.audit_inputs,
                      max_edited=args.max_edited, max_physical=args.max_physical,
                      technical_roots=args.technical_roots)
    destination.mkdir(parents=True)
    atomic_write_json(destination / "bank_plan.json", plan)
    atomic_write_json(destination / "cases.json", plan["cases"])
    print(json.dumps(plan["work"], sort_keys=True), flush=True)


def _capture(args):
    import torch
    from channelthermal.inverse.redesign_bank_capture import capture_bank
    from channelthermal.inverse.redesign_bank_plan import read_json
    from channelthermal.inverse.transport_reader import TransportReader

    from honf_runtime.devices import resolve_device

    if min(args.batch_size, args.cpu_threads, args.max_reads) < 1:
        raise ValueError("Teacher batch size, CPU threads and read budget must be positive")
    teacher = read_json(args.plan)
    torch.set_num_threads(args.cpu_threads)
    reader = TransportReader(teacher["round1"], args.teacher or teacher["teacher"]["checkpoint"],
                             device=resolve_device(args.device))
    receipt = capture_bank(args.plan, args.output, reader, physical=args.physical,
                           batch_size=args.batch_size, max_reads=args.max_reads, resume=args.resume)
    print(json.dumps(receipt, sort_keys=True), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="command", required=True)
    planning = subcommands.add_parser("plan", help="Freeze action and simulation inputs without querying a model")
    planning.add_argument("--round5-root", type=Path, required=True)
    planning.add_argument("--round1-root", type=Path, required=True)
    planning.add_argument("--audit-inputs", type=Path, required=True, help="Use only the audit cases.json input list")
    planning.add_argument("--output", type=Path, required=True)
    planning.add_argument("--max-edited", type=int, default=16_400)
    planning.add_argument("--max-physical", type=int, default=8_000)
    planning.add_argument("--technical-roots", type=int)
    planning.set_defaults(run=_plan)
    capture = subcommands.add_parser("capture", help="Capture fresh matched field and member observations")
    capture.add_argument("--plan", type=Path, required=True)
    capture.add_argument("--output", type=Path, required=True)
    capture.add_argument("--physical", type=Path, help="Independent development HDF5, joined when reading the bank")
    capture.add_argument("--teacher", type=Path, help="Defaults to the protected teacher in the plan")
    capture.add_argument("--device", default="cpu")
    capture.add_argument("--batch-size", type=int, default=32)
    capture.add_argument("--cpu-threads", type=int, default=1)
    capture.add_argument("--max-reads", type=int, default=45_000)
    capture.add_argument("--resume", action="store_true")
    capture.set_defaults(run=_capture)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
