#!/usr/bin/env python3
"""Fit the FIT change covariance, execute matched native services, or summarize existing trajectories."""

import argparse
import json
import sys
from pathlib import Path
from time import perf_counter, time_ns

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / folder) for folder in ("src", "Case_ThermalChannel/src")]

import torch
from channelthermal.inverse.response_assessment import Assessment, read_bundle
from channelthermal.inverse.response_bank import ResponseBank
from channelthermal.inverse.response_model import load_response
from channelthermal.inverse.response_motion import fit_response_covariance
from channelthermal.inverse.transport_controls import load_direct_control
from channelthermal.inverse.transport_data import TransportData
from channelthermal.inverse.transport_panels import prepare_panels
from channelthermal.inverse.transport_reader import TransportReader

from honf_inverse_core.assembly.response_covariance import ChangeCovariance
from honf_runtime.devices import resolve_device
from honf_runtime.run_store import atomic_write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("covariance")
    assess = commands.add_parser("assess")
    summary = commands.add_parser("summarize")
    build.add_argument("--bank", type=Path, required=True)
    for item in (build, assess, summary):
        item.add_argument("--output", type=Path, required=True)
    for item in (assess, summary):
        for flag in ("round1-root", "round2-support", "round3-root"):
            item.add_argument("--" + flag, type=Path, required=True)
    for flag in ("teacher", "covariance"):
        assess.add_argument("--" + flag, type=Path, required=True)
    assess.add_argument("--checkpoint", type=Path, nargs="+", required=True)
    assess.add_argument("--device", default="cpu")
    assess.add_argument("--shard", type=int, default=0)
    assess.add_argument("--shards", type=int, default=1)
    assess.add_argument("--technical", action="store_true")
    assess.add_argument("--finite", action="store_true")
    assess.add_argument("--reserved", action="store_true")
    summary.add_argument("--assessment", type=Path, nargs="+", required=True)
    summary.add_argument("--round4-assessment", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    began = perf_counter()
    if args.command == "covariance":
        covariance = fit_response_covariance(ResponseBank.load(args.bank))
        atomic_write_json(args.output, covariance.to_record())
        print(covariance.bases, covariance.edits, flush=True)
        return
    data = TransportData(args.round1_root, args.round2_support, args.round3_root)
    panels = prepare_panels(data)
    if args.command == "summarize":
        from channelthermal.inverse.response_service import summarize_services

        rows = [
            item
            for path in args.assessment
            for bundle in sorted(path.glob("*/*.json.gz"))
            for item in read_bundle(bundle)
        ]
        result = summarize_services(rows, data, panels, args.round4_assessment)
        atomic_write_json(args.output, result)
        print(f"Summarized {len(rows)} measured services")
        return
    device = resolve_device(args.device)
    models = [
        load_response(path, args.round1_root, device, expected_epoch=None if args.technical else 1000)
        for path in args.checkpoint
    ]
    direct = load_direct_control(
        args.round1_root,
        args.round3_root / "runs/ThermalChannel/Balanced_Field_Assembly/checkpoints/epoch_1000.pt",
        device=device,
    )
    covariance = ChangeCovariance.from_record(json.loads(args.covariance.read_text()))
    reader = TransportReader(args.round1_root, args.teacher, device=device)
    for model in models:
        if model.normalization["teacher"] != reader.identity:
            raise ValueError("Response and verification teachers differ")
    setup = perf_counter() - began
    run = Assessment(reader, direct, models, covariance, args.output)
    receipt = run.run(
        panels,
        shard=args.shard,
        shards=args.shards,
        reserved=args.reserved,
        technical=args.technical,
        finite=args.finite,
    )
    receipt.update(
        setup_seconds=setup,
        checkpoints=[str(p) for p in args.checkpoint],
        torch=str(torch.__version__),
        command=[sys.executable, *sys.argv],
    )
    atomic_write_json(args.output / f"work_{args.shard}_{time_ns()}.json", receipt)
    print(json.dumps(receipt), flush=True)


if __name__ == "__main__":
    main()
