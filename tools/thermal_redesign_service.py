#!/usr/bin/env python3
"""Run Thermal Round 6 FIT services, qualify public reads, or estimate a held path margin."""

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path
from time import perf_counter, time_ns

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / folder) for folder in ("src", "Case_ThermalChannel/src")]

import torch
from channelthermal.inverse.redesign_service import (
    ServiceConfiguration,
    ServiceReader,
    ServiceRequest,
    calibration_coverage,
    calibration_paths,
    run_services,
)
from channelthermal.inverse.redesign_service_reading import ReadTicket, qualify_public_reads
from channelthermal.inverse.response_assessment import _write_bundle, read_bundle
from channelthermal.inverse.response_inference import repair_service
from channelthermal.inverse.response_model import load_response
from channelthermal.inverse.rollout_service import rollout_draw
from channelthermal.inverse.rollout_service_assessment import load_tasks
from channelthermal.inverse.transport_controls import load_direct_control
from channelthermal.inverse.transport_geometry import TransportGeometry
from channelthermal.inverse.transport_panels import AssessmentRequest
from channelthermal.inverse.transport_reader import TransportReader

from honf_runtime.devices import resolve_device
from honf_runtime.run_store import atomic_write_json


class ProtectedFitRequest(AssessmentRequest):
    def stream_seeds(self, draw=0):
        seeds = super().stream_seeds(draw)
        return seeds if draw else (self.seed_entropy[:-1], *seeds[1:])


def _parser():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("run", "qualify"):
        command = commands.add_parser(name)
        for flag in ("round1-root", "parent", "teacher", "panel", "output"):
            command.add_argument("--" + flag, type=Path, required=True)
        command.add_argument("--request-id", nargs="+")
        command.add_argument("--batch-size", type=int, default=2)
        command.add_argument("--device", default="cpu")
        command.add_argument("--ledger", type=Path, required=True)
        command.add_argument("--read-quota", type=int, required=True)
    run = commands.choices["run"]
    run.add_argument("--redesign-checkpoint", type=Path)
    run.add_argument("--balanced-checkpoint", type=Path)
    run.add_argument("--configuration", type=Path, help="JSON object of ServiceConfiguration options")
    run.add_argument("--data-role", choices=("learning", "calibration", "terminal"), default="terminal")
    run.add_argument("--stream-entropy", type=int, default=20261217)
    run.add_argument("--read-mode", choices=("authoritative_dense", "batched_dense"), default="authoritative_dense")
    run.add_argument("--legacy-rollout", action="store_true")
    run.add_argument("--legacy-child", type=Path)
    run.add_argument("--legacy-repair", action="store_true")
    run.add_argument("--include-counterparts", action="store_true")
    run.add_argument("--round2-support", type=Path)
    calibrate = commands.add_parser("calibrate")
    calibrate.add_argument("--records", type=Path, required=True, help="Output directory of an untruncated run")
    calibrate.add_argument("--physical-values", type=Path, required=True, help="JSON rows with request_id, read and values")
    calibrate.add_argument("--output", type=Path, required=True)
    calibrate.add_argument("--corrected", action="store_true")
    calibrate.add_argument("--coverage-margin", type=float)
    return parser


def _service_items(tasks, parent, args):
    return [
        ServiceRequest(
            TransportGeometry.from_request(parent.observations.compiler, task.request), task.seeds(args.stream_entropy),
            task.raw, task.start, task.request_id, args.data_role,
        )
        for task in tasks
    ]


def _run(args, tasks, parent, reader, device):
    config = ServiceConfiguration(**(json.loads(args.configuration.read_text()) if args.configuration else {}))
    model = None
    if args.redesign_checkpoint:
        from channelthermal.inverse.redesign_train import load_redesign_predictor

        model = load_redesign_predictor(args.redesign_checkpoint, device=device)
    balanced = load_direct_control(args.round1_root, args.balanced_checkpoint, device=device) if args.balanced_checkpoint else None
    lookup = None
    if config.source_policy == "lookup":
        from channelthermal.inverse.redesign_service_lookup import MeasuredFitLookup

        if args.round2_support is None:
            raise ValueError("Measured FIT retrieval requires --round2-support")
        lookup = MeasuredFitLookup(args.round1_root, args.round2_support, parent.observations.compiler).answers
    child = None
    if args.legacy_child:
        from channelthermal.inverse.rollout_train import load_child

        child = load_child(args.legacy_child, parent, expected_epoch=1000)
    if args.legacy_repair and balanced is None:
        raise ValueError("The historical four-plus-one service requires the protected Balanced checkpoint")
    if (args.legacy_rollout and config.read_limit > 9) or (args.legacy_rollout and args.legacy_repair):
        raise ValueError("Use at most nine reads for an original rollout, or a separate four-plus-one invocation")

    items = _service_items(tasks, parent, args)
    launch = {
        "configuration": asdict(config), "checkpoint": None if args.redesign_checkpoint is None else str(args.redesign_checkpoint),
        "parent": str(args.parent), "teacher": str(args.teacher), "reader_mode": args.read_mode,
        "balanced_checkpoint": None if args.balanced_checkpoint is None else str(args.balanced_checkpoint),
        "legacy_rollout": args.legacy_rollout, "legacy_child": None if args.legacy_child is None else str(args.legacy_child),
        "legacy_repair": args.legacy_repair, "data_role": args.data_role, "stream_entropy": args.stream_entropy,
        "panel": str(args.panel), "request_ids": [item.request_id for item in items],
    }
    args.output.mkdir(parents=True, exist_ok=True)
    saved = args.output / "launch.json"
    # JSON normalizes tuple/list syntax without changing a saved scientific option.
    if saved.exists() and json.loads(saved.read_text()) != json.loads(json.dumps(launch)):
        raise ValueError("Existing service records describe a different requested run")
    if not saved.exists():
        atomic_write_json(saved, launch)

    def path(item):
        return args.output / "requests" / f"{item.request_id}.json.gz"

    pairs = [(task, item) for task, item in zip(tasks, items, strict=True) if not path(item).exists()]
    for offset in range(0, len(pairs), args.batch_size):
        work = pairs[offset : offset+args.batch_size]
        compared = [item for _, item in work]
        if args.legacy_rollout or args.legacy_repair:
            records = []
            for task, item in work:
                reader.task = item.request_id
                if args.legacy_repair:
                    public = ProtectedFitRequest(task.request_id, task.request, (*task.source_entropy, 0))
                    row = repair_service(balanced, parent, reader, public)
                else:
                    row = rollout_draw(
                        parent, reader, item.geometry, item.seeds, raw=item.raw, expected_start=item.expected_start,
                        response=child, read_limit=config.read_limit,
                    )
                records.append(dict(row, request_id=item.request_id, historical=True))
        else:
            records = run_services(parent, reader, compared, model=model, configuration=config,
                                   balanced=balanced, lookup=lookup, batch_size=args.batch_size)
        for (task, item), row in zip(work, records, strict=True):
            _write_bundle(path(item), [dict(row, side=task.side, pair=task.base_id)])
    return {"requests": len(items), "new_requests": len(pairs), "device": str(device)}


def main():
    parser = _parser()
    args = parser.parse_args()
    if "validation" in args.output.resolve().parts:
        parser.error("Write Round 6 service records outside the historical validation directory")
    if args.command == "calibrate":
        rows = [row for path in sorted((args.records / "requests").glob("*.json.gz")) for row in read_bundle(path)]
        physical = {
            (item["request_id"], item["read"]): item["values"]
            for item in json.loads(args.physical_values.read_text())
        }
        result = calibration_paths(rows, physical, corrected=args.corrected)
        if args.coverage_margin is not None:
            result["evaluated_coverage"] = calibration_coverage(result, args.coverage_margin)
        atomic_write_json(args.output, result)
        print(json.dumps({key: result[key] for key in ("complete_paths", "incomplete_paths", "margin", "paid_attempts")}))
        return
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if "validation" in args.ledger.resolve().parts:
        parser.error("Write the read ledger outside the historical validation directory")
    started = perf_counter()
    torch.set_num_threads(1)
    device = resolve_device(args.device)
    parent = load_response(args.parent, args.round1_root, device)
    reader = ServiceReader(
        TransportReader(args.round1_root, args.teacher, device=device),
        mode=getattr(args, "read_mode", "authoritative_dense"), ledger=args.ledger, quota=args.read_quota,
    )
    if reader.reader.identity != parent.normalization["teacher"]:
        raise ValueError("The historical parent and service must use the same frozen forward teacher")
    tasks = load_tasks(
        args.panel, parent.observations.compiler, "FIT", include_counterparts=getattr(args, "include_counterparts", False),
    )
    if args.request_id:
        selected = set(args.request_id)
        tasks = [task for task in tasks if task.request_id in selected]
        if len(tasks) != len(selected):
            parser.error("One or more requested IDs are outside the scheduled FIT panel")
    if args.command == "qualify":
        if not args.request_id:
            by_count = {}
            for task in tasks:
                by_count.setdefault(task.request.count, task)
            tasks = list(by_count.values())
        tickets = []
        for task in tasks:
            geometry = TransportGeometry.from_request(parent.observations.compiler, task.request)
            tickets.append(ReadTicket(task.start, task.request, geometry.member_ids, task.request_id))
        result = qualify_public_reads(reader, tickets, parent.observations, batch_size=args.batch_size)
        result.update(
            device=str(device), seconds=perf_counter()-started, dense_attempts=reader.dense_attempts,
            sparse_attempts=reader.sparse_attempts, dispatches=reader.dispatches,
        )
        atomic_write_json(args.output, result)
        print(json.dumps({key: result[key] for key in ("batched_dense_pass", "compact_public_pass", "seconds")}))
        return
    report = _run(args, tasks, parent, reader, device)
    report.update(
        seconds=perf_counter() - started, dense_attempts=reader.dense_attempts,
        sparse_attempts=reader.sparse_attempts, dispatches=reader.dispatches,
    )
    atomic_write_json(args.output / f"work_{time_ns()}.json", report)
    print(json.dumps({key: report[key] for key in ("requests", "new_requests", "dense_attempts", "seconds")}))


if __name__ == "__main__":
    main()
