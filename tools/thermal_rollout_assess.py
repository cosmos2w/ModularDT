#!/usr/bin/env python3
"""Run matched five- and nine-read inverse-design rollouts on a protected Thermal schedule."""

import argparse
import json
import os
import sys
from pathlib import Path
from time import perf_counter, time_ns

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / folder) for folder in ("src", "Case_ThermalChannel/src")]

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np
import torch
from channelthermal.inverse.response_assessment import _write_bundle, read_bundle
from channelthermal.inverse.response_model import load_response
from channelthermal.inverse.rollout_service import rollout_draw
from channelthermal.inverse.rollout_service_assessment import (
    ARMS,
    COMBINATION_ARMS,
    FIT_ARMS,
    PARENT_ARM,
    PRIMARY_STREAM,
    SCORER_ARMS,
    ChargedReader,
    arm_options,
    load_tasks,
)
from channelthermal.inverse.transport_geometry import TransportGeometry
from channelthermal.inverse.transport_reader import TransportReader

from honf_runtime.devices import resolve_device
from honf_runtime.run_store import atomic_write_json


def _checkpoint(root, name, seed, epoch):
    return (root / f"{name}_seed_{seed}" / "checkpoints" / f"epoch_{epoch}.pt").resolve(strict=True)


def _models(args, device):
    parents, choices, checkpoints = {}, {}, {}
    names = set(args.arm)
    needed = names.intersection(FIT_ARMS) | {COMBINATION_ARMS[arm] for arm in names.intersection(COMBINATION_ARMS)}
    if names.intersection(COMBINATION_ARMS):
        needed.add(SCORER_ARMS[1])
    if needed:
        from channelthermal.inverse.rollout_train import load_child

    for seed in args.seed:
        parent_path = _checkpoint(args.parents, "Field_Response", seed, 1000)
        parent = load_response(parent_path, args.round1_root, device, expected_epoch=1000)
        if parent.seed != seed or parent.capture or parent.network.quadratic:
            raise ValueError(f"The assessment requires the matching raw Field_Response parent at {parent_path}")
        parents[seed] = parent
        child_paths = {name: _checkpoint(args.runs, name, seed, args.epoch) for name in FIT_ARMS if name in needed}
        children = {
            name: load_child(path, parent, expected_configuration=name, expected_epoch=args.epoch)
            for name, path in child_paths.items()
        }
        for arm in args.arm:
            options = arm_options(arm, children)
            arm_children = [
                name for name, child in children.items() if any(model is child for model in options.values())
            ]
            choices[arm, seed] = options
            checkpoints[arm, seed] = {
                "field_response_parent": str(parent_path),
                "parent_epoch": parent.epoch,
                "children": {name: str(child_paths[name]) for name in arm_children},
                "child_epoch": args.epoch if arm_children else None,
            }
    return parents, choices, checkpoints


def _parser():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("panel", "round1-root", "teacher", "output"):
        parser.add_argument("--" + flag, type=Path, required=True)
    parser.add_argument("--parents", type=Path, required=True, help="Original Round 5 runs/ThermalChannel directory")
    parser.add_argument("--runs", type=Path, help="Addendum runs/ThermalChannel directory")
    parser.add_argument("--partition", choices=("FIT", "DEV"), default="FIT")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", nargs="+", type=int, choices=(0, 1), default=(0, 1))
    parser.add_argument("--arm", nargs="+", choices=ARMS, default=ARMS)
    parser.add_argument("--epoch", type=int, default=1000)
    parser.add_argument(
        "--stream-entropy", type=int, default=PRIMARY_STREAM, help="Use 0 for the original Round 5 mode"
    )
    parser.add_argument("--read-limit", type=int, choices=range(1, 10), default=9)
    parser.add_argument("--read-quota", type=int, required=True, help="Total charged attempts allowed in the ledger")
    parser.add_argument("--ledger", type=Path, help="Shared read ledger, defaults to charged_reads.jsonl in output")
    parser.add_argument("--warmup", action="store_true", help="Record one warmup trajectory of up to two reads")
    return parser


def _run_task(args, task, parent, reader, *, options, before):
    geometry = TransportGeometry.from_request(parent.observations.compiler, task.request)
    return rollout_draw(
        parent,
        reader,
        geometry,
        task.seeds(args.stream_entropy),
        raw=task.raw,
        expected_start=task.start,
        read_limit=args.read_limit,
        initial_seconds=perf_counter() - before,
        **options,
    )


def main():
    parser = _parser()
    args = parser.parse_args()
    if (
        len(set(args.arm)) != len(args.arm)
        or len(set(args.seed)) != len(args.seed)
        or args.epoch < 1
        or args.stream_entropy < 0
        or args.read_quota < 1
    ):
        parser.error("Use distinct arm and seed choices, nonnegative stream entropy and positive epoch and read quota")
    if args.runs is None and set(args.arm) != {PARENT_ARM}:
        parser.error("Supply --runs when comparing trained children")
    torch.set_num_threads(1)
    # Match native reads at identical layouts across all scoring and proposal choices.
    torch.use_deterministic_algorithms(True)
    began = perf_counter()
    device = resolve_device(args.device)
    parents, arms, checkpoints = _models(args, device)
    teacher = TransportReader(args.round1_root, args.teacher, device=device)
    if any(model.normalization["teacher"] != teacher.identity for model in parents.values()):
        raise ValueError("The field-response parents and native reader must use the same frozen teacher")
    tasks = load_tasks(args.panel, parents[args.seed[0]].observations.compiler, args.partition)
    reader = ChargedReader(teacher, args.ledger or args.output / "charged_reads.jsonl", args.read_quota)
    device_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"
    receipt = {
        "partition": args.partition,
        "panel": str(args.panel.resolve()),
        "stream_entropy": args.stream_entropy,
        "device": str(device),
        "device_name": device_name,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "teacher": teacher.identity,
        "torch": str(torch.__version__),
        "threads": torch.get_num_threads(),
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "read_quota": args.read_quota,
        "read_limit": args.read_limit,
        "ledger": str(reader.path.resolve()),
        "tasks": len(tasks),
        "arms": list(args.arm),
        "seeds": list(args.seed),
        "setup_seconds": perf_counter() - began,
        "warmup_attempts": 0,
        "written": 0,
        "recovered": 0,
        "command": [sys.executable, *sys.argv],
    }
    try:
        warmup_path = args.output / "warmup.json"
        if args.warmup and not warmup_path.exists():
            warmup_args = argparse.Namespace(**vars(args))
            warmup_args.read_limit = min(2, args.read_limit)
            reader.task = "warmup"
            warmup = _run_task(warmup_args, tasks[0], parents[args.seed[0]], reader, options={}, before=perf_counter())
            receipt["warmup_attempts"] = reader.attempts
            atomic_write_json(warmup_path, warmup)
        keys = tuple(arms)
        for task in tasks:
            order_seed = (*task.source_entropy, 20261220, args.stream_entropy)
            for index in np.random.default_rng(order_seed).permutation(len(keys)):
                arm, seed = keys[index]
                parent = parents[seed]
                key = f"{arm}_seed_{seed}"
                path = args.output / key / f"{task.request_id}_0.json.gz"
                identity = task.identity(args.partition, args.stream_entropy) | {
                    "model": key,
                    "arm": arm,
                    "seed": seed,
                    "requested_reads": args.read_limit,
                    "checkpoints": checkpoints[arm, seed],
                }
                if path.is_file():
                    (prior,) = read_bundle(path)
                    if (
                        any(prior.get(field) != value for field, value in identity.items())
                        or prior["start"]["members"] != task.start.tolist()
                    ):
                        raise ValueError(f"Saved rollout does not match its requested configuration at {path}")
                    receipt["recovered"] += 1
                    continue
                reader.task = f"{key}/{task.request_id}"
                before = perf_counter()
                attempts, calls = reader.attempts, reader.native_calls
                row = _run_task(args, task, parent, reader, options=arms[arm, seed], before=before)
                if (row["attempted_reads"], row["calls"]) != (reader.attempts - attempts, reader.native_calls - calls):
                    raise RuntimeError(f"Rollout and actual read accounting differ for {reader.task}")
                row.update(identity, standalone_timing=True, device=str(device), device_name=device_name)
                _write_bundle(path, [row])
                receipt["written"] += 1
            print(
                f"{task.request_id} {receipt['written']} new trajectories, {reader.attempts} charged reads",
                flush=True,
            )
        receipt["status"] = "complete"
    except (Exception, KeyboardInterrupt) as error:
        receipt.update(status="interrupted", active_task=reader.task, error=str(error))
        raise
    finally:
        receipt.update(charged_reads=reader.attempts, native_calls=reader.native_calls, seconds=perf_counter() - began)
        atomic_write_json(args.output / f"work_{time_ns()}.json", receipt)
        print(json.dumps(receipt), flush=True)


if __name__ == "__main__":
    main()
