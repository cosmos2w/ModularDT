#!/usr/bin/env python3
"""Freeze the shared Round 5 Thermal FIT rollout bank."""

import argparse
import json
import os
import platform
import shutil
import sys
from pathlib import Path
from time import perf_counter

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / folder) for folder in ("src", "Case_ThermalChannel/src")]

import numpy as np
import torch
from channelthermal.inverse.rollout_bank import FitRolloutArchive
from channelthermal.inverse.rollout_bank_collect import build_rollout_bank, prepare_collection
from channelthermal.inverse.transport_reader import TransportReader

from honf_runtime.devices import resolve_device


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--round5-root", type=Path, required=True)
    parser.add_argument("--round1-root", type=Path, required=True)
    parser.add_argument("--teacher", type=Path, help="Defaults to the inherited checkpoint in the response bank")
    parser.add_argument("--output", type=Path, help="Defaults to assessment/fit_followup/rollout_bank_v1")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--cpu-threads", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--max-reads", type=int, default=12000)
    parser.add_argument("--plan-only", action="store_true", help="Verify archives and count missing scenes on CPU")
    parser.add_argument("--no-progress", action="store_true")
    args = parser.parse_args()
    output = args.output or args.round5_root / "assessment/fit_followup/rollout_bank_v1"
    if min(args.cpu_threads, args.batch_size) < 1 or args.max_reads < 0:
        parser.error("Threads and batch size must be positive and the read cap nonnegative")
    if not args.plan_only and output.exists():
        parser.error(f"Immutable output already exists at {output}")
    torch.set_num_threads(args.cpu_threads)
    began = perf_counter()
    archive = FitRolloutArchive(args.round5_root, args.round1_root)
    choices, missing, validation_audit = prepare_collection(archive)
    planned = {
        "fit_roots": len(archive.pairs),
        "fit_directions": len(archive.pairs) * 2,
        "fit_joint": len(archive.joints),
        "paired_visited_states": sum(choice["visited_menu"] is not None for choice in choices),
        "menus": len(archive.menus),
        "planned_new_reads": len(missing),
        "validation_audit": validation_audit,
        "work": dict(archive.work),
        "planning_seconds": perf_counter() - began,
    }
    print(json.dumps(planned, allow_nan=False), flush=True)
    if len(missing) > args.max_reads:
        parser.error(f"The frozen FIT collection requires {len(missing)} reads, exceeding {args.max_reads}")
    if args.plan_only:
        return
    device = resolve_device(args.device)
    teacher = args.teacher or Path(archive.teacher["checkpoint"])
    reader = TransportReader(args.round1_root, teacher, device=device)
    output.parent.mkdir(parents=True, exist_ok=True)
    runtime = {
        "device": str(device),
        "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else platform.processor(),
        "visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "numpy": np.__version__,
        "cpu_threads": torch.get_num_threads(),
        "batch_size": args.batch_size,
        "planning_seconds": planned["planning_seconds"],
        "free_bytes_before": shutil.disk_usage(output.parent).free,
        "command": [sys.executable, *sys.argv],
    }
    result = build_rollout_bank(
        archive,
        choices,
        missing,
        reader,
        output,
        max_reads=args.max_reads,
        batch_size=args.batch_size,
        progress=not args.no_progress,
        runtime=runtime,
        validation_audit=validation_audit,
    )
    print(
        json.dumps(
            {key: result[key] for key in ("menus", "menu_bytes", "elapsed_seconds", "work", "candidate_counts")},
            allow_nan=False,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
