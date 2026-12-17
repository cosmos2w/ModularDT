#!/usr/bin/env python3
"""Prepare the shared signed Thermal response bank or qualify its native reader."""

import argparse
import json
import os
import platform
import shutil
import sys
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / folder) for folder in ("src", "Case_ThermalChannel/src")]

import numpy as np
import torch
from channelthermal.inverse.response_bank_diagnostics import compare_batch_dense
from channelthermal.inverse.response_bank_prepare import check_round4_sources, prepare_response_bank
from channelthermal.inverse.transport_data import TransportData
from channelthermal.inverse.transport_panels import prepare_panels
from channelthermal.inverse.transport_reader import TransportReader

from honf_runtime.devices import resolve_device
from honf_runtime.run_store import atomic_write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--round1-root", type=Path, required=True)
    parser.add_argument("--round2-support", "--round2-support-root", dest="round2_support", type=Path, required=True)
    parser.add_argument("--round3-root", type=Path, required=True)
    parser.add_argument("--round4-support", type=Path, required=True)
    parser.add_argument("--teacher", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="New bank directory, or JSON path for parity")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--cpu-threads", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument(
        "--technical-bases",
        type=int,
        help="Use the first N starts in each population, or N of the fixed FIT parity starts",
    )
    parser.add_argument("--parity-only", action="store_true")
    parser.add_argument("--no-progress", action="store_true")
    args = parser.parse_args()
    if min(args.cpu_threads, args.batch_size) < 1 or (args.technical_bases is not None and args.technical_bases < 1):
        parser.error("Threads, batch size and any technical bound must be positive")
    if args.output.exists():
        parser.error(f"Output already exists at {args.output}")
    torch.set_num_threads(args.cpu_threads)
    device = resolve_device(args.device)
    data = TransportData(args.round1_root, args.round2_support, args.round3_root)
    panels = prepare_panels(data)
    reader = TransportReader(args.round1_root, args.teacher, device=device)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    runtime = {
        "device": str(device),
        "cpu_threads": torch.get_num_threads(),
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "numpy": np.__version__,
        "cuda": torch.version.cuda,
        "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else platform.processor(),
        "free_bytes_before": shutil.disk_usage(args.output.parent).free,
        "command": [sys.executable, *sys.argv],
    }
    if args.parity_only:
        if reader.identity != check_round4_sources(data, panels, args.round4_support):
            raise ValueError("The restored teacher differs from the frozen Round-4 identity")
        receipt = compare_batch_dense(
            data, reader, limit=args.technical_bases, batch_size=args.batch_size, progress=not args.no_progress
        )
        receipt.update(technical_bases=args.technical_bases, runtime=runtime)
        atomic_write_json(args.output, receipt)
        print(json.dumps({key: value for key, value in receipt.items() if key != "records"}, allow_nan=False))
        return
    receipt = prepare_response_bank(
        data,
        panels,
        reader,
        args.output,
        round4_support=args.round4_support,
        batch_size=args.batch_size,
        technical_bases=args.technical_bases,
        progress=not args.no_progress,
        runtime=runtime,
    )
    print(
        json.dumps(
            {key: receipt[key] for key in ("bank_bytes", "elapsed_seconds", "work", "round4_reuse")}, allow_nan=False
        )
    )


if __name__ == "__main__":
    main()
