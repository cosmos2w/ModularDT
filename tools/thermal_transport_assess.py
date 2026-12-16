#!/usr/bin/env python3
"""Run one scheduled shard of the dense Thermal transport review."""

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / name) for name in ("src", "Case_ThermalChannel/src")]

import torch
from channelthermal.inverse.transport_assessment import DIRECT_CONFIGURATIONS, METHODS, run_assessment

from honf_runtime.devices import resolve_device


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--round1-root", type=Path, required=True)
    parser.add_argument("--round2-support-root", type=Path, required=True)
    parser.add_argument("--round3-root", type=Path, required=True)
    parser.add_argument("--teacher", type=Path, required=True)
    parser.add_argument("--method", choices=METHODS, required=True)
    parser.add_argument("--epoch", type=int, choices=(100, 500, 1000), required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--historical-configuration", choices=DIRECT_CONFIGURATIONS)
    parser.add_argument("--output", type=Path, required=True, help="Use a unique .jsonl.gz file for each shard")
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--cpu-threads", type=int, default=1)
    parser.add_argument(
        "--operational", action="store_true", help="Use the initial-field policy's two-read service path"
    )
    parser.add_argument("--include-observations", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(args.cpu_threads)
    receipt = run_assessment(
        args.round1_root,
        args.round2_support_root,
        args.round3_root,
        args.teacher,
        args.output,
        method=args.method,
        epoch=args.epoch,
        checkpoint=args.checkpoint,
        historical_configuration=args.historical_configuration,
        device=resolve_device(args.device),
        shard_index=args.shard_index,
        shards=args.shards,
        operational=args.operational,
        include_observations=args.include_observations,
    )
    print(json.dumps(receipt, allow_nan=False))


if __name__ == "__main__":
    main()
