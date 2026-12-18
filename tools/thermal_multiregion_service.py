#!/usr/bin/env python3
"""Run a sealed schedule of paid Thermal requests on raw multi-region checkpoints."""

import argparse
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / folder) for folder in ("src", "Case_ThermalChannel/src")]
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch

from channelthermal.inverse.multiregion_dispatch import execute_dispatch
from honf_runtime.devices import resolve_device


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("dispatch", "bank", "public", "runs", "output", "round1", "ledger"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--quota", type=int, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--technical", action="store_true")
    args = parser.parse_args()
    args.device = resolve_device(args.device)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.use_deterministic_algorithms(True)
    print(execute_dispatch(**vars(args)))


if __name__ == "__main__":
    main()
