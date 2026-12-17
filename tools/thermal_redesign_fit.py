#!/usr/bin/env python3
"""Fit or resume a Round 6 Thermal finite-response predictor."""

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / folder) for folder in ("src", "Case_ThermalChannel/src")]
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch
from channelthermal.inverse.redesign_train import RECIPES, train_redesign

from honf_runtime.devices import resolve_device


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--bank", type=Path)
    parser.add_argument("--configuration", choices=RECIPES)
    parser.add_argument("--seed", type=int, choices=(0, 1))
    parser.add_argument("--stop-epoch", "--stop-after", type=int)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--technical", action="store_true")
    parser.add_argument("--no-progress", dest="disable_progress", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    args.device = resolve_device(args.device)
    print(json.dumps(train_redesign(**vars(args)), allow_nan=False))


if __name__ == "__main__":
    main()
