#!/usr/bin/env python3
"""Train or resume a Thermal response, action-scoring or proposal child."""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / folder) for folder in ("src", "Case_ThermalChannel/src")]

import torch
from channelthermal.inverse.rollout_service_assessment import FIT_ARMS
from channelthermal.inverse.rollout_train import train_child

from honf_runtime.devices import resolve_device


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    for name in ("parents", "round1-root", "bank", "rollout"):
        parser.add_argument("--" + name, type=Path)
    parser.add_argument("--configuration", choices=FIT_ARMS)
    parser.add_argument("--seed", type=int, choices=(0, 1))
    parser.add_argument("--stop-after", type=int)
    parser.add_argument("--technical", action="store_true")
    parser.add_argument("--no-progress", dest="disable_progress", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    args.device = resolve_device(args.device)
    print(json.dumps(train_child(**vars(args)), allow_nan=False))


if __name__ == "__main__":
    main()
