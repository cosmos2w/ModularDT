#!/usr/bin/env python3
"""Score response checkpoints on the fixed private menus and FIT diagnostics."""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / folder) for folder in ("src", "Case_ThermalChannel/src")]

import numpy as np
import torch
from channelthermal.inverse.response_bank import ResponseBank
from channelthermal.inverse.response_menu import evaluate_menus
from channelthermal.inverse.response_model import load_response
from channelthermal.inverse.response_review import review_menus

from honf_runtime.run_store import atomic_write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("bank", "parity", "round1-root", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, nargs="+", required=True)
    parser.add_argument("--interventions", action="store_true")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(1)
    bank = ResponseBank.load(args.bank)
    receipt = json.loads(args.parity.read_text())
    parity = np.max(
        [
            r["operation_change_error_by_operation"]
            for r in receipt["records"]
            if "operation_change_error_by_operation" in r
        ],
        axis=0,
    )
    for path in args.checkpoint:
        model = load_response(path, args.round1_root, args.device)
        output = args.output / path.parent.parent.name
        output.mkdir(parents=True, exist_ok=True)
        records, predictions = evaluate_menus(
            bank,
            model,
            interventions=args.interventions and model.capture and model.network.treatment == "Aligned_Member_Response",
        )
        summary = review_menus(bank, records, predictions, parity)
        result = {
            "checkpoint": str(path.resolve()),
            "epoch": model.epoch,
            "seed": model.seed,
            "permutation_max_scaled": max(r["permutation_error"] for r in records),
            "treatments": summary,
        }
        np.savez_compressed(output / "predictions.npz", **predictions)
        atomic_write_json(output / "menus.json", records)
        atomic_write_json(output / "review.json", result)
        aligned = summary["aligned"]
        print(output.name, aligned["mae"], aligned["regret"], aligned["even"].get("all"), flush=True)


if __name__ == "__main__":
    main()
