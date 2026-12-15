#!/usr/bin/env python3
"""Train one explicit segment, record one proposal, or replay an already saved design."""

import argparse
import json
import os
import sys
from pathlib import Path
from time import perf_counter

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
PROJECT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(PROJECT / path) for path in ("src", "Case_ThermalChannel/src")]

import torch
from channelthermal.inverse.assembly import record_draw, score_record
from channelthermal.inverse.assembly_bank import RequestCompiler, RequestError, load_bank

from honf_inverse_core.assembly.training import CONFIGURATIONS, fit, recipe, restore_generator
from honf_runtime.devices import resolve_device
from honf_runtime.training_output import _atomic_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--bank", type=Path, required=True, help="Prepared round root with dataset, intervals and teacher"
    )
    parser.add_argument("--device", default="cpu")
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("fit")
    train.add_argument("--run", type=Path, required=True)
    train.add_argument("--configuration", choices=CONFIGURATIONS, required=True)
    train.add_argument("--stop-after", type=int, required=True, help="Absolute completed inverse epoch")
    train.add_argument("--resume", action="store_true")
    train.add_argument("--audit-draws", action="store_true", help="Save training visits and masks for recovery tests")
    train.add_argument("--no-progress", action="store_true")
    generate = commands.add_parser("draw")
    generate.add_argument("--run", type=Path, required=True)
    generate.add_argument("--request", type=Path, required=True)
    generate.add_argument("--seed", type=int, required=True)
    generate.add_argument("--output", type=Path, required=True)
    generate.add_argument("--intervene", action="store_true", help="Reverse only free assignment columns")
    score = commands.add_parser("score")
    score.add_argument("--draw", type=Path, required=True)
    score.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    device = resolve_device(args.device)
    if args.command == "fit":
        from channelthermal.inverse.assembly_evaluation import geometry_penalty

        start = perf_counter()
        bank = load_bank(args.bank)
        loaded = perf_counter()
        config = recipe(args.configuration, str(args.bank.resolve()))
        if args.resume:
            saved = json.loads((args.run / "configs/resolved_config.json").read_text())
            if config != saved:
                raise ValueError(f"Run configuration differs from the requested recipe: {saved} versus {config}")
            config = saved
        result = fit(
            args.run,
            bank,
            config,
            geometry_penalty,
            stop_after=args.stop_after,
            device=device,
            resume=args.resume,
            progress=not args.no_progress,
            audit_draws=args.audit_draws,
        )
        result["load_bank_seconds"] = loaded - start
        print(json.dumps(result, allow_nan=False))
    elif args.command == "draw":
        model, norm = restore_generator(args.run, device)
        request = json.loads(args.request.read_text())
        try:
            result = record_draw(
                args.output, model, norm, RequestCompiler(args.bank), request, seed=args.seed, intervene=args.intervene
            )
        except RequestError as error:
            print(json.dumps({"status": error.status, "detail": str(error)}))
            return 2
        print(json.dumps({key: result[key] for key in ("count", "re", "members", "generation_seconds")}))
    else:
        from channelthermal.inverse.assembly_evaluation import Evaluator

        if args.output.exists() or args.output.resolve() == args.draw.resolve():
            raise FileExistsError(args.output)
        torch.set_num_threads(2)
        result = score_record(args.draw, Evaluator(args.bank))
        _atomic_json(args.output, result)
        print(json.dumps({key: result[key] for key in ("success", "valid_geometry", "values")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
