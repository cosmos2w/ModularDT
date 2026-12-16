#!/usr/bin/env python3
"""Fit a Thermal local-field assembly configuration or record one public draw."""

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

from honf_inverse_core.assembly.local_training import CONFIGURATIONS, fit_local, local_recipe, restore_local_generator
from honf_runtime.devices import resolve_device
from honf_runtime.training_output import _atomic_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--cpu-threads", type=int, default=2)
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("fit")
    train.add_argument("--run", type=Path, required=True)
    train.add_argument("--round1-root", type=Path)
    train.add_argument("--support-root", type=Path)
    train.add_argument("--configuration", choices=CONFIGURATIONS)
    train.add_argument("--stop-after", type=int, required=True, help="Absolute completed inverse epoch")
    train.add_argument("--precision", choices=("float32", "bfloat16"))
    train.add_argument("--resume", action="store_true")
    train.add_argument("--no-progress", action="store_true")
    draw = commands.add_parser("draw")
    draw.add_argument("--round1-root", type=Path, required=True, help="Root providing the public Thermal fixture")
    draw.add_argument("--checkpoint", type=Path, required=True)
    draw.add_argument("--request", type=Path, required=True)
    draw.add_argument("--seed", type=int, required=True)
    draw.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(args.cpu_threads)
    device = resolve_device(args.device)
    if args.command == "draw":
        _draw(args, device)
        return
    _fit(args, device, train)


def _draw(args, device):
    from channelthermal.inverse.local_assembly import ThermalLocalCompiler
    from channelthermal.inverse.local_assembly_assessment import record_public_draw

    if args.output.exists():
        raise FileExistsError(args.output)
    model, normalization = restore_local_generator(args.checkpoint, device)
    compiler = ThermalLocalCompiler(args.round1_root, normalization)
    request = compiler.parse(json.loads(args.request.read_text()))
    record = record_public_draw(compiler, request, model, args.seed, device=device)
    _atomic_json(args.output, record)
    print(json.dumps({"status": record["status"], "output": str(args.output)}, allow_nan=False))


def _fit(args, device, parser):
    from channelthermal.inverse.local_assembly_data import LocalAssemblyProvider

    if args.resume:
        config = json.loads((args.run / "configs/resolved_config.json").read_text())
        supplied = {
            "configuration": args.configuration,
            "precision": args.precision,
            "round1_root": str(args.round1_root.resolve()) if args.round1_root else None,
            "support_root": str(args.support_root.resolve()) if args.support_root else None,
        }
        fields = {**config, **config["sources"]}
        changes = {
            key: (fields[key], value) for key, value in supplied.items() if value is not None and fields[key] != value
        }
        if changes:
            parser.error(f"Changes to the saved configuration require a new scientific run: {changes}")
        if config != local_recipe(config["configuration"], config["sources"], precision=config["precision"]):
            parser.error("The saved scientific recipe differs from the maintained Thermal recipe")
    else:
        if None in (args.round1_root, args.support_root, args.configuration):
            parser.error("Fresh fits require --round1-root, --support-root and --configuration")
        config = local_recipe(
            args.configuration,
            {
                "round1_root": str(args.round1_root.resolve()),
                "support_root": str(args.support_root.resolve()),
            },
            precision=args.precision or "float32",
        )
    if config["precision"] == "bfloat16" and device.type == "cuda" and not torch.cuda.is_bf16_supported():
        parser.error("The selected device does not support the saved bfloat16 compute recipe")
    start = perf_counter()
    provider = LocalAssemblyProvider(
        **{key: Path(value) for key, value in config["sources"].items()},
        context=bool(config["context_weight"]),
        members=bool(config["member_weight"]),
    )
    loaded = perf_counter()
    summary = fit_local(
        args.run,
        provider,
        config,
        stop_after=args.stop_after,
        device=device,
        resume=args.resume,
        progress=not args.no_progress,
    )
    summary.update(load_bank_seconds=loaded - start, process_seconds=perf_counter() - start)
    _atomic_json(args.run / "metrics" / f"process_{summary['start_epoch']:04d}_{summary['epoch']:04d}.json", summary)
    print(json.dumps(summary, allow_nan=False))


if __name__ == "__main__":
    main()
