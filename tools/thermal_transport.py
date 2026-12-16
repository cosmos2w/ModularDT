#!/usr/bin/env python3
"""Prepare, fit, resume or sample a finite Thermal member policy."""

import argparse
import json
import os
import sys
from pathlib import Path
from time import perf_counter

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / folder) for folder in ("src", "Case_ThermalChannel/src")]

import torch
from channelthermal.inverse.transport_inference import draw, restore_policy
from channelthermal.inverse.transport_reader import TransportReader

from honf_inverse_core.assembly.transport_fit import fit, recipe
from honf_inverse_core.assembly.transport_network import CONFIGURATIONS
from honf_runtime.devices import resolve_device
from honf_runtime.training_output import _atomic_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--cpu-threads", type=int, default=1)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare")
    prepare.add_argument("--batch-size", type=int, default=16)
    train = commands.add_parser("fit")
    train.add_argument("--run", type=Path, required=True)
    train.add_argument("--configuration", choices=CONFIGURATIONS)
    train.add_argument("--groups", choices=(16, 32), type=int)
    train.add_argument("--qualification-start", type=int, help="Technical curriculum offset without prior learning")
    train.add_argument("--stop-after", type=int, required=True)
    train.add_argument("--resume", action="store_true")
    train.add_argument("--no-progress", action="store_true")
    public = commands.add_parser("draw")
    public.add_argument("--checkpoint", required=True, type=Path)
    public.add_argument("--request", required=True, type=Path)
    public.add_argument("--seed", type=int, required=True)
    public.add_argument("--initial", type=Path, help="JSON with raw_members and optional member_ids/free mask")
    public.add_argument("--operational", action="store_true", help="Skip private intermediate reads for initial-only")
    public.add_argument("--output", required=True, type=Path)
    for command in (prepare, train, public):
        for name in ("teacher", "round1_root", "round2_support_root", "round3_root", "support"):
            if command is public and name not in ("teacher", "round1_root"):
                continue
            command.add_argument("--" + name.replace("_", "-"), required=command is not train, type=Path)
    args = parser.parse_args()
    started = perf_counter()
    torch.set_num_threads(args.cpu_threads)
    device = resolve_device(args.device)
    if args.command == "draw":
        if args.output.exists():
            raise FileExistsError(args.output)
        reader = TransportReader(args.round1_root, args.teacher, device=device)
        model, encoder, configuration = restore_policy(args.checkpoint, args.round1_root, device)
        result = draw(
            model,
            encoder,
            reader,
            configuration,
            json.loads(args.request.read_text()),
            args.seed,
            initial=json.loads(args.initial.read_text()) if args.initial else None,
            operational=args.operational,
        )
        result.update(
            configuration=configuration,
            checkpoint=str(args.checkpoint.resolve()),
            seed=args.seed,
            teacher=reader.identity,
            process_seconds=perf_counter() - started,
        )
        _atomic_json(args.output, result)
        print(json.dumps({"success": result["success"], "calls": result["calls"], "failure": result["failure"]}))
        return
    from channelthermal.inverse.transport_data import TransportData
    from channelthermal.inverse.transport_panels import prepare_panels

    paths = {
        name: str(getattr(args, name).resolve())
        for name in ("teacher", "round1_root", "round2_support_root", "round3_root", "support")
        if getattr(args, name)
    }
    if args.command == "fit" and args.resume:
        saved = json.loads((args.run / "configs/resolved_config.json").read_text())
        paths = {**saved["sources"], **paths}
        config = recipe(
            args.configuration or saved["configuration"],
            paths,
            groups_per_epoch=args.groups or saved["groups_per_epoch"],
            qualification_start=args.qualification_start
            if args.qualification_start is not None
            else saved["qualification_start"],
        )
        if config != saved:
            parser.error("The incoming scientific recipe differs from the saved run")
    elif args.command == "fit":
        if not args.configuration or len(paths) != 5:
            parser.error("Fresh fits need a configuration, teacher, all three factual sources and prepared support")
        config = recipe(
            args.configuration, paths, groups_per_epoch=args.groups or 32, qualification_start=args.qualification_start
        )
    support = Path(paths["support"])
    data = TransportData(paths["round1_root"], paths["round2_support_root"], paths["round3_root"])
    reader = TransportReader(paths["round1_root"], paths["teacher"], device=device)
    if args.command == "prepare":
        from channelthermal.inverse.transport_neighbors import prepare_local_neighbors

        data.write_fit_records(support)
        panel = prepare_panels(data, support / "assessment")
        prepare_local_neighbors(data, reader, support, batch_size=args.batch_size)
        result = {
            "teacher": reader.identity,
            "panel": panel.audit,
            "device": str(device),
            "process_seconds": perf_counter() - started,
        }
        _atomic_json(support / "preparation.json", result)
    else:
        from channelthermal.inverse.transport_training import TransportProvider

        data.load_local_neighbors(support)
        provider = TransportProvider(data, prepare_panels(data), reader, config)
        loaded = perf_counter()
        result = fit(
            args.run,
            provider,
            stop_after=args.stop_after,
            device=device,
            resume=args.resume,
            progress=not args.no_progress,
        )
        result.update(provider_seconds=loaded - started, process_seconds=perf_counter() - started)
        _atomic_json(args.run / f"metrics/process_{result['start_epoch']:04d}_{result['epoch']:04d}.json", result)
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
