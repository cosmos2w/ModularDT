"""Fit or resume a Thermal spatial-request generator from the Forward TRAIN bank."""

import argparse
import json
import os
from pathlib import Path
from time import perf_counter, process_time

import torch

from honf_inverse_core.assembly.response_fit import CONFIG_PATH
from honf_inverse_core.assembly.spatial_fit import BATCH_SOURCES, CONFIGURATIONS, train


def _recipe(args, parser):
    supplied = {"bank": str(args.bank.resolve()) if args.bank else None,
                "capture": str(args.capture.resolve()) if args.capture else None,
                "configuration": args.configuration, "seed": args.seed, "technical": args.technical}
    if args.resume:
        saved = json.loads((args.run / CONFIG_PATH).read_text(encoding="utf-8"))
        changes = {key: {"saved": saved[key], "incoming": value} for key, value in supplied.items()
                   if value is not None and saved[key] != value}
        if changes:
            parser.error(f"Resume arguments differ from the saved fit: {changes}")
        return {key: saved[key] for key in supplied}
    if not (args.bank and args.capture and args.configuration):
        parser.error("A fresh fit needs --bank, --capture and --configuration")
    if (args.run / CONFIG_PATH).exists():
        parser.error("This run already has a saved configuration. Use --resume.")
    supplied["technical"] = bool(args.technical)
    supplied["seed"] = 0 if args.seed is None else args.seed
    return supplied


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--bank", type=Path)
    parser.add_argument("--capture", type=Path)
    parser.add_argument("--configuration", choices=CONFIGURATIONS)
    parser.add_argument("--seed", type=int, choices=(0, 1, 2))
    parser.add_argument("--device", required=True)
    parser.add_argument("--stop-after", type=int)
    parser.add_argument("--resume", action="store_true", help="Reload the saved configuration and latest state")
    parser.add_argument("--technical", action="store_true", default=None)
    parser.add_argument("--extend-horizon", action="store_true", help="Resume an authorized continuation beyond epoch 1000")
    parser.add_argument("--microbatch-sources", type=int, default=BATCH_SOURCES)
    parser.add_argument("--packet-cache-gib", type=float, default=12., help="Host-memory cap for immutable request tensors and rows")
    parser.add_argument("--disable-progress", action="store_true")
    args = parser.parse_args()
    resolved = _recipe(args, parser)
    if resolved["technical"] and args.stop_after is None:
        parser.error("A technical fit needs an explicit --stop-after epoch")
    if not 1 <= args.microbatch_sources <= BATCH_SOURCES:
        parser.error(f"Choose a microbatch size from 1 to {BATCH_SOURCES} sources")
    if not 0 <= args.packet_cache_gib < float("inf"):
        parser.error("Choose a finite nonnegative cache size")

    from channelthermal.inverse.spatial_training import SpatialTraining

    started, cpu = perf_counter(), process_time()
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    device = torch.device(args.device)
    if device.type == "cuda" and device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    # Define FP32 arithmetic consistently on every compatible device.
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    data = SpatialTraining(resolved["bank"], resolved["capture"], resolved["configuration"], resolved["seed"],
                           packet_cache_bytes=int(args.packet_cache_gib * (1 << 30)))
    result = train(data, bank=resolved["bank"], capture=resolved["capture"], seed=resolved["seed"], run=args.run,
                   device=device, stop_after=args.stop_after, resume=args.resume, technical=resolved["technical"],
                   extend_horizon=args.extend_horizon, microbatch_sources=args.microbatch_sources,
                   disable_progress=args.disable_progress, started=started)
    receipt = {**result, "cpu_seconds": process_time() - cpu, "device": str(device),
               "packet_cache_limit_bytes": int(args.packet_cache_gib * (1 << 30))}
    with (args.run / "logs/process_costs.jsonl").open("a", encoding="utf-8") as stream:
        print(json.dumps(receipt, allow_nan=False), file=stream, flush=True)
    print(json.dumps(receipt, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
