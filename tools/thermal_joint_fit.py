"""Fit or resume one Thermal joint-proposal lineage from the approved FIT bank."""

import argparse
import json
import os
from pathlib import Path
from time import perf_counter, process_time

import torch

from honf_inverse_core.assembly.joint_fit import CONFIGURATIONS, SEEDS, train
from honf_inverse_core.assembly.joint_objective import CLEARANCE
from honf_inverse_core.assembly.response_fit import CONFIG_PATH

PATHS = ("bank", "r9_bank", "capture", "response", "derivatives")


def _configuration(args, parser):
    supplied = {key: str(getattr(args, key).resolve()) if getattr(args, key) is not None else None for key in PATHS}
    supplied.update(configuration=args.configuration, seed=args.seed, technical=args.technical,
                    technical_sources=args.technical_sources)
    if args.resume:
        saved = json.loads((args.run / CONFIG_PATH).read_text(encoding="utf-8"))
        changed = {key: {"saved": saved[key], "incoming": value} for key, value in supplied.items()
                   if value is not None and value != saved[key]}
        if changed:
            parser.error(f"Resume arguments change saved science: {changed}")
        return {key: saved[key] for key in supplied}
    absent = [key for key in (*PATHS, "configuration", "seed") if supplied[key] is None]
    if absent:
        parser.error(f"A new fit requires {', '.join('--' + key.replace('_', '-') for key in absent)}")
    supplied["technical"] = bool(args.technical)
    return supplied


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    for key in PATHS:
        parser.add_argument("--" + key.replace("_", "-"), type=Path)
    parser.add_argument("--configuration", choices=(*CONFIGURATIONS, CLEARANCE))
    parser.add_argument("--seed", type=int, choices=SEEDS)
    parser.add_argument("--device", required=True)
    parser.add_argument("--stop-after", type=int)
    parser.add_argument("--resume", action="store_true", help="Reload the saved configuration and latest state")
    parser.add_argument("--technical", action="store_true", default=None)
    parser.add_argument("--technical-sources", type=int, help="Use the first N exposed FIT monitor sources for technical updates")
    parser.add_argument("--positive-records", type=int, default=72, help="Positive records per microbatch")
    parser.add_argument("--comparison-pairs", type=int, default=16, help="Identical-noise pairs per microbatch")
    parser.add_argument("--packet-cache-gib", type=float, default=18.)
    parser.add_argument("--no-cuda-graph", action="store_true")
    parser.add_argument("--no-prefetch", action="store_true")
    parser.add_argument("--disable-progress", action="store_true")
    args = parser.parse_args()
    recipe = _configuration(args, parser)
    technical = recipe.pop("technical")
    sources = recipe["technical_sources"]
    if technical and args.stop_after is None:
        parser.error("A technical fit needs a declared --stop-after epoch")
    if sources is not None and (not technical or not 1 <= sources <= 35):
        parser.error("Technical source count must be from 1 to 35 and requires --technical")
    if not 0 <= args.packet_cache_gib < float("inf") or min(args.positive_records, args.comparison_pairs) < 1:
        parser.error("Supply a finite nonnegative cache limit and positive microbatch sizes")

    from channelthermal.inverse.joint_fit_data import JointTraining

    started, cpu = perf_counter(), process_time()
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    device = torch.device(args.device)
    if device.type == "cuda":
        if device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        torch.cuda.set_device(device)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    data = JointTraining(**recipe, run=args.run, device=device, packet_cache_bytes=int(args.packet_cache_gib * 2**30),
                         positive_records=args.positive_records, comparison_pairs=args.comparison_pairs,
                         cuda_graph=not args.no_cuda_graph, prefetch=not args.no_prefetch)
    outcome = train(data, run=args.run, device=device, stop_after=args.stop_after, resume=args.resume,
                    technical=technical, cuda_graph=not args.no_cuda_graph, disable_progress=args.disable_progress,
                    started=started)
    receipt = dict(outcome, cpu_seconds=process_time() - cpu, device=str(device),
                   new_epochs=outcome["epoch"] - outcome["start_epoch"], provider_draw_counts=dict(data.draw_counts))
    with (args.run / "logs/process_costs.jsonl").open("a", encoding="utf-8") as stream:
        print(json.dumps(receipt, allow_nan=False), file=stream, flush=True)
    print(json.dumps(receipt, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
