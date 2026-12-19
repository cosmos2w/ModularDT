"""Fit a fresh or resumed Thermal inventory generator with portable runtime device selection."""

import argparse
import json
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
import torch

from channelthermal.inverse.inventory_training import InventoryProvider
from honf_inverse_core.assembly.inventory_fit import train
from honf_inverse_core.assembly.inventory_network import CONFIGURATIONS


def run_fit(root, run, *, configuration, seed, stop, device, technical=False, resume=False,
            disable_progress=False, panels=None, cuda_graph=True, capture_example=False):
    wall, cpu = perf_counter(), process_time()
    if resume:
        recipe = json.loads((run / "configs/resolved_config.json").read_text())
        if (configuration, seed, bool(technical)) != (recipe["configuration"], recipe["seed"], recipe["technical"]):
            raise ValueError("Resume configuration differs from the saved experiment")
        configuration, seed = recipe["configuration"], recipe["seed"]
    provider = InventoryProvider(root, configuration, seed, device, panels=panels)
    provider.cuda_graph = cuda_graph
    result = train(provider, configuration, seed, run, device=device, stop_after=stop, resume=resume,
                   technical=technical, disable_progress=disable_progress, started=wall)
    if capture_example and provider.last_sample is not None:
        sample = provider.last_sample
        panel = provider.panels[0]
        np.savez(run / "evaluations" / f"sample_{stop}.npz", **sample,
                 active=panel.edits["active"][sample["answer"]], final=panel.edits["final"][sample["answer"]])
    result.update(cpu_seconds=process_time() - cpu, wall_seconds=perf_counter() - wall,
                  cuda_graph=bool(cuda_graph and device.type == "cuda"))
    with (run / "logs/process_costs.jsonl").open("a") as stream:
        print(json.dumps(result, allow_nan=False), file=stream, flush=True)
    print(json.dumps(result), flush=True)
    return provider.panels


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--configuration", choices=CONFIGURATIONS, required=True)
    parser.add_argument("--seeds", nargs="+", type=int, choices=(0, 1, 2), default=[0])
    parser.add_argument("--stop", type=int, default=1000)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--technical", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--disable-progress", action="store_true")
    parser.add_argument("--eager", action="store_true")
    parser.add_argument("--capture-example", action="store_true")
    args = parser.parse_args()
    device = torch.device(args.device)
    panels = None
    for seed in args.seeds:
        run = args.output / f"{args.configuration}_seed_{seed}"
        panels = run_fit(args.root, run, configuration=args.configuration, seed=seed, stop=args.stop, device=device,
                         technical=args.technical, resume=args.resume, disable_progress=args.disable_progress,
                         panels=panels, cuda_graph=not args.eager, capture_example=args.capture_example)


if __name__ == "__main__":
    main()
