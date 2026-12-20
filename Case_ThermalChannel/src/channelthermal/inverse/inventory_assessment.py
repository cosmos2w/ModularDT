"""Unscreened repeated sampling. This module does not read independent outcome fields."""

import argparse
import json
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
import torch

from honf_inverse_core.assembly.inventory_network import CONFIGURATIONS

from .inventory_bank import read_rows
from .inventory_capture import InventoryCapture
from .inventory_encoding import FieldPacket, SLOTS, SourceSnapshot
from .inventory_routes import INFERENCE_ROUTES
from .inventory_service import InventoryGenerator

MAIN = ("familiar_probe", "fresh_continuous")
SOCKET = ("fresh_socket", "fit_socket_monitor")
DEVELOPMENT = ("development_continuous",)
ROUTED = "Routed_Field_Flow"


def _record(source, witness):
    """Keep only the prespecified discrete record for the conditional diagnostic."""
    final = np.zeros(SLOTS, bool)
    active = np.zeros((SLOTS, 3), bool)
    n = len(source["members"])
    final[:n] = [key in witness["survivor_ids"] for key in source["member_ids"]]
    active[:n] = witness["active_axes"]
    if witness["birth_count"]:
        active[-1] = final[-1] = True
    if final.sum() != witness["final_count"] or np.any(active & ~final[:, None]):
        raise ValueError("Inconsistent conditional record")
    return dict(final=final, active=active)


def _seeds(panel, ordinal, stratum, seed):
    # The two directions receive exactly the same categorical and continuous randomness.
    panels = (*DEVELOPMENT, *MAIN, *SOCKET, "monitor", "fit_diagnostic")
    tag = (0 if stratum.startswith("opposed_") else 1 if stratum == "shared_multi_answer" else
           2 if stratum.endswith("composition") else 3 if stratum == "monitor_preservation" else 4)
    return [20261219, panels.index(panel), ordinal, tag, seed]


def inventory_panel(root, panels):
    """Source and request rows only. The input order is fixed before loading any model."""
    capture = InventoryCapture(root / "capture")
    snapshots = {}
    for panel in panels:
        folder = root / "bank" / panel
        sources = {s["source_id"]: s for s in read_rows(folder / "sources.jsonl")}
        families = {}
        for packet in read_rows(folder / "packets.jsonl"):
            s = sources[packet["source_id"]]
            key = (panel, s["source_id"])
            if key not in snapshots:
                snapshots[key] = SourceSnapshot(s, capture[s["capture_id"]])
            ordinal = families.setdefault(s["family_id"], len(families))
            yield panel, ordinal, snapshots[key], packet


def _assays(stage, configuration, seed, panel, ordinal, snapshot, packet, diagnostic):
    stratum = packet["stratum"]
    if stage == "historical_panel":
        yield "autonomous", {}
        return
    if panel == "monitor":
        if stratum.startswith("opposed"):
            yield "historical_first", {"count": 1}
            if configuration == ROUTED:
                yield INFERENCE_ROUTES[0], dict(count=1, treatment=INFERENCE_ROUTES[0])
        return
    if panel in SOCKET:
        yield "finite", {}
        return
    yield "autonomous", {"trace": stage == "assessment" and seed == 0 and stratum == "shared_multi_answer"}
    if stage == "development" and configuration == ROUTED and seed == 0:
        yield "midpoint_eight", dict(method="midpoint")
        yield "euler_sixteen", dict(evaluations=16)
    if stage != "assessment" or stratum != "shared_multi_answer":
        return
    if configuration in ("Mass_Field_Flow", ROUTED):
        supplied = diagnostic.get(packet["packet_id"])
        if supplied is not None:
            yield "fixed_record", dict(count=9, supplied=_record(snapshot.source, supplied),
                                       zero_last=True, trace=seed == 0)
    if configuration == ROUTED:
        for treatment in INFERENCE_ROUTES:
            yield treatment, dict(treatment=treatment, trace=seed == 0)
        yield "keep_inventory", dict(keep_inventory=True, trace=seed == 0)


def issue(root, runs, output, *, stage, device, configurations, seeds, epoch=1000):
    """Produce one immutable ledger per issued panel. Independent checks consume the complete files."""
    started, cpu = perf_counter(), process_time()
    if stage == "forward_review":
        panels = ("fit_diagnostic",)
    elif stage == "continuous":
        panels = ("fresh_continuous",)
    elif stage == "historical_panel":
        panels = ("monitor",)
    elif stage in ("development", "review"):
        panels = DEVELOPMENT
    elif stage == "assessment":
        panels = MAIN
    elif stage == "finite":
        panels = SOCKET
    elif stage == "historical":
        panels = ("monitor",)
    else:
        raise ValueError("Unknown assessment stage")
    if epoch != 1000 and stage not in ("review", "forward_review"):
        raise ValueError("Primary releases must use raw epoch 1000")
    cases = list(inventory_panel(root, panels))
    if stage == "forward_review":
        cases = [case for case in cases if case[3]["stratum"].startswith("opposed_")]
    elif stage == "historical_panel":
        cases = [case for case in cases if case[3]["stratum"] == ("opposed_positive", "opposed_negative")[case[1] % 2]]
    records = {}
    assay_stage = "assessment" if stage == "continuous" else stage
    if assay_stage == "assessment":
        # The sole privileged input is used only by _assays for fixed_record.
        for role in panels:
            records.update({r["packet_id"]: r["fixed_record"] for r in
                            read_rows(root / "bank" / role / "private/opportunities.jsonl")})
    output.parent.mkdir(parents=True, exist_ok=True)
    pending = output.with_suffix(".partial")
    if output.exists():
        raise FileExistsError(output)
    packets = draws = 0
    with pending.open("x") as ledger:
        for configuration in configurations:
            for seed in seeds:
                path = runs / f"{configuration}_seed_{seed}" / f"checkpoints/epoch_{epoch}.pt"
                generator = InventoryGenerator.load(path, device=device)
                if (generator.configuration, generator.seed, generator.epoch) != (configuration, seed, epoch):
                    raise ValueError(f"Wrong checkpoint at {path}")
                for panel, ordinal, snapshot, packet in cases:
                    noise = _seeds(panel, ordinal, packet["stratum"], seed)
                    for assay, options in _assays(assay_stage, configuration, seed, panel, ordinal, snapshot, packet, records):
                        batch = generator.draw(snapshot, FieldPacket(tuple(packet["rows"])), seed=noise, **options)
                        batch.update(panel=panel, packet_id=packet["packet_id"], assay=assay,
                                     stratum=packet["stratum"], source_ordinal=ordinal)
                        print(json.dumps(batch, allow_nan=False, separators=(",", ":")), file=ledger)
                        packets += 1
                        draws += len(batch["draws"])
                ledger.flush()
                print(configuration, seed, packets, draws, flush=True)
    pending.replace(output)
    receipt = dict(stage=stage, epoch=epoch, configurations=configurations, seeds=seeds, inputs=len(cases),
                   packets=packets, draws=draws, device=str(device), wall_seconds=perf_counter() - started,
                   cpu_seconds=process_time() - cpu, source_observations="shared frozen capture",
                   peak_cuda_bytes=torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0)
    output.with_suffix(".cost.json").write_text(json.dumps(receipt, indent=2))
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("runs", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--stage", choices=("development", "review", "assessment", "finite", "historical",
                                                   "forward_review", "continuous", "historical_panel"), required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--configurations", choices=CONFIGURATIONS, nargs="+", default=list(CONFIGURATIONS))
    parser.add_argument("--seeds", type=int, choices=(0, 1, 2), nargs="+", default=[0, 1, 2])
    parser.add_argument("--epoch", type=int, default=1000)
    args = parser.parse_args()
    print(issue(args.root, args.runs, args.output, stage=args.stage, device=torch.device(args.device),
                configurations=args.configurations, seeds=args.seeds, epoch=args.epoch))


if __name__ == "__main__":
    main()
