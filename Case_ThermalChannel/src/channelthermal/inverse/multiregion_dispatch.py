"""Public request dispatch with immutable per-batch observations and explicit charged work."""

from dataclasses import asdict
import gzip
import json
from pathlib import Path
import pickle
from time import perf_counter

import numpy as np
import torch

from .multiregion_dataset import read_json, save_json
from .multiregion_operations import Request
from .multiregion_policy import Policy, operating_policy
from .multiregion_reader import MultiregionReader
from .multiregion_service import run_batch
from .multiregion_train import load_multiregion_model


def service_models(root, entries, device, *, technical=False):
    """Resolve each requested raw model and its parent age exactly once per block."""
    for entry in entries:
        name, seed, epoch = entry["configuration"], entry["seed"], entry["epoch"]
        run = root / name / f"seed_{seed}"
        checkpoint = run if technical else run / f"checkpoints/epoch_{epoch}.pt"
        model = load_multiregion_model(checkpoint, device, expected_epoch=epoch, untrained=epoch == 0)
        if model.seed != seed or model.configuration != name:
            raise ValueError("Loaded a different service than the one requested")
        yield entry, model


def _dump(path, rows):
    temporary = path.with_suffix(".part")
    with gzip.open(temporary, "wb", compresslevel=1) as archive:
        pickle.dump(rows, archive, protocol=5)
    temporary.replace(path)


def _load(path):
    """Read local, trusted numerical evidence written by this dispatcher."""
    with gzip.open(path, "rb") as archive:
        return pickle.load(archive)


def stream_records(output):
    output = Path(output)
    sealed = read_json(output / "sealed.json")
    if not sealed["complete"]:
        raise ValueError("Service records must be complete before verification")
    for block in sealed["blocks"]:
        yield from _load(output / "observations" / block["file"])


def _service_tasks(public, dispatch):
    subset = dispatch["panel"]
    if subset not in ("internal", "calibration", "terminal"):
        raise ValueError("Unexpected service partition")
    requests = read_json(public / (subset + ".json"))
    return {r["request_id"]: Request.parse(r) for r in requests}


def _specs(entry, requests):
    for program in entry["programs"]:
        policy = asdict(operating_policy(entry["configuration"]))
        policy.update(program.get("policy", {}))
        ids = program["requests"]
        if len(ids) != len(set(ids)):
            raise ValueError("A service setting cannot repeat a request")
        yield program, Policy(**policy), [requests[i] for i in ids]


def execute_dispatch(*, dispatch, bank, public, runs, output, round1, ledger, quota, device, technical=False):
    """Record a complete service block without access to simulator fields or witness labels."""
    started = perf_counter()
    schedule = read_json(dispatch)
    tasks = _service_tasks(public, schedule)
    output.mkdir(parents=True, exist_ok=True)
    if (output / "sealed.json").exists():
        raise FileExistsError("A completed service must never be overwritten")
    saved = output / "dispatch.json"
    if saved.exists() and read_json(saved) != schedule:
        raise ValueError("Resume requires the original request and inference schedule")
    save_json(saved, schedule)
    directory = output / "observations"
    directory.mkdir(exist_ok=True)
    identity = read_json(bank / "bank.json")["teacher"]
    reader = MultiregionReader(round1, identity["checkpoint"], device=device, ledger=ledger,
                               quota=quota, expected=identity)
    statistics = torch.load(bank / "edit_statistics.pt", map_location="cpu", weights_only=True)
    statistics["occlusion_cost"] = statistics["occlusion_cost"].numpy()
    statistics["covariance"] = statistics["covariance"].to(device)
    cap_margin = schedule["threshold"]
    threshold = np.inf if cap_margin is None else float(cap_margin)
    blocks, prefix = [], schedule["name"]
    attempts = 0
    for entry, model in service_models(runs, schedule["models"], device, technical=technical):
        for program, policy, requests in _specs(entry, tasks):
            label, seed, age = program["service"], entry["seed"], entry["epoch"]
            batch_size = program.get("batch_size", schedule["batch_size"])
            begin = perf_counter()
            total, seconds, count = 0, 0., 0
            for j in range(0, len(requests), batch_size):
                group = requests[j:j + batch_size]
                key = f"{prefix}.{label}.{seed}.{age}"
                tickets = [key + "." + request.request_id for request in group]
                archive = directory / f"batch_{len(blocks):06d}.pkl.gz"
                if archive.exists():
                    records = _load(archive)
                else:
                    before = perf_counter()
                    records = run_batch(
                        model, reader, group, policy, statistics, cap=program["cap"], threshold=threshold,
                        tickets=tickets, first_mode=program.get("first_mode"), restart=program.get("restart", 0),
                        branches=program.get("branches", False), detail=program.get("detail", False),
                    )
                    elapsed = perf_counter() - before
                    adjustment = (elapsed - sum(r["elapsed"] for r in records)) / len(records)
                    for record in records:
                        record.update(service=label, configuration=entry["configuration"], epoch=age,
                                      panel=schedule["panel"], batch_count=len(records),
                                      batch_seconds=elapsed, elapsed=record["elapsed"] + adjustment)
                        record["seconds"]["dispatch"] = adjustment
                    _dump(archive, records)
                if [r["ticket"] for r in records] != tickets:
                    raise ValueError("Interrupted block no longer matches the service ticket order")
                num = sum(r["paid"] for r in records)
                took = sum(r["elapsed"] for r in records)
                blocks.append(dict(file=archive.name, requests=len(records), paid=num, seconds=took,
                                   service=label, seed=seed, epoch=age, bytes=archive.stat().st_size))
                attempts += num
                total += num
                seconds += took
                count += len(records)
            print(label, seed, age, count, "requests", total, "paid", round(seconds, 3), "service seconds",
                  round(perf_counter() - begin, 3), "including storage and reloads", flush=True)
            save_json(output / "progress.json", dict(completed_blocks=len(blocks), total_paid=attempts,
                                                     last_service=label, seed=seed, epoch=age))
        del model
    seal = dict(complete=True, simulator_joined=False, blocks=blocks, measurement="full service excluding storage",
                requests=sum(b["requests"] for b in blocks), attempts=attempts, elapsed=perf_counter() - started,
                service_seconds=sum(b["seconds"] for b in blocks), bytes=sum(b["bytes"] for b in blocks),
                schedule=str(dispatch), panel=schedule["panel"], teacher=identity)
    save_json(output / "sealed.json", seal)
    return {k: v for k, v in seal.items() if k not in ("blocks", "teacher")}
