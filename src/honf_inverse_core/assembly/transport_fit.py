"""Epoch-boundary recovery and recording for finite on-policy inverse learning."""

import fcntl
import json
import os
from dataclasses import asdict
from pathlib import Path
from time import perf_counter, time_ns

import torch
from tqdm import tqdm

from honf_runtime.compat import load_trusted_checkpoint
from honf_runtime.reproducibility import environment_snapshot, seed_all, source_state_snapshot
from honf_runtime.scalar_history import (
    append_scalar_rows,
    read_scalar_rows,
    recover_scalar_rows,
    validate_scalar_header,
)
from honf_runtime.training_output import _atomic_json
from honf_runtime.unified_training import _atomic_torch_save, capture_rng_state, restore_rng_state

from .local_recording import link_local_history
from .local_training import _definition_diff, _equal_tree, _snapshot_alias
from .training import learning_rate
from .transport_network import CONFIGURATIONS, MemberTransport
from .transport_recording import definitions, plot, total


def recipe(configuration, sources, *, groups_per_epoch=32, qualification_start=None):
    if configuration not in CONFIGURATIONS or groups_per_epoch not in (16, 32):
        raise ValueError("Unsupported transport comparison")
    return {
        "configuration": configuration,
        "sources": sources,
        "model_seed": 0,
        "input_seed": 20261223,
        "validation_seed": 20261220,
        "groups_per_epoch": groups_per_epoch,
        "batches": 4,
        "replicates": 2,
        "local_weight": [1.0, 0.25, 0.05],
        "curriculum_ends": [100, 500, 1000],
        "precision": "float32",
        "peak_lr": 3e-4,
        "final_lr": 3e-5,
        "warmup": 20,
        "schedule_epochs": 1000,
        "weight_decay": 0.01,
        "clip": 1.0,
        "qualification_start": qualification_start,
        "validation_period": 100,
        "runtime": {"plot_every_steps": 10},
    }


def fit(run, provider, *, stop_after, device, resume=False, progress=True):
    run = Path(run)
    run.mkdir(parents=True, exist_ok=True)
    with (run / ".training.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        receipt = {
            "pid": os.getpid(),
            "started_ns": time_ns(),
            "stop_after": stop_after,
            "resume": resume,
            "device": str(device),
        }
        status = run / "logs/active_process.json"
        _atomic_json(status, dict(receipt, status="running"))
        try:
            result = _fit(run, provider, stop_after, torch.device(device), resume, progress)
        except BaseException as error:
            _atomic_json(status, dict(receipt, status="failed", error=str(error), ended_ns=time_ns()))
            raise
        _atomic_json(status, dict(receipt, status="completed", epoch=result["epoch"], ended_ns=time_ns()))
        return result


def _fit(run, provider, stop, device, resume, progress):
    started = perf_counter()
    cfg = provider.config
    history = run / "metrics/history.csv"
    validation = run / "metrics/validation.csv"
    latest = run / "checkpoints/latest.pt"
    age_offset = cfg["qualification_start"] or 0
    period = cfg["validation_period"]
    identity = {"fit": list(provider.data.fit_ids), "dev": list(provider.data.dev_ids)}
    expected = definitions()
    definition_path = run / "configs/metric_definitions.json"
    init = {"membership": identity, "resolved_config": cfg, "teacher": provider.reader.identity}
    if resume:
        for key, incoming in init.items():
            saved = json.loads((run / f"configs/{key}.json").read_text())
            changes = _definition_diff(saved, incoming)
            if changes:
                raise ValueError(f"Incompatible {key}: {changes}")
        saved = json.loads(definition_path.read_text())
        changes = _definition_diff(saved, expected)
        if changes:
            raise ValueError(f"Incompatible recording definitions: {changes}")
    else:
        if any(path.exists() for path in (definition_path, history, validation, latest)):
            raise FileExistsError("The run already exists. Use explicit resume.")
        for key, value in init.items():
            _atomic_json(run / f"configs/{key}.json", value)
        saved = expected
        _atomic_json(definition_path, saved)
    link_local_history(run)
    training_columns, held_columns = [
        tuple(c["name"] for c in saved[key]) for key in ("training_columns", "validation_columns")
    ]
    seed_all(cfg["model_seed"])
    torch.use_deterministic_algorithms(True)
    model = MemberTransport(provider.encoder.spec).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["peak_lr"], weight_decay=cfg["weight_decay"])
    spec = asdict(provider.encoder.spec)
    normalization = provider.data.normalization
    completed = updates = 0
    best = {"epoch": None, "value": None}
    if resume:
        state = load_trusted_checkpoint(latest)
        if (
            state["spec"] != spec
            or not _equal_tree(state["public_normalization"], normalization)
            or state["configuration"] != cfg["configuration"]
        ):
            raise ValueError("Saved policy, configuration or normalization changed")
        completed, updates, best = state["epoch"], state["updates"], state["best"]
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        provider.load_state_dict(state["provider"])
        restore_rng_state(state["rng"], device=device)
        if (
            provider.completed != completed
            or state["schedule_age"] != completed + age_offset
            or optimizer.param_groups[0]["lr"] != learning_rate(cfg, completed + age_offset)
        ):
            raise ValueError("Inconsistent saved sampler, optimizer or schedule age")
        epochs = list(range(1, completed + 1))
        for path, columns, requested in (
            (history, training_columns, epochs),
            (validation, held_columns, [i for i in epochs if (i + age_offset) % period == 0]),
        ):
            validate_scalar_header(path, columns)
            if [int(r["epoch"]) for r in read_scalar_rows(path) if int(r["epoch"]) <= completed] != requested:
                raise ValueError(f"Missing or reordered committed rows in {path}")
            recover_scalar_rows(path, completed, writer_lock_held=True)
        if (completed + age_offset) % period == 0:
            _snapshot_alias(latest, latest.parent / f"epoch_{completed:04d}.pt")
        if best["epoch"] == completed:
            _snapshot_alias(latest, latest.parent / "best.pt")
        del state
    if not completed < stop <= cfg["schedule_epochs"] - age_offset:
        raise ValueError("Segment must advance the saved epoch inside the declared schedule")
    environment = environment_snapshot()
    environment.update(
        device=str(device),
        visible_devices=os.getenv("CUDA_VISIBLE_DEVICES"),
        source=source_state_snapshot(Path(__file__).parent),
    )
    if device.type == "cuda":
        properties = torch.cuda.get_device_properties(device)
        environment.update(uuid=str(properties.uuid), gpu_name=properties.name)
        torch.cuda.reset_peak_memory_stats(device)
    _atomic_json(run / f"environment/start_{completed:04d}.json", environment)
    bar = tqdm(range(completed + 1, stop + 1), desc=run.name, disable=not progress)
    for epoch in bar:
        age = epoch + age_offset
        begin = perf_counter()
        for group in optimizer.param_groups:
            group["lr"] = learning_rate(cfg, age)
        row = provider.epoch(model, epoch, device, optimizer)
        row["total"] = total(row, saved)
        trained = perf_counter()
        held = None
        if age % period == 0:
            with torch.no_grad():
                held = provider.epoch(model, epoch, device)
            held["total"] = total(held, saved, validation=True)
            if best["epoch"] is None or held["total"] < best["value"]:
                best = {"epoch": epoch, "value": held["total"]}
        validated = perf_counter()
        if epoch == stop and any(not torch.isfinite(p).all() for p in model.parameters()):
            raise FloatingPointError("Nonfinite inverse weights")
        if not provider.qualification:
            provider.save_actions(run, epoch)
        append_scalar_rows(history, training_columns, [row])
        if held is not None:
            append_scalar_rows(validation, held_columns, [held])
        updates += row["optimizer_updates"]
        _atomic_torch_save(
            latest,
            {
                "configuration": cfg["configuration"],
                "spec": spec,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "public_normalization": normalization,
                "provider": provider.state_dict(),
                "rng": capture_rng_state(device),
                "epoch": epoch,
                "updates": updates,
                "schedule_age": age,
                "best": best,
            },
        )
        if provider.qualification:
            _atomic_torch_save(run / f"metrics/draws_{epoch:04d}.pt", {"batches": provider.examples})
        if held is not None:
            _snapshot_alias(latest, latest.parent / f"epoch_{epoch:04d}.pt")
            _atomic_json(run / f"metrics/exposures_{epoch:04d}.json", dict(provider.exposures))
        if best["epoch"] == epoch:
            _snapshot_alias(latest, latest.parent / "best.pt")
        if age == cfg["schedule_epochs"]:
            _snapshot_alias(latest, latest.parent / "final.pt")
        recorded = perf_counter()
        if epoch == 1 or epoch % cfg["runtime"]["plot_every_steps"] == 0 or held is not None or epoch == stop:
            plot(run)
        now = perf_counter()
        timing = {
            "epoch": epoch,
            "training_seconds": trained - begin,
            "validation_seconds": validated - trained,
            "recording_seconds": recorded - validated,
            "plot_seconds": now - recorded,
            "seconds": now - begin,
            "peak_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0,
        }
        with (run / "logs/timings.jsonl").open("a") as stream:
            print(json.dumps(timing), file=stream)
        _atomic_json(run / "logs/progress.json", dict(timing, stop_after=stop, elapsed_seconds=now - started))
        bar.set_postfix(cost=f"{row['total']:.4f}", hits=row["passes"])
    return {
        "start_epoch": completed,
        "epoch": stop,
        "updates": updates,
        "best": best,
        "peak_bytes": timing["peak_bytes"],
        "parameters": sum(p.numel() for p in model.parameters()),
        "fit_seconds": perf_counter() - started,
        "stop_reason": "terminal" if age == cfg["schedule_epochs"] else "scheduled_review",
    }
