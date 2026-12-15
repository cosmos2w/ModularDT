"""Epoch-boundary training and exact resume for conditional assembly."""

import fcntl
import json
import math
import os
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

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

from .batches import Provider
from .network import AssemblyNetwork
from .objective import DIAGNOSTICS, contributions, losses
from .recording import link_history, plot_losses, recording_definitions, validate_definitions
from .types import Normalization, Spec

CONFIGURATIONS = tuple(
    f"{route}_{source}" for route in ("Joint_Context_Flow", "Shared_Query_Assembly") for source in ("Geometry", "HONF")
)


def recipe(configuration, bank_reference):
    if configuration not in CONFIGURATIONS:
        raise ValueError(f"Unknown generator {configuration!r}")
    route, supervision = configuration.rsplit("_", 1)
    return {
        "route": route,
        "supervision": supervision,
        "bank": bank_reference,
        "model_seed": 0,
        "input_seed": 20261215,
        "batch_size": 32,
        "warmup": 20,
        "schedule_epochs": 1000,
        "peak_lr": 3e-4,
        "final_lr": 3e-5,
        "weight_decay": 0.01,
        "clip": 1.0,
        "runtime": {"plot_every_steps": 10},
    }


def learning_rate(config, epoch):
    if epoch <= config["warmup"]:
        return config["peak_lr"] * epoch / config["warmup"]
    t = min(1.0, (epoch - config["warmup"]) / (config["schedule_epochs"] - config["warmup"]))
    return config["final_lr"] + (config["peak_lr"] - config["final_lr"]) * (1 + math.cos(math.pi * t)) / 2


def restore_generator(run, device="cpu"):
    """Independent public inference. No provider, teacher targets or reference states are loaded."""
    state = load_trusted_checkpoint(Path(run) / "checkpoints/latest.pt")
    spec = Spec(**state["spec"])
    model = AssemblyNetwork(spec, state["route"])
    model.load_state_dict(state["model"])
    return model.to(device).eval(), Normalization(**state["normalization"]).to(device)


def _epoch(model, provider, norm, penalty, optimizer, config, definitions, epoch, device, audit):
    lr = learning_rate(config, epoch)
    for group in optimizer.param_groups:
        group["lr"] = lr
    plan = provider.plan(epoch)
    visits = len(plan.rows)
    size = config["batch_size"]
    sums = {}
    for start in range(0, visits, size):
        batch = provider.batch(plan.select(slice(start, start + size)), config["supervision"]).to(device)
        optimizer.zero_grad(set_to_none=True)
        raw, diagnostics = losses(model, batch, norm, penalty)
        weighted, total = contributions(raw, definitions)
        total.backward()
        gradient = torch.nn.utils.clip_grad_norm_(model.parameters(), config["clip"], error_if_nonfinite=True)
        optimizer.step()
        stats = {"train_losses." + k: value * len(batch.count) for k, value in weighted.items()}
        stats["work_counts.gradient_norm"] = gradient
        for key in DIAGNOSTICS:
            stats["train_diagnostics." + key] = diagnostics[key] * (len(batch.count) if key.endswith("_mass") else 1)
        for key, value in stats.items():
            sums[key] = sums.get(key, 0) + value.detach().double()
    totals = dict(zip(sums, torch.stack(list(sums.values())).tolist()))
    row = {
        "epoch": epoch,
        "case_visits": visits,
        "optimizer_updates": math.ceil(visits / size),
        "learning_rates.AdamW": lr,
    }
    for key, value in totals.items():
        if key.startswith("train_losses.") or key.endswith("_mass"):
            row[key] = value / visits
        elif key.startswith("train_diagnostics."):
            row[key] = int(value)
        else:
            row[key] = value
    row["train_loss_total"] = sum(row["train_losses." + key] for key in definitions["training_total_order"])
    if audit is not None:
        _atomic_torch_save(audit / f"draws_{epoch}.pt", asdict(plan))
    return row


def _load_state(run, bank, config, device, model, provider, optimizer, columns):
    state = load_trusted_checkpoint(run / "checkpoints/latest.pt")
    if state["spec"] != asdict(bank.spec) or state["route"] != config["route"]:
        raise ValueError("Incompatible generator input definitions")
    for key, value in state["normalization"].items():
        if not torch.equal(value, getattr(bank.norm, key)):
            raise ValueError(f"Different TRAIN normalization for {key}")
    epoch = state["epoch"]
    if state["scheduler"] != {"completed_epoch": epoch, "lr": learning_rate(config, epoch)}:
        raise ValueError("Saved learning rate or schedule position differs from the training recipe")
    history = run / "metrics/history.csv"
    validate_scalar_header(history, columns)
    if [int(row["epoch"]) for row in read_scalar_rows(history) if int(row["epoch"]) <= epoch] != list(
        range(1, epoch + 1)
    ):
        raise ValueError("Missing or reordered committed training epochs")
    recover_scalar_rows(history, epoch, writer_lock_held=True)
    model.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])
    provider.load_state_dict(state["provider"])
    restore_rng_state(state["rng"], device=device)
    return state["scheduler"]["completed_epoch"], state["updates"]


def fit(
    run: Path, bank, config, penalty, *, stop_after: int, device="cpu", resume=False, audit_draws=False, progress=True
):
    """No implicit continuation. The stop is an absolute epoch and never rescales the schedule."""
    if stop_after < 1:
        raise ValueError("A positive training stop is required")
    run.mkdir(parents=True, exist_ok=True)
    with (run / ".training.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return _fit_locked(run, bank, config, penalty, stop_after, torch.device(device), resume, audit_draws, progress)


def _fit_locked(run, bank, config, penalty, stop, device, resume, audit_draws, progress):
    started = perf_counter()
    cfg = run / "configs/resolved_config.json"
    metrics = run / "configs/metric_definitions.json"
    history = run / "metrics/history.csv"
    checkpoint = run / "checkpoints/latest.pt"
    definitions = recording_definitions()
    if resume:
        saved = json.loads(cfg.read_text())
        if saved != config:
            changed = {
                key: (saved.get(key), config.get(key))
                for key in set(saved) | set(config)
                if saved.get(key) != config.get(key)
            }
            raise ValueError(f"Incompatible training configuration (saved, incoming): {changed}")
        definitions = json.loads(metrics.read_text())
    else:
        if cfg.exists() or history.exists() or checkpoint.exists():
            raise FileExistsError(f"Run already exists. Use explicit resume for {run}")
        _atomic_json(cfg, config)
        _atomic_json(metrics, definitions)
        _atomic_json(run / "environment/source_state.json", source_state_snapshot(Path(__file__).parent))
        _atomic_json(run / "metrics/training_bank.json", bank.diagnostics)
    columns = validate_definitions(definitions, recording_definitions())
    link_history(run)
    seed_all(config["model_seed"])
    torch.use_deterministic_algorithms(True)
    provider = Provider(bank, config["input_seed"])
    model = AssemblyNetwork(bank.spec, config["route"]).to(device)
    norm = bank.norm.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["peak_lr"], weight_decay=config["weight_decay"])
    completed, updates = 0, 0
    if resume:
        completed, updates = _load_state(run, bank, config, device, model, provider, optimizer, columns)
    if stop <= completed:
        raise ValueError(f"Training stop {stop} must exceed restored epoch {completed}")
    environment = environment_snapshot()
    environment.update(device=str(device), visible_devices=os.getenv("CUDA_VISIBLE_DEVICES"))
    if device.type == "cuda":
        environment["uuid"] = str(torch.cuda.get_device_properties(device).uuid)
        torch.cuda.reset_peak_memory_stats(device)
    _atomic_json(run / f"environment/start_{completed:04d}.json", environment)
    summary = {
        "start_epoch": completed,
        "stop_after": stop,
        "parameters": sum(p.numel() for p in model.parameters()),
        "setup_seconds": perf_counter() - started,
        "train_seconds": 0.0,
        "plot_seconds": 0.0,
        "save_seconds": 0.0,
    }
    bar = tqdm(range(completed + 1, stop + 1), desc=run.name, disable=not progress)
    for epoch in bar:
        start = perf_counter()
        row = _epoch(
            model,
            provider,
            norm,
            penalty,
            optimizer,
            config,
            definitions,
            epoch,
            device,
            run / "evaluations" if audit_draws else None,
        )
        trained = perf_counter()
        updates += row["optimizer_updates"]
        append_scalar_rows(history, columns, [row])
        state = {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "normalization": asdict(bank.norm),
            "spec": asdict(bank.spec),
            "route": config["route"],
            "provider": provider.state_dict(),
            "epoch": epoch,
            "updates": updates,
            "scheduler": {"completed_epoch": epoch, "lr": row["learning_rates.AdamW"]},
            "rng": capture_rng_state(device),
        }
        _atomic_torch_save(checkpoint, state)
        if epoch % 100 == 0:
            (checkpoint.parent / f"epoch_{epoch:04d}.pt").hardlink_to(checkpoint)
        saved = perf_counter()
        if epoch == 1 or epoch % config["runtime"]["plot_every_steps"] == 0 or epoch == stop:
            plot_losses(run)
        ended = perf_counter()
        timings = {"train_seconds": trained - start, "save_seconds": saved - trained, "plot_seconds": ended - saved}
        for key, value in timings.items():
            summary[key] += value
        with (run / "logs/timings.jsonl").open("a") as stream:
            print(json.dumps(dict(epoch=epoch, **timings)), file=stream)
        bar.set_postfix(loss=f"{row['train_loss_total']:.5f}")
        _atomic_json(run / "logs/progress.json", {"epoch": epoch, "updates": updates, "stop_after": stop})
    summary.update(
        epoch=stop,
        updates=updates,
        elapsed_seconds=perf_counter() - started,
        peak_allocated_bytes=torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
        peak_reserved_bytes=torch.cuda.max_memory_reserved(device) if device.type == "cuda" else None,
    )
    _atomic_json(run / "metrics/fit_summary.json", summary)
    return summary
