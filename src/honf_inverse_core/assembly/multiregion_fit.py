"""Fit and resume the Round 7 response, proposal and decision configurations."""

import fcntl
import json
import math
import os
import socket
from pathlib import Path
from time import perf_counter, time_ns

import torch
from tqdm import tqdm

from honf_runtime.compat import load_trusted_checkpoint
from honf_runtime.reproducibility import environment_snapshot, seed_all
from honf_runtime.scalar_history import append_scalar_rows
from honf_runtime.training_output import _atomic_json
from honf_runtime.unified_training import (
    _atomic_torch_save,
    _pending_clean_stop_request,
    capture_rng_state,
    restore_rng_state,
)

from .local_training import _definition_diff, _snapshot_alias
from .multiregion_recording import plot_and_link, recording_definitions
from .response_fit import CLEAN_STOP_REQUEST, _event, _publish, _recording, _restore_tables
from .training import learning_rate

CHECKPOINT_SCHEMA = "honf_multiregion_fit_v1"
PROVIDER_PATH = "configs/provider.json"
SEEDS = (0, 1, 2)
TOTAL_EPOCHS = 1000
REVIEW_EPOCHS = (100, 500, TOTAL_EPOCHS)
TECHNICAL_EPOCHS = 256
VALIDATION_SPLITS = ("monitoring", "training_diagnostic")


def resolved_configuration(*, configuration, seed, bank, dimensions, parents, technical, recipe=None):
    return {
        "configuration": configuration, "seed": seed, "bank": str(bank), "dimensions": dimensions,
        "parents": parents, "recipe": recipe, "technical": technical, "total_epochs": TOTAL_EPOCHS,
        "review_epochs": list(REVIEW_EPOCHS), "checkpoint_every_epochs": 100, "batch_size": 32,
        "optimizer": {"kind": "AdamW", "weight_decay": 0.01, "gradient_clip": 1.0},
        "schedule": {"warmup": 20, "peak_lr": 3e-4, "final_lr": 3e-5, "schedule_epochs": TOTAL_EPOCHS},
        "runtime": {"plot_every_steps": 10},
    }


def stop_epoch(config, stop_after, terminal_epoch=None):
    limit = (config.get("technical_limit", TECHNICAL_EPOCHS) if config["technical"]
             else terminal_epoch if terminal_epoch is not None else config["total_epochs"])
    stop = limit if stop_after is None and not config["technical"] else stop_after
    if type(stop) is not int or not 1 <= stop <= limit:
        raise ValueError(f"Supply stop epoch in [1, {limit}]")
    return stop


def _review(config, epoch):
    return (config["technical"] and config.get("technical_review_every_epoch", True)
            or epoch in config["review_epochs"])


def _fit_epoch(model, objective, data, split, *, epoch, batch_size, definitions, device,
               optimizer=None, generator=None, trainable=(), gradient_clip=1.0, capture_gradients=False):
    training = optimizer is not None
    model.train(training)
    size = data.size(split)
    order = torch.randperm(size, generator=generator) if training else torch.arange(size)
    names = definitions["total_accumulation_order"]
    weights = {term["name"]: term["weight"] for term in definitions["loss_terms"]}
    fixed_denominator = definitions.get("fixed_base_denominator", False)
    sums = torch.zeros(len(names), dtype=torch.float64, device=device)
    counts = torch.zeros(len(names), dtype=torch.int64, device=device)
    gradient_norm = torch.zeros((), dtype=torch.float64, device=device)
    gradients = {}
    updates = 0
    for indices in order.split(batch_size):
        batch = data.batch(split, indices, epoch=epoch if training else 0, device=device)
        with torch.set_grad_enabled(training), torch.autocast(device.type, enabled=False):
            losses = objective(model, batch)
            if losses.keys() != set(names):
                raise ValueError(f"Loss terms differ from saved definitions: {sorted(losses)} versus {names}")
            values = torch.stack([losses[name][0] for name in names])
            valid = torch.stack([losses[name][1] for name in names])
            if values.shape != (len(names), len(indices)) or valid.shape != values.shape or valid.dtype != torch.bool:
                raise ValueError("Each term must supply a loss and a boolean eligibility value per base")
            eligible = valid.sum(dim=1)
            masked = torch.where(valid, values, 0.0)
            if training and (fixed_denominator or eligible.any().item()):
                optimizer.zero_grad(set_to_none=True)
                denominator = len(indices) if fixed_denominator else eligible.clamp_min(1)
                means = masked.sum(dim=1) / denominator
                loss = sum(value * weights[name] for name, value in zip(names, means, strict=True))
                loss.backward()
                if capture_gradients:
                    for name, parameter in trainable:
                        if parameter.grad is not None:
                            group = name.partition(".")[0]
                            gradients[group] = gradients.get(group, 0) + parameter.grad.detach().square().sum()
                norm = torch.nn.utils.clip_grad_norm_(
                    [parameter for _, parameter in trainable], gradient_clip, error_if_nonfinite=True,
                )
                gradient_norm += norm.detach()
                optimizer.step()
                updates += 1
        sums += masked.detach().sum(dim=1, dtype=torch.float64)
        counts += eligible

    numbers = counts.tolist()
    denominators = [size] * len(names) if fixed_denominator else numbers
    row = {name: value / n if n else None
           for name, value, n in zip(names, sums.tolist(), denominators, strict=True)}
    row["total"] = sum(row[name] * weights[name] for name in names) if all(denominators) else None
    row.update({f"{name}_eligible": n for name, n in zip(names, numbers, strict=True)})
    row.update(epoch=epoch, base_visits=size)
    if training:
        row.update(optimizer_updates=updates, learning_rate=optimizer.param_groups[0]["lr"],
                   gradient_norm=gradient_norm.item() / updates if updates else None)
    if any(value is not None and not math.isfinite(value) for value in row.values()):
        raise FloatingPointError(f"Nonfinite {split} loss or gradient at epoch {epoch}")
    gradient_report = {name: math.sqrt(value.item() / updates) for name, value in gradients.items()}
    if any(not math.isfinite(value) for value in gradient_report.values()):
        raise FloatingPointError(f"Nonfinite gradient diagnostic at epoch {epoch}")
    return row, gradient_report


def fit_multiregion(model, objective, data, *, terms, config, run, stop_after=None, resume=False,
                    disable_progress=False, process_started=None, epoch_fn=_fit_epoch,
                    definitions=None, checkpoint_schema=CHECKPOINT_SCHEMA, terminal_epoch=None,
                    plotter=plot_and_link, review_diagnostics=None, runtime_receipt=None):
    """Run the saved objective with a locked writer and checkpoint-bound scalar tables."""
    start = perf_counter() if process_started is None else process_started
    config = json.loads(json.dumps(config, allow_nan=False))
    stop = stop_epoch(config, stop_after, terminal_epoch)
    terminal = config["total_epochs"] if terminal_epoch is None else terminal_epoch
    if config["runtime"]["plot_every_steps"] != 10:
        raise ValueError("Round 7 loss curves refresh every ten completed epochs")
    if any(data.size(split) < 1 for split in ("training", "monitoring")):
        raise ValueError("Training and fixed development monitor each require eligible bases")
    device = next(model.parameters()).device
    if any(parameter.dtype != torch.float32 or parameter.device != device for parameter in model.parameters()):
        raise ValueError("Round 7 fits require FP32 parameters on one device")
    run = Path(run)
    run.mkdir(parents=True, exist_ok=True)
    with (run / ".training.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        definitions = _recording(run, config, resume, definitions or recording_definitions(terms))
        provider_path = run / PROVIDER_PATH
        provider = json.loads(json.dumps(data.provider, allow_nan=False))
        if resume:
            changes = _definition_diff(json.loads(provider_path.read_text(encoding="utf-8")), provider)
            if changes:
                raise ValueError(f"Incompatible Round 7 provider: {changes}")
        else:
            _atomic_json(provider_path, provider)
        receipt = {
            "pid": os.getpid(), "host": socket.gethostname(), "device": str(device), "stop_after": stop,
            "started_ns": time_ns(), "preparation_seconds": perf_counter() - start,
            **(runtime_receipt or {}),
        }
        status = run / "logs/active_process.json"
        _atomic_json(status, dict(receipt, status="running"))
        _event(run, "resume" if resume else "launch", **receipt)
        try:
            result = _fit_locked(
                model, objective, data, config, definitions, run, stop=stop, resume=resume,
                disable_progress=disable_progress, process_started=start, device=device,
                epoch_fn=epoch_fn, checkpoint_schema=checkpoint_schema, terminal=terminal,
                plotter=plotter, review_diagnostics=review_diagnostics,
            )
        except BaseException as error:
            _atomic_json(status, dict(receipt, status="failed", ended_ns=time_ns(), error=str(error)))
            _event(run, "failure", elapsed_seconds=perf_counter() - start, error=str(error))
            raise
        _atomic_json(status, dict(receipt, status=result["stop_reason"], ended_ns=time_ns(), epoch=result["epoch"]))
        _event(run, result["stop_reason"], epoch=result["epoch"], elapsed_seconds=result["process_seconds"])
        return result


def _publish_checkpoint(latest, state, run):
    if state["epoch"] == 0:
        _snapshot_alias(latest, latest.parent / "initial.pt")
    _publish(latest, state, run)
    if state["review"] is not None and (state["milestone"] or state["stop_reason"]):
        _atomic_json(run / f"evaluations/epoch_{state['epoch']}.json", state["review"])


def _fit_locked(model, objective, data, config, definitions, run, *, stop, resume, disable_progress,
                process_started, device, epoch_fn, checkpoint_schema, terminal, plotter, review_diagnostics):
    started = perf_counter()
    schedule = config["schedule"]
    checkpoint_interval = config["checkpoint_every_epochs"]
    splits = tuple(split for split in VALIDATION_SPLITS if data.size(split))
    tables = tuple(
        (run / f"metrics/{file}.csv", tuple(column["name"] for column in definitions[f"{kind}_columns"]))
        for file, kind in (("history", "training"), ("validation", "validation"))
    )
    latest = run / "checkpoints/latest.pt"
    seed_all(config["seed"])
    generator = torch.Generator(device="cpu").manual_seed(config["seed"])
    trainable = tuple((name, param) for name, param in model.named_parameters() if param.requires_grad)
    optimizer = torch.optim.AdamW([param for _, param in trainable], lr=schedule["peak_lr"],
                                  weight_decay=config["optimizer"]["weight_decay"])
    normalization = json.loads(json.dumps(data.normalization, allow_nan=False))
    save_provider = getattr(data, "state_dict", None)
    load_provider = getattr(data, "load_state_dict", None)
    if (save_provider is None) != (load_provider is None):
        raise TypeError("A stateful Round 7 provider must supply both state_dict and load_state_dict")
    identity = {
        "schema": checkpoint_schema, "configuration": config["configuration"], "seed": config["seed"],
        "bank": config["bank"], "dimensions": config["dimensions"], "parents": config["parents"],
        "normalization": normalization, "provider": PROVIDER_PATH,
        "trainable_parameters": [name for name, _ in trainable],
        "parameter_counts": {"trainable": sum(param.numel() for _, param in trainable),
                             "total": sum(param.numel() for param in model.parameters())},
    }
    completed = updates = visits = 0
    best = {"epoch": None, "value": None, "partition": None}
    title = f"{config['configuration'].replace('_', ' ')} seed {config['seed']}"

    def commit(epoch, rate, reason=None, request=None, review=None):
        checkpoint = {
            **identity, "epoch": epoch, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
            "best": best, "counters": {"optimizer_updates": updates, "base_visits": visits},
            "provider_state": save_provider() if save_provider is not None else None,
            "sampler": {"epoch": epoch, "generator": generator.get_state()}, "rng": capture_rng_state(device),
            "scheduler": {"epoch": epoch, "learning_rate": rate},
            "milestone": epoch > 0 and epoch % checkpoint_interval == 0,
            "stop_reason": reason, "clean_stop_request": request, "review": review,
        }
        _atomic_torch_save(latest, checkpoint)
        _publish_checkpoint(latest, checkpoint, run)
        return checkpoint

    if resume:
        state = load_trusted_checkpoint(latest)
        changes = _definition_diff({key: state.get(key) for key in identity}, identity)
        if changes:
            raise ValueError(f"Incompatible Round 7 checkpoint: {changes}")
        completed, best = state["epoch"], state["best"]
        if completed > stop:
            raise ValueError(f"Stop epoch {stop} precedes the saved epoch {completed}")
        updates, visits = (state["counters"][key] for key in ("optimizer_updates", "base_visits"))
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        generator.set_state(state["sampler"]["generator"])
        if load_provider is not None:
            load_provider(state["provider_state"])
        elif state["provider_state"] is not None:
            raise ValueError("Round 7 checkpoint contains state for a different provider")
        restore_rng_state(state["rng"], device=device)
        rate = learning_rate(schedule, completed) if completed else schedule["peak_lr"]
        if (state["scheduler"] != {"epoch": completed, "learning_rate": rate}
                or state["sampler"]["epoch"] != completed or optimizer.param_groups[0]["lr"] != rate):
            raise ValueError("Saved optimizer, scheduler and sampler epochs disagree")
        epochs = list(range(1, completed + 1))
        held_epochs = [epoch for epoch in epochs if _review(config, epoch) for _ in splits]
        recovered = _restore_tables(tables, epochs, held_epochs, completed)
        if recovered:
            _event(run, "recover_scalar_history", epoch=completed, files=recovered)
        _publish_checkpoint(latest, state, run)
        if completed and (completed == stop or not (run / "plots/training/loss_curves_initial.pdf").is_file()):
            plotter(run, definitions, title=title, stop_reason=state["stop_reason"])
    else:
        state = commit(0, schedule["peak_lr"])

    environment = environment_snapshot()
    environment.update(device=str(device), visible_devices=os.getenv("CUDA_VISIBLE_DEVICES"))
    if device.type == "cuda":
        properties = torch.cuda.get_device_properties(device)
        environment.update(gpu_name=properties.name, uuid=str(getattr(properties, "uuid", "unavailable")))
        torch.cuda.reset_peak_memory_stats(device)
    _atomic_json(run / f"environment/start_{completed}_{time_ns()}.json", environment)

    epoch_options = {"batch_size": config["batch_size"], "definitions": definitions, "device": device}
    with tqdm(range(completed + 1, stop + 1), desc=title, unit="epoch", disable=disable_progress) as progress:
        for epoch in progress:
            before = perf_counter()
            rate = learning_rate(schedule, epoch)
            optimizer.param_groups[0]["lr"] = rate
            review = _review(config, epoch)
            training, gradients = epoch_fn(
                model, objective, data, "training", epoch=epoch, optimizer=optimizer, generator=generator,
                trainable=trainable, gradient_clip=config["optimizer"]["gradient_clip"], capture_gradients=review,
                **epoch_options,
            )
            if not training["optimizer_updates"]:
                raise ValueError(f"No eligible training labels at epoch {epoch}")
            measurements = []
            for split in splits if review else ():
                held, _ = epoch_fn(model, objective, data, split, epoch=epoch, **epoch_options)
                measurements.append(dict(held, partition=split))
            selected = next((row for row in measurements if row["total"] is not None), None)
            if selected is not None:
                partition, score = selected["partition"], selected["total"]
                improves = best["value"] is None or (partition == best["partition"] and score < best["value"])
                replaces_proxy = partition == "monitoring" and best["partition"] != "monitoring"
                if improves or replaces_proxy:
                    best = {"epoch": epoch, "value": score, "partition": partition}
            report = {"epoch": epoch, "panels": measurements, "gradient_rms_by_parameter_group": gradients} if review else None
            if report is not None and review_diagnostics is not None:
                report.update(review_diagnostics(model, data, epoch))
            request = _pending_clean_stop_request(run, CLEAN_STOP_REQUEST)
            reason = ("terminal" if epoch == terminal else "clean_stop" if request
                      else "scheduled_review" if epoch == stop else None)
            updates += training["optimizer_updates"]
            visits += training["base_visits"]
            append_scalar_rows(*tables[0], [training])
            append_scalar_rows(*tables[1], measurements)
            state = commit(epoch, rate, reason, request, report)
            if epoch == 1 or epoch % config["runtime"]["plot_every_steps"] == 0 or review or reason:
                plotter(run, definitions, title=title, stop_reason=reason)
            _atomic_json(run / "logs/progress.json", {
                "epoch": epoch, "stop_after": stop, "total": training["total"],
                "elapsed_seconds": perf_counter() - started, "last_epoch_seconds": perf_counter() - before,
            })
            if training["total"] is not None:
                progress.set_postfix(loss=f"{training['total']:.4g}", refresh=False)
            if reason:
                break

    result = {
        "epoch": state["epoch"], "start_epoch": completed, "counters": state["counters"], "best": best,
        "stop_reason": state["stop_reason"] or "scheduled_review", "parameter_counts": identity["parameter_counts"],
        "fit_seconds": perf_counter() - started, "process_seconds": perf_counter() - process_started,
        "peak_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0,
    }
    _atomic_json(run / "metrics/fit_summary.json", result)
    return result
