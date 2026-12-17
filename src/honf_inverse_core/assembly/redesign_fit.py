"""Epoch-boundary fitting and recovery for the measured finite-response campaign."""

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

from .local_training import _definition_diff, _equal_tree
from .redesign_objective import DECISION_TERMS
from .redesign_recording import metric_weights, plot_and_link
from .response_fit import CLEAN_STOP_REQUEST, _event, _publish, _recording, _resolved_config, _restore_tables
from .training import learning_rate

CHECKPOINT_SCHEMA = "honf_redesign_fit_v1"
PROVIDER_PATH = "configs/provider.json"


def _batch(table, indices, site):
    result = {key: value.index_select(0, indices) for key, value in table.items()}
    if site == "required":
        result["context"] = result["context_required"]
    elif site == "all":
        result["context"] = torch.ones_like(result["context"])
    return result


def _fit_epoch(model, objective, table, *, epoch, batch_size, definitions, optimizer=None,
               generator=None, gradient_clip=1.0, capture_gradients=False, diagnostic=None, trainable=None):
    training = optimizer is not None
    model.train(training)
    device = next(model.parameters()).device
    size = len(table["term_weights"])
    order = torch.randperm(size, generator=generator) if training else torch.arange(size)
    metric_order = definitions["total_accumulation_order"]
    weights = metric_weights(definitions, epoch)
    active = [name for name in metric_order if weights[name]]
    use_decisions = any(name in DECISION_TERMS for name in active)
    site = {1: "required", 2: "all"}.get(epoch % 10, "plus_eight") if training else "plus_eight"
    batches = math.ceil(size / batch_size)
    sums = torch.zeros(len(metric_order), dtype=torch.float64, device=device)
    companion_terms = [name for name in DECISION_TERMS if name in metric_order]
    companion_sums = torch.zeros((len(companion_terms), 2), dtype=torch.float64, device=device)
    companion_counts = torch.zeros_like(companion_sums, dtype=torch.int64)
    norm = torch.zeros((), dtype=torch.float64, device=device)
    updates = 0
    gradients = {}
    for host_ids, ids in zip(order.split(batch_size), order.to(device).split(batch_size), strict=True):
        batch = _batch(table, ids, site)
        can_update = training and trainable[use_decisions][host_ids].any().item()
        if can_update:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(can_update), torch.autocast(device.type, enabled=False):
            values, extra = objective(model, batch, use_decisions=use_decisions, diagnostics=diagnostic is not None)
            weighted = tuple((values[name] * batch["term_weights"][:, index]).sum() if name in values
                             else norm.new_zeros((), dtype=torch.float32) for index, name in enumerate(metric_order))
            if can_update:
                total = sum(value * weights[name] for name, value in zip(metric_order, weighted, strict=True) if weights[name])
                (total * batches).backward()
                if capture_gradients:
                    for name, parameter in model.named_parameters():
                        if parameter.grad is not None:
                            group = name.split(".", 1)[0]
                            gradients[group] = gradients.get(group, 0) + parameter.grad.detach().square().sum()
                norm += torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip).detach()
                optimizer.step()
                updates += 1
        sums += torch.stack(weighted).detach()
        for index, name in enumerate(companion_terms):
            if name in extra:
                physical, teacher, physical_valid, teacher_valid = extra[name]
                for column, (values, mask) in enumerate(((physical, physical_valid), (teacher, teacher_valid))):
                    measured = mask.any(1)
                    per_state = torch.where(mask, values.detach(), 0.0).sum(1) / mask.sum(1).clamp_min(1)
                    companion_sums[index, column] += per_state.sum()
                    companion_counts[index, column] += measured.sum()
        if diagnostic is not None:
            diagnostic.add(batch, extra["predictions"])

    eligible = table["term_weights"].sum(0).tolist()
    row = {name: value if count and (name in active or name not in DECISION_TERMS) else None
           for name, value, count in zip(metric_order, sums.tolist(), eligible, strict=True)}
    row["total"] = sum(row[name] * weights[name] for name in active) if all(row[name] is not None for name in active) else None
    for name, stats, counts in zip(companion_terms, companion_sums.tolist(), companion_counts.tolist(), strict=True):
        for source, count, total in zip(("physical", "teacher_only"), counts, stats, strict=True):
            row[f"{name}_{source}"] = total / count if count else None
    row.update(epoch=epoch, state_visits=size)
    if training:
        row.update(optimizer_updates=updates, gradient_norm=norm.item() / updates if updates else None,
                   learning_rate=optimizer.param_groups[0]["lr"])
    if any(value is not None and not math.isfinite(value) for value in row.values()):
        raise FloatingPointError(f"Nonfinite redesign fitting statistic at epoch {epoch}")
    gradient_report = {name: math.sqrt(value.item() / updates) for name, value in gradients.items()}
    return row, gradient_report


def fit_redesign(
    model, objective, data, *, definitions, config, run, stop_after, resume, disable_progress,
    monitoring_factory, process_started,
):
    """Fit or resume with the saved scalar schema and full recovery state."""
    config = _resolved_config(config)
    terminal = config["total_epochs"]
    stop = terminal if stop_after is None else stop_after
    if type(stop) is not int or not 1 <= stop <= terminal:
        raise ValueError(f"Stop epoch must be in [1, {terminal}]")
    if config["runtime"]["plot_every_steps"] != 10:
        raise ValueError("Redesign loss curves refresh every 10 epochs")
    run = Path(run)
    run.mkdir(parents=True, exist_ok=True)
    device = next(model.parameters()).device
    if any(parameter.dtype != torch.float32 or parameter.device != device for parameter in model.parameters()):
        raise ValueError("Redesign fits require FP32 model parameters on one device")
    with (run / ".training.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        definitions = _recording(run, config, resume, definitions)
        provider_path = run / PROVIDER_PATH
        if resume:
            saved_provider = json.loads(provider_path.read_text(encoding="utf-8"))
            changes = _definition_diff(saved_provider, data.provider)
            if changes:
                raise ValueError(f"Incompatible redesign provider: {changes}")
        else:
            _atomic_json(provider_path, data.provider)
        receipt = {"pid": os.getpid(), "host": socket.gethostname(), "device": str(device), "stop_after": stop,
                   "started_ns": time_ns(), "preparation_seconds": perf_counter() - process_started}
        status = run / "logs/active_process.json"
        _atomic_json(status, dict(receipt, status="running"))
        _event(run, "resume" if resume else "launch", **receipt)
        try:
            result = _fit_locked(
                model, objective, data, definitions, config, run, stop, resume, disable_progress,
                monitoring_factory, process_started,
            )
        except BaseException as exc:
            _atomic_json(status, dict(receipt, status="failed", ended_ns=time_ns(), error=str(exc)))
            _event(run, "failure", elapsed_seconds=perf_counter() - process_started, error=str(exc))
            raise
        _atomic_json(status, dict(receipt, status=result["stop_reason"], ended_ns=time_ns(), epoch=result["epoch"]))
        _event(run, result["stop_reason"], epoch=result["epoch"], elapsed_seconds=result["process_seconds"])
        return result


def _fit_locked(model, objective, data, definitions, config, run, stop, resume, disable_progress,
                monitoring_factory, process_started):
    device = next(model.parameters()).device
    started = perf_counter()
    period, milestone, terminal = (config[key] for key in ("validation_every_epochs", "checkpoint_every_epochs", "total_epochs"))
    tables = tuple((run / f"metrics/{file}.csv", tuple(column["name"] for column in definitions[f"{kind}_columns"]))
                   for file, kind in (("history", "training"), ("validation", "validation")))
    latest = run / "checkpoints/latest.pt"
    schedule = {"warmup": config["warmup_epochs"], "peak_lr": config["peak_learning_rate"],
                "final_lr": config["final_learning_rate"], "schedule_epochs": terminal}
    seed_all(config["seed"])
    generator = torch.Generator(device="cpu").manual_seed(config["seed"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=schedule["peak_lr"], weight_decay=config["weight_decay"])
    provider_state = {"bank": config["bank_identity"], "sizes": data.provider["sizes"], "definition_file": PROVIDER_PATH}
    state = None
    completed = updates = 0
    best = {"epoch": None, "value": None}
    if resume:
        state = load_trusted_checkpoint(latest)
        if state["schema"] != CHECKPOINT_SCHEMA or state["provider"] != provider_state:
            raise ValueError("Checkpoint and recorded redesign bank differ")
        if not _equal_tree(state["normalization"], data.normalization):
            raise ValueError("Checkpoint and recorded redesign normalization differ")
        completed, updates, best = state["epoch"], state["updates"], state["best"]
        if completed > stop:
            raise ValueError(f"Stop epoch {stop} precedes the saved epoch {completed}")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        generator.set_state(state["sampler"]["generator"])
        restore_rng_state(state["rng"], device=device)
        rate = learning_rate(schedule, completed)
        if (state["scheduler"] != {"epoch": completed, "learning_rate": rate}
                or state["sampler"]["epoch"] != completed or optimizer.param_groups[0]["lr"] != rate):
            raise ValueError("Saved redesign optimizer, scheduler and sampler epochs disagree")
        epochs = list(range(1, completed + 1))
        recovered = _restore_tables(tables, epochs, [epoch for epoch in epochs if epoch % period == 0 or epoch == terminal], completed)
        if recovered:
            _event(run, "recover_scalar_history", epoch=completed, files=recovered)
        _publish(latest, state, run)

    environment = environment_snapshot()
    environment.update(device=str(device), visible_devices=os.getenv("CUDA_VISIBLE_DEVICES"))
    if device.type == "cuda":
        properties = torch.cuda.get_device_properties(device)
        environment.update(gpu_name=properties.name, uuid=str(getattr(properties, "uuid", "unavailable")))
        torch.cuda.reset_peak_memory_stats(device)
    _atomic_json(run / f"environment/start_{completed}_{time_ns()}.json", environment)

    metric_order = definitions["total_accumulation_order"]
    nondecision = [i for i, term in enumerate(metric_order) if term not in DECISION_TERMS]
    train_weights = data.training["term_weights"].cpu()
    trainable = {False: train_weights[:, nondecision].any(1), True: train_weights.any(1)}
    options = {"batch_size": config["batch_size"], "definitions": definitions}
    bar = tqdm(range(completed + 1, stop + 1), desc=run.name, unit="epoch", disable=disable_progress)
    for epoch in bar:
        before_epoch = perf_counter()
        rate = learning_rate(schedule, epoch)
        optimizer.param_groups[0]["lr"] = rate
        review = epoch % period == 0 or epoch == terminal
        training, gradient_report = _fit_epoch(
            model, objective, data.training, epoch=epoch, optimizer=optimizer, generator=generator,
            gradient_clip=config["gradient_clip"], capture_gradients=review, trainable=trainable, **options,
        )
        held = diagnostics = None
        if review:
            diagnostic = monitoring_factory()
            held, _ = _fit_epoch(model, objective, data.monitoring, epoch=epoch, diagnostic=diagnostic, **options)
            score = held[definitions["selection_metric"]]
            if score is not None and (best["epoch"] is None or score < best["value"]):
                best = {"epoch": epoch, "value": score}
            diagnostics = diagnostic.finish(model, data, config["batch_size"])
            diagnostics.update(gradient_rms_by_parameter_group=gradient_report, objective_weights=metric_weights(definitions, epoch))

        request = _pending_clean_stop_request(run, CLEAN_STOP_REQUEST)
        reason = "terminal" if epoch == terminal else "clean_stop" if request else "scheduled_review" if epoch == stop else None
        updates += training["optimizer_updates"]
        append_scalar_rows(*tables[0], [training])
        if held is not None:
            append_scalar_rows(*tables[1], [held])
        state = {
            "schema": CHECKPOINT_SCHEMA, "configuration": config["configuration"], "seed": config["seed"],
            "epoch": epoch, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
            "normalization": data.normalization, "provider": provider_state, "best": best, "updates": updates,
            "sampler": {"epoch": epoch, "generator": generator.get_state()}, "rng": capture_rng_state(device),
            "scheduler": {"epoch": epoch, "learning_rate": rate}, "milestone": epoch % milestone == 0,
            "stop_reason": reason, "clean_stop_request": request,
        }
        if diagnostics is not None:
            _atomic_json(run / f"evaluations/epoch_{epoch}.json", diagnostics)
        _atomic_torch_save(latest, state)
        _publish(latest, state, run)
        if epoch == 1 or epoch % 10 == 0 or review or reason:
            plot_and_link(run, definitions, terminal=reason == "terminal")
        _atomic_json(run / "logs/progress.json", {"epoch": epoch, "stop_after": stop, "total": training["total"],
                     "elapsed_seconds": perf_counter() - started, "last_epoch_seconds": perf_counter() - before_epoch})
        if training["total"] is not None:
            bar.set_postfix(loss=f"{training['total']:.4g}")
        if reason:
            break
    if completed == stop:
        plot_and_link(run, definitions, terminal=state["stop_reason"] == "terminal")
    result = {"epoch": state["epoch"], "start_epoch": completed, "updates": updates, "best": best,
              "stop_reason": state["stop_reason"] or "scheduled_review", "fit_seconds": perf_counter() - started,
              "process_seconds": perf_counter() - process_started,
              "peak_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0}
    _atomic_json(run / "metrics/fit_summary.json", result)
    return result
