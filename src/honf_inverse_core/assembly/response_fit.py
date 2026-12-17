"""Matched signed-response fitting on fixed factual and paired edit banks."""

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
from honf_runtime.reproducibility import environment_snapshot, seed_all, source_state_snapshot
from honf_runtime.scalar_history import (
    append_scalar_rows,
    read_scalar_rows,
    recover_scalar_rows,
    validate_scalar_header,
)
from honf_runtime.training_output import _atomic_json
from honf_runtime.unified_training import (
    _atomic_torch_save,
    _cpu_tree,
    _pending_clean_stop_request,
    capture_rng_state,
    restore_rng_state,
)

from .local_recording import link_local_history
from .local_training import _definition_diff, _equal_tree, _snapshot_alias
from .response_recording import SOURCES, TERMS, plot_loss_curves, recording_definitions, total
from .training import learning_rate

CONFIG_PATH = "configs/resolved_config.json"
DEFINITION_PATH = "configs/metric_definitions.json"
CLEAN_STOP_REQUEST = "CLEAN_STOP_REQUEST.json"


def _resolved_config(config):
    defaults = {
        "batch_size": 32,
        "total_epochs": 1000,
        "warmup_epochs": 20,
        "peak_learning_rate": 3e-4,
        "final_learning_rate": 3e-5,
        "weight_decay": 0.01,
        "gradient_clip": 1.0,
        "validation_every_epochs": 100,
        "checkpoint_every_epochs": 100,
    }
    resolved = {**defaults, **config, "runtime": {"plot_every_steps": 10, **config.get("runtime", {})}}
    resolved = json.loads(json.dumps(resolved, allow_nan=False))
    for key in ("batch_size", "total_epochs", "validation_every_epochs", "checkpoint_every_epochs"):
        if type(resolved[key]) is not int or resolved[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    interval = resolved["runtime"]["plot_every_steps"]
    if type(interval) is not int or interval < 1:
        raise ValueError("runtime.plot_every_steps must be a positive epoch interval")
    warmup = resolved["warmup_epochs"]
    if type(warmup) is not int or not 0 <= warmup < resolved["total_epochs"]:
        raise ValueError("warmup_epochs must precede total_epochs")
    if not 0 < resolved["final_learning_rate"] <= resolved["peak_learning_rate"]:
        raise ValueError("Learning rates must be positive and final_learning_rate cannot exceed peak_learning_rate")
    if resolved["gradient_clip"] <= 0 or resolved["weight_decay"] < 0:
        raise ValueError("gradient_clip must be positive and weight_decay must be nonnegative")
    if type(resolved.get("seed")) is not int or not 0 <= resolved["seed"] < 2**32:
        raise ValueError("seed must be an integer between 0 and 2**32 - 1")
    return resolved


def _packed_sizes(packed, device):
    factual, paired = packed
    if not factual or factual.keys() != paired.keys():
        raise ValueError("Factual and paired packs must contain the same tensor keys")
    sizes = tuple(next(iter(source.values())).shape[0] for source in packed)
    for key in factual:
        left, right = factual[key], paired[key]
        if (
            left.shape != (sizes[0], *right.shape[1:])
            or right.shape[0] != sizes[1]
            or left.dtype != right.dtype
            or left.device != device
            or right.device != device
        ):
            raise ValueError(f"Incompatible packed source tensors for {key}")
    return sizes


def _batch_slices(sizes, batch_size):
    """Use each source's shuffled order once, mixing proportional counts throughout the epoch."""
    count = sum(sizes)
    for start in range(0, count, batch_size):
        stop = min(start + batch_size, count)
        factual_start, factual_stop = start * sizes[0] // count, stop * sizes[0] // count
        yield slice(factual_start, factual_stop), slice(start - factual_start, stop - factual_stop)


def _epoch(
    model,
    loss,
    packed,
    sizes,
    *,
    batch_size,
    definitions,
    optimizer=None,
    generator=None,
    masks=None,
    gradient_clip=1.0,
):
    training = optimizer is not None
    model.train(training)
    device = next(model.parameters()).device
    orders = tuple(torch.randperm(size, generator=generator) if training else torch.arange(size) for size in sizes)
    device_orders = tuple(order.to(device) for order in orders)
    slices = list(_batch_slices(sizes, batch_size))
    weights = torch.tensor(
        list(zip(*(definitions["source_weights"][name] for name in TERMS))),
        dtype=torch.float32,
        device=device,
    )
    if training:
        mask_counts = torch.stack([mask.sum(0) for mask in masks])
        coefficients = weights * len(slices) / mask_counts.clamp_min(1)
        usable = tuple(mask.any(dim=1).cpu() for mask in masks)
    sums = torch.zeros_like(weights, dtype=torch.float64)
    counts = torch.zeros_like(weights, dtype=torch.int64)
    labelled = torch.zeros(len(SOURCES), dtype=torch.int64, device=device)
    mismatch = torch.zeros((), dtype=torch.bool, device=device)
    norm_sum = torch.zeros((), dtype=torch.float64, device=device)
    updates = 0
    for batch_slices in slices:
        indices = tuple(order[part] for order, part in zip(device_orders, batch_slices))
        factual_count = len(indices[0])
        batch = {
            key: torch.cat([src[key].index_select(0, part) for src, part in zip(packed, indices)]) for key in packed[0]
        }
        can_update = training and any(
            valid[order[part]].any() for valid, order, part in zip(usable, orders, batch_slices)
        )
        if can_update:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(can_update), torch.autocast(device.type, enabled=False):
            result = loss(model, batch)
            values = torch.stack([result[name] for name in TERMS], dim=1)
            eligible = torch.stack([result[f"{name}_eligible"] for name in TERMS], dim=1)
            if (
                eligible.dtype != torch.bool
                or eligible.shape != values.shape
                or eligible.shape
                != (
                    sum(map(len, indices)),
                    len(TERMS),
                )
            ):
                raise ValueError("Response loss must return one value and boolean eligibility per term and base")
            if training:
                expected = torch.cat([mask.index_select(0, part) for mask, part in zip(masks, indices)])
                mismatch |= (expected != eligible).any()
            mismatch |= eligible[:factual_count, TERMS.index("bands")].any()
            masked = torch.where(eligible, values.float(), 0.0)
            batch_totals = torch.stack((masked[:factual_count].sum(0), masked[factual_count:].sum(0)))
            if can_update:
                batch_means = (batch_totals * coefficients).sum(0)
                objective = total(dict(zip(TERMS, batch_means.unbind())), definitions)
                objective.backward()
                norm_sum += torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip).detach()
                optimizer.step()
                updates += 1
        sums += batch_totals.detach()
        for source, portion in enumerate((eligible[:factual_count], eligible[factual_count:])):
            counts[source] += portion.sum(0)
            labelled[source] += portion.any(dim=1).sum()
    if mismatch.item():
        raise ValueError("Response loss eligibility differs from the packed labels or marks factual bands eligible")
    numerators, denominators, n_labelled = sums.tolist(), counts.tolist(), labelled.tolist()
    row = {}
    for name, numerator, count in zip(TERMS, zip(*numerators), zip(*denominators)):
        required = [
            (weight, value, n)
            for weight, value, n in zip(definitions["source_weights"][name], numerator, count)
            if weight
        ]
        if any(not math.isfinite(value) for _, value, _ in required):
            raise FloatingPointError(f"Nonfinite {name} loss")
        row[name] = sum(weight * value / n for weight, value, n in required) if all(n for _, _, n in required) else None
    row["total"] = total(row, definitions)
    for source, name in enumerate(SOURCES):
        row[f"{name}_visited"] = sizes[source]
        row[f"{name}_unlabelled"] = sizes[source] - n_labelled[source]
        for term, count in zip(TERMS, denominators[source]):
            if name == "paired" or term != "bands":
                row[f"{name}_{term}_eligible"] = count
    if training:
        mean_norm = norm_sum.item() / updates if updates else None
        if mean_norm is not None and not math.isfinite(mean_norm):
            raise FloatingPointError("Nonfinite response gradient norm")
        row.update(optimizer_updates=updates, learning_rate=optimizer.param_groups[0]["lr"], gradient_norm=mean_norm)
    return row


def _recording(run, resolved, resume, expected):
    config_path = run / CONFIG_PATH
    definition_path = run / DEFINITION_PATH
    if not resume:
        if any(
            (run / name).exists()
            for name in (
                CONFIG_PATH,
                DEFINITION_PATH,
                "checkpoints/latest.pt",
                "metrics/history.csv",
                "metrics/validation.csv",
            )
        ):
            raise FileExistsError(f"Response run already exists at {run}. Use explicit resume.")
        _atomic_json(config_path, resolved)
        _atomic_json(definition_path, expected)
        _atomic_json(run / "environment/source_state.json", source_state_snapshot(Path(__file__).parent))
        return expected
    saved_config = json.loads(config_path.read_text(encoding="utf-8"))
    changes = _definition_diff(
        {key: val for key, val in saved_config.items() if key != "runtime"},
        {key: val for key, val in resolved.items() if key != "runtime"},
    )
    if changes:
        raise ValueError(f"Incompatible scientific configuration: {changes}")
    saved = json.loads(definition_path.read_text(encoding="utf-8"))
    changes = _definition_diff(saved, expected)
    if changes:
        raise ValueError(f"Incompatible recording definitions: {changes}")
    return saved


def _restore_tables(tables, training_epochs, validation_epochs, completed):
    recovered = []
    for (path, columns), epochs in zip(tables, (training_epochs, validation_epochs)):
        if path.is_file():
            with path.open("rb") as stream:
                if stream.readline().endswith(b"\n"):
                    validate_scalar_header(path, columns)
        committed = [int(row["epoch"]) for row in read_scalar_rows(path) if int(row["epoch"]) <= completed]
        if committed != epochs:
            raise ValueError(f"Missing or reordered committed epochs in {path}: {committed} versus {epochs}")
        evidence = recover_scalar_rows(path, completed, writer_lock_held=True)
        if evidence is not None:
            recovered.append(evidence.name)
    return recovered


def _publish(latest, state, run):
    epoch = state["epoch"]
    if state["milestone"]:
        _snapshot_alias(latest, latest.parent / f"epoch_{epoch}.pt")
    if state["best"]["epoch"] == epoch:
        _snapshot_alias(latest, latest.parent / "best.pt")
    if state["stop_reason"]:
        alias = "final.pt" if state["stop_reason"] == "terminal" else "clean_stop.pt"
        _snapshot_alias(latest, latest.parent / alias)
    if state["clean_stop_request"]:
        _atomic_json(run / "clean_stop_acknowledged.json", {**state["clean_stop_request"], "epoch": epoch})


def _event(run, event, **fields):
    with (run / "logs/events.jsonl").open("a", encoding="utf-8") as stream:
        print(json.dumps({"event": event, "time_ns": time_ns(), **fields}, allow_nan=False), file=stream)


def fit_response(
    model,
    loss,
    *,
    train,
    validation,
    run,
    config,
    train_eligible,
    normalization,
    resume=False,
    stop_after=None,
    disable_progress=False,
    definitions=None,
):
    """Fit a response model with packed device-resident factual and paired base tensors.

    The caller provides a model initialized with the declared seed, split packs in factual/paired order,
    and immutable training masks keyed by field, operation and bands. The loss returns tensors of
    shape [bases] with the three term names and their corresponding `<name>_eligible` masks. The
    banks, panel and model identity belong in the supplied resolved configuration. Runtime device
    selection comes from the supplied model and tensors.
    """
    device = next(model.parameters()).device
    sizes = _packed_sizes(train, device), _packed_sizes(validation, device)
    if not all(parameter.dtype == torch.float32 and parameter.device == device for parameter in model.parameters()):
        raise ValueError("Response training requires all model parameters in FP32 on one device")
    masks = tuple(torch.stack([source[name] for name in TERMS], dim=1).to(device) for source in train_eligible)
    if (
        len(masks) != len(SOURCES)
        or any(mask.dtype != torch.bool or mask.shape != (size, len(TERMS)) for mask, size in zip(masks, sizes[0]))
        or masks[0][:, TERMS.index("bands")].any().item()
    ):
        raise ValueError("Training eligibility must be boolean per base and term, with no factual bands")
    provider = {"sizes": sizes, "train_eligible_counts": [mask.sum(0).tolist() for mask in masks]}
    if not any(sum(counts) for counts in provider["train_eligible_counts"]):
        raise ValueError("The response training bank has no labelled bases")
    return fit_packed(
        model,
        loss,
        train=train,
        validation=validation,
        run=run,
        config=config,
        provider=provider,
        masks=masks,
        normalization=normalization,
        definitions=definitions or recording_definitions(),
        epoch_fn=_epoch,
        resume=resume,
        stop_after=stop_after,
        disable_progress=disable_progress,
    )


def fit_packed(
    model,
    loss,
    *,
    train,
    validation,
    run,
    config,
    provider,
    masks,
    normalization,
    definitions,
    epoch_fn,
    resume,
    stop_after,
    disable_progress,
):
    """Use the same locked checkpoint, schedule and ordered recording for all packed objectives."""
    config = _resolved_config(config)
    stop = config["total_epochs"] if stop_after is None else stop_after
    if type(stop) is not int or not 1 <= stop <= config["total_epochs"]:
        raise ValueError("stop_after must be a positive epoch inside the saved schedule")
    device = next(model.parameters()).device
    run = Path(run)
    run.mkdir(parents=True, exist_ok=True)
    with (run / ".training.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        definitions = _recording(run, config, resume, definitions)
        link_local_history(run)
        started = perf_counter()
        receipt = {
            "pid": os.getpid(),
            "host": socket.gethostname(),
            "device": str(device),
            "stop_after": stop,
            "started_ns": time_ns(),
        }
        status = run / "logs/active_process.json"
        _atomic_json(status, dict(receipt, status="running"))
        _event(run, "resume" if resume else "launch", **receipt)
        try:
            result = _fit_locked(
                model,
                loss,
                train,
                validation,
                provider,
                masks,
                _cpu_tree(normalization),
                definitions,
                run,
                config,
                stop,
                resume,
                disable_progress,
                started,
                epoch_fn,
            )
        except BaseException as exc:
            _atomic_json(status, dict(receipt, status="failed", ended_ns=time_ns(), error=str(exc)))
            _event(run, "failure", elapsed_seconds=perf_counter() - started, error=str(exc))
            raise
        _atomic_json(status, dict(receipt, status=result["stop_reason"], ended_ns=time_ns(), epoch=result["epoch"]))
        _event(run, result["stop_reason"], epoch=result["epoch"], elapsed_seconds=result["fit_seconds"])
        return result


def _fit_locked(
    model,
    loss,
    train,
    validation,
    provider,
    masks,
    normalization,
    definitions,
    run,
    config,
    stop,
    resume,
    disable_progress,
    started,
    epoch_fn,
):
    device = next(model.parameters()).device
    tables = tuple(
        (run / f"metrics/{file}.csv", tuple(col["name"] for col in definitions[f"{definition}_columns"]))
        for file, definition in (("history", "training"), ("validation", "validation"))
    )
    latest = run / "checkpoints/latest.pt"
    schedule = {
        "warmup": config["warmup_epochs"],
        "peak_lr": config["peak_learning_rate"],
        "final_lr": config["final_learning_rate"],
        "schedule_epochs": config["total_epochs"],
    }
    validation_period = config["validation_every_epochs"]
    milestone_period, terminal = config["checkpoint_every_epochs"], config["total_epochs"]
    seed_all(config["seed"])
    generator = torch.Generator(device="cpu").manual_seed(config["seed"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=schedule["peak_lr"], weight_decay=config["weight_decay"])
    completed = updates = 0
    best = {"epoch": None, "value": None}
    state = None
    if resume:
        state = load_trusted_checkpoint(latest)
        completed, updates, best = state["epoch"], state["updates"], state["best"]
        if completed > stop:
            raise ValueError(f"stop_after {stop} precedes completed epoch {completed}")
        if not _equal_tree(state["normalization"], normalization) or state["provider"] != provider:
            raise ValueError("Saved normalization or packed bank coverage changed")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        generator.set_state(state["sampler"]["generator"])
        restore_rng_state(state["rng"], device=device)
        rate = learning_rate(schedule, completed)
        if (
            state["scheduler"] != {"epoch": completed, "learning_rate": rate}
            or optimizer.param_groups[0]["lr"] != rate
            or state["sampler"]["epoch"] != completed
        ):
            raise ValueError("Saved optimizer, scheduler and sampler epochs disagree")
        epochs = list(range(1, completed + 1))
        held_epochs = [epoch for epoch in epochs if epoch % validation_period == 0 or epoch == terminal]
        evidence = _restore_tables(tables, epochs, held_epochs, completed)
        if evidence:
            _event(run, "recover_scalar_history", epoch=completed, files=evidence)
        _publish(latest, state, run)
        del state["model"], state["optimizer"]
    environment = environment_snapshot()
    environment.update(device=str(device), visible_devices=os.getenv("CUDA_VISIBLE_DEVICES"))
    if device.type == "cuda":
        properties = torch.cuda.get_device_properties(device)
        environment.update(gpu_name=properties.name, uuid=str(getattr(properties, "uuid", "unavailable")))
        torch.cuda.reset_peak_memory_stats(device)
    _atomic_json(run / f"environment/start_{completed}_{time_ns()}.json", environment)
    if completed == stop:
        plot_loss_curves(run, definitions)
    bar = tqdm(range(completed + 1, stop + 1), desc=run.name, unit="epoch", disable=disable_progress)
    for epoch in bar:
        rate = learning_rate(schedule, epoch)
        optimizer.param_groups[0]["lr"] = rate
        epoch_options = {"batch_size": config["batch_size"], "definitions": definitions}
        row = epoch_fn(
            model,
            loss,
            train,
            provider["sizes"][0],
            optimizer=optimizer,
            generator=generator,
            masks=masks,
            gradient_clip=config["gradient_clip"],
            **epoch_options,
        )
        row["epoch"] = epoch
        held = None
        if epoch % validation_period == 0 or epoch == terminal:
            held = epoch_fn(model, loss, validation, provider["sizes"][1], **epoch_options)
            held["epoch"] = epoch
            diagnostic = held[definitions.get("selection_metric", "field")]
            if diagnostic is not None and (best["epoch"] is None or diagnostic < best["value"]):
                best = {"epoch": epoch, "value": diagnostic}
        request = _pending_clean_stop_request(run, CLEAN_STOP_REQUEST)
        reason = None
        if epoch == terminal:
            reason = "terminal"
        elif request:
            reason = "clean_stop"
        elif epoch == stop:
            reason = "scheduled_review"
        updates += row["optimizer_updates"]
        append_scalar_rows(*tables[0], [row])
        if held is not None:
            append_scalar_rows(*tables[1], [held])
        state = {
            "epoch": epoch,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "normalization": normalization,
            "provider": provider,
            "best": best,
            "updates": updates,
            "sampler": {"epoch": epoch, "generator": generator.get_state()},
            "rng": capture_rng_state(device),
            "scheduler": {"epoch": epoch, "learning_rate": rate},
            "milestone": epoch % milestone_period == 0,
            "stop_reason": reason,
            "clean_stop_request": request,
        }
        if "parent" in config and "configuration" in config:
            state.update(configuration=config["configuration"], seed=config["seed"], parent=config["parent"])
        _atomic_torch_save(latest, state)
        _publish(latest, state, run)
        if epoch == 1 or epoch % config["runtime"]["plot_every_steps"] == 0 or held is not None or reason:
            plot_loss_curves(run, definitions)
        _atomic_json(
            run / "logs/progress.json",
            {
                "epoch": epoch,
                "stop_after": stop,
                "total": row["total"],
                "elapsed_seconds": perf_counter() - started,
            },
        )
        if row["total"] is not None:
            bar.set_postfix(loss=f"{row['total']:.4g}")
        if reason:
            break
    result = {
        "epoch": state["epoch"],
        "start_epoch": completed,
        "updates": updates,
        "best": best,
        "stop_reason": state["stop_reason"] or "scheduled_review",
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "fit_seconds": perf_counter() - started,
        "peak_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0,
    }
    _atomic_json(run / "metrics/fit_summary.json", result)
    return result
