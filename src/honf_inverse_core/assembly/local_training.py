"""Matched epoch schedules and recovery for local physical-field assembly."""

import fcntl
import json
import math
import os
import socket
from collections.abc import Mapping
from dataclasses import asdict
from functools import reduce
from operator import add
from pathlib import Path
from time import perf_counter, time_ns

import numpy as np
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

from .local_network import LocalAssemblyNetwork
from .local_objective import local_losses
from .local_types import LocalSpec
from .training import learning_rate

CONFIGURATIONS = {
    "Physical_Field_Assembly": (0.0, 0.0),
    "Context_Aligned_Assembly": (0.25, 0.0),
    "Context_and_Member_Assembly": (0.25, 0.20),
}
CONSTRAINED_CONFIGURATIONS = {"Balanced_Field_Assembly": False, "Residual_Field_Assembly": True}
FAMILIES = ("four_values", "one_value", "point_band", "contrast", "aggregate")
TERMS = (
    ("design", "Mean squared free design velocity error, balancing positions and attributes"),
    ("field", "Mean squared standardized velocity error on free factual physical channels"),
    ("geometry", "Squared normalized worst provisional design violation, weighted by time squared"),
    ("context", "Mean of the three standardized teacher context errors, weighted by time squared"),
    ("member", "Conditional read divergence and separate role-strength errors, weighted by time squared"),
)
MISSING = (
    "position_missing",
    "attribute_missing",
    "design_missing",
    "field_missing",
    "context_missing",
    "member_missing",
)
BASE_TRIALS = ("base_center_trials", "base_attribute_trials")


def local_recipe(configuration, sources, *, precision="float32"):
    context, member = CONFIGURATIONS[configuration]
    return {
        "configuration": configuration,
        "sources": sources,
        "model_seed": 0,
        "input_seed": 20261219,
        "validation_seed": 20261221,
        "batch_size": 32,
        "warmup": 20,
        "schedule_epochs": 1000,
        "peak_lr": 3e-4,
        "final_lr": 3e-5,
        "weight_decay": 0.01,
        "clip": 1.0,
        "context_weight": context,
        "member_weight": member,
        "precision": precision,
        "curriculum": [{"start": 1, "families": 1}, {"start": 201, "families": 4}, {"start": 501, "families": 5}],
        "runtime": {"plot_every_steps": 10},
        "validation_period": 100,
    }


def constrained_recipe(configuration, sources):
    """Both arms share the complete schedule, differing only in explicit residual features."""
    config = local_recipe("Physical_Field_Assembly", sources)
    config.update(
        configuration=configuration,
        residual=CONSTRAINED_CONFIGURATIONS[configuration],
        curriculum=[{"start": 1, "rotation": 3}, {"start": 501, "rotation": 10}],
        visits={"scene": 351, "request": 175, "revision_opposite": 88, "revision_magnitude": 88},
    )
    return config


class VisitSchedule:
    """Shuffle visits once per epoch and cycle families and stencils independently per state."""

    def __init__(self, views, seed, curriculum):
        self.views = views
        self.curriculum = curriculum
        self.order, self.draw = [np.random.default_rng(child) for child in np.random.SeedSequence(seed).spawn(2)]
        self.family_count = 0
        self.family_queues = [[] for _ in views]
        self.view_queues = [[[] for _ in FAMILIES] for _ in views]

    def plan(self, epoch):
        limit = next(stage["families"] for stage in reversed(self.curriculum) if epoch >= stage["start"])
        if limit != self.family_count:
            self.family_count = limit
            self.family_queues = [[] for _ in self.views]
        rows = self.order.permutation(len(self.views)).tolist()
        views = []
        for row in rows:
            eligible = self.views[row]
            family_queue = self.family_queues[row]
            if not family_queue:
                family_queue.extend(self.order.permutation([i for i in range(limit) if eligible[i]]).tolist())
            if not family_queue:
                raise ValueError(f"Fit row {row} has no eligible view in epoch {epoch}")
            family = family_queue.pop()
            view_queue = self.view_queues[row][family]
            if not view_queue:
                view_queue.extend(self.order.permutation(eligible[family]).tolist())
            views.append(view_queue.pop())
        return rows, views

    def state_dict(self):
        return {
            "order": self.order.bit_generator.state,
            "draw": self.draw.bit_generator.state,
            "family_count": self.family_count,
            "family_queues": self.family_queues,
            "view_queues": self.view_queues,
        }

    def load_state_dict(self, saved):
        self.order.bit_generator.state = saved["order"]
        self.draw.bit_generator.state = saved["draw"]
        self.family_count = saved["family_count"]
        self.family_queues = saved["family_queues"]
        self.view_queues = saved["view_queues"]


def recording_definitions(config):
    weights = (1.0, 0.5, 0.1, config["context_weight"], config["member_weight"])
    losses = [
        {"name": name, "weight": weight, "meaning": meaning}
        for (name, meaning), weight in zip(TERMS, weights, strict=True)
    ]
    constrained = config["configuration"] in CONSTRAINED_CONFIGURATIONS
    if constrained:
        losses = losses[:3] + [{"name": "early", "weight": 0.1, "meaning": "Early free-field velocity error"}]
    active = [term for term in losses if term["weight"]]
    absence = [
        name
        for name in MISSING
        if name not in {"context_missing", "member_missing"} or config[name.split("_")[0] + "_weight"]
    ]

    if constrained:
        absence = []

    def column(name, dtype, unit, meaning):
        return {"name": name, "dtype": dtype, "unit": unit, "meaning": meaning}

    columns = [
        column("epoch", "int", "epoch", "Completed absolute training epoch"),
        column("case_visits", "int", "states", "Number of factual states visited"),
        column("base_center_trials", "int", "trials", "Sequential coordinate proposals used to draw the random bases"),
        column("base_attribute_trials", "int", "trials", "Whole-attribute proposals used to draw the random bases"),
        column("loss_total", "float", "objective units", "All active weighted objective contributions"),
        column("loss_common", "float", "objective units", "Shared design, physical field and geometry objective"),
        *[column("loss_" + term["name"], "float", "objective units", term["meaning"]) for term in active],
        *[
            column(name, "int", "states", "States without eligible entries for " + name.removesuffix("_missing"))
            for name in absence
        ],
    ]
    if constrained:
        columns[1].update(unit="visits", meaning="Scene-first and request-first examples, including revisions")
        columns = [item for item in columns if item["name"] not in (*BASE_TRIALS, "loss_common")]
    return {
        "training_columns": [
            *columns,
            column("optimizer_updates", "int", "updates", "AdamW parameter updates in this epoch"),
            column("learning_rate", "float", "scalar", "AdamW learning rate throughout this epoch"),
            column("gradient_norm", "float", "objective units", "Mean gradient norm before clipping"),
        ],
        "validation_columns": columns,
        "loss_terms": losses,
        "common_accumulation_order": ["design", "field", "geometry"] if not constrained else [],
        "total_accumulation_order": [term["name"] for term in active]
        if constrained
        else ["common", *(term["name"] for term in active[3:])],
        "training_reduction": (
            "Mean across visits, inverse geometry frequency normalized on scene visits only, unit request weights"
            if constrained
            else "Mean over all visits of per-state objective contributions weighted by geometry frequency"
        ),
        "validation_reduction": "Equal-weight mean across the fixed held-state panel with paired time and noise",
    }


def _definition_diff(saved, incoming):
    changes = {}
    for key in saved.keys() | incoming.keys():
        if key not in saved or key not in incoming:
            changes[key] = "added" if key not in saved else "missing"
        elif saved[key] != incoming[key]:
            before, after = saved[key], incoming[key]
            if key.endswith("_columns") or key == "loss_terms":
                old = {item["name"]: item for item in before}
                new = {item["name"]: item for item in after}
                common = old.keys() & new.keys()
                changes[key] = {
                    "added": sorted(new.keys() - old.keys()),
                    "missing": sorted(old.keys() - new.keys()),
                    "reordered": [n for n in old if n in common] != [n for n in new if n in common],
                    "old_order": list(old),
                    "new_order": list(new),
                    "changed": {n: (old[n], new[n]) for n in common if old[n] != new[n]},
                }
            else:
                changes[key] = {"saved": before, "incoming": after}
    return changes


def _equal_tree(left, right):
    if isinstance(left, (np.ndarray, torch.Tensor)):
        return type(left) is type(right) and (
            torch.equal(left, right) if torch.is_tensor(left) else np.array_equal(left, right)
        )
    if isinstance(left, Mapping):
        return (
            isinstance(right, Mapping)
            and left.keys() == right.keys()
            and all(_equal_tree(left[key], right[key]) for key in left)
        )
    if isinstance(left, (tuple, list)):
        return (
            type(left) is type(right)
            and len(left) == len(right)
            and all(_equal_tree(first, second) for first, second in zip(left, right))
        )
    return left == right


def restore_local_generator(checkpoint, device="cpu"):
    """Model and public scales only; no provider or source fields are needed for a draw."""
    state = load_trusted_checkpoint(checkpoint)
    model = LocalAssemblyNetwork(LocalSpec(**state["spec"]))
    model.load_state_dict(state["model"])
    return model.to(device).eval(), state["public_normalization"]


def restore_constrained_generator(checkpoint, device="cpu"):
    """Load only the public decoder and the raw generator for a recorded fit."""
    from .constrained_network import ConstrainedNetwork

    state = load_trusted_checkpoint(checkpoint)
    model = ConstrainedNetwork(LocalSpec(**state["spec"]), residual=CONSTRAINED_CONFIGURATIONS[state["configuration"]])
    model.load_state_dict(state["model"])
    return model.to(device).eval(), state["public_normalization"]


def _run_objective(model, provider, batches, config, definitions, epoch, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    amp = config["precision"] == "bfloat16"
    sums = {}
    visits = updates = 0
    base_trials = {}
    term_weights = {term["name"]: term["weight"] for term in definitions["loss_terms"]}
    constrained = config["configuration"] in CONSTRAINED_CONFIGURATIONS
    if constrained:
        from .constrained_objective import constrained_losses
    for batch in batches:
        for name in () if constrained else BASE_TRIALS:
            counts = getattr(batch, name)
            if counts is not None:
                base_trials[name] = base_trials.get(name, 0) + int(counts.sum())
        batch = batch.to(device)
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training), torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
            if constrained:
                values = constrained_losses(model, batch, provider.geometry_penalty)
            else:
                values = local_losses(
                    model,
                    batch,
                    provider.geometry_penalty,
                    context_weight=config["context_weight"],
                    member_weight=config["member_weight"],
                )
            weighted = {name: values[name] * weight for name, weight in term_weights.items() if weight}
            if definitions["common_accumulation_order"]:
                values["common"] = weighted["common"] = reduce(
                    add, (weighted[name] for name in definitions["common_accumulation_order"])
                )
            values["total"] = reduce(add, (weighted[name] for name in definitions["total_accumulation_order"]))
            objective = values["total"].mean()
        if training:
            objective.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), config["clip"], error_if_nonfinite=True)
            optimizer.step()
            updates += 1
            sums["gradient_norm"] = sums.get("gradient_norm", 0.0) + norm.detach().double()
        visits += len(batch.state_weight)
        for name, value in values.items():
            sums[name] = sums.get(name, 0.0) + value.detach().double().sum()
    names = list(sums)
    totals = dict(zip(names, torch.stack([sums[name] for name in names]).cpu().tolist(), strict=True))
    if not all(math.isfinite(value) for value in totals.values()):
        raise FloatingPointError(f"Nonfinite objective or diagnostic at epoch {epoch}")
    columns = [item["name"] for item in definitions["training_columns" if training else "validation_columns"]]
    row = {"epoch": epoch, "case_visits": visits, **base_trials}
    row.update({f"loss_{name}": value / visits for name, value in totals.items() if f"loss_{name}" in columns})
    row.update({name: int(totals[name]) for name in MISSING if name in columns})
    if training:
        row.update(
            optimizer_updates=updates,
            gradient_norm=totals["gradient_norm"] / updates,
            learning_rate=optimizer.param_groups[0]["lr"],
        )
    return row


def _validation_batches(provider, config):
    rng = np.random.default_rng(config["validation_seed"])
    selection = provider.validation_views
    rows = list(range(len(selection)))
    size = config["batch_size"]
    for start in range(0, len(rows), size):
        yield provider.batch(rows[start : start + size], selection[start : start + size], rng, split="dev")


def _snapshot_alias(latest, target):
    temp = target.with_suffix(".tmp")
    temp.unlink(missing_ok=True)
    # POSIX rename is a no-op for two links to the same inode on resume.
    if target.exists() and target.samefile(latest):
        return
    temp.hardlink_to(latest)
    temp.replace(target)


def fit_local(run, provider, config, *, stop_after, device="cpu", resume=False, progress=True):
    """Fit to an explicit epoch and keep the original curriculum and optimizer on resume."""
    run = Path(run)
    run.mkdir(parents=True, exist_ok=True)
    with (run / ".training.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        receipt = {
            "pid": os.getpid(),
            "host": socket.gethostname(),
            "started_ns": time_ns(),
            "device": str(device),
            "stop_after": stop_after,
            "resumed": resume,
            "status": "running",
        }
        receipt_path = run / "logs/active_process.json"
        _atomic_json(receipt_path, receipt)
        try:
            result = _fit_locked(run, provider, config, stop_after, torch.device(device), resume, progress)
        except BaseException as exc:
            _atomic_json(receipt_path, dict(receipt, status="failed", ended_ns=time_ns(), error=str(exc)))
            raise
        _atomic_json(receipt_path, dict(receipt, status="completed", ended_ns=time_ns(), epoch=result["epoch"]))
        return result


def _fit_locked(run, provider, config, stop, device, resume, progress):
    from .local_recording import link_local_history, plot_local_losses

    start_process = perf_counter()
    cfg = run / "configs/resolved_config.json"
    definitions_file = run / "configs/metric_definitions.json"
    checkpoint = run / "checkpoints/latest.pt"
    history, validation = (run / "metrics" / name for name in ("history.csv", "validation.csv"))
    expected = recording_definitions(config)
    partition = {"fit_ids": list(provider.fit_ids), "dev_ids": list(provider.dev_ids)}
    if resume:
        saved = json.loads(cfg.read_text())
        changes = _definition_diff(saved, config)
        if changes:
            raise ValueError(f"Incompatible scientific configuration: {changes}")
        definitions = json.loads(definitions_file.read_text())
        changes = _definition_diff(definitions, expected)
        if changes:
            raise ValueError(f"Incompatible recording definitions: {changes}")
        if partition != json.loads((run / "configs/membership.json").read_text()):
            raise ValueError("Saved fit or development membership differs from the incoming ordered membership")
    else:
        if any(path.exists() for path in (cfg, checkpoint, history, validation)):
            raise FileExistsError(f"Run already exists. Use explicit resume for {run}")
        definitions = expected
        _atomic_json(cfg, config)
        _atomic_json(definitions_file, definitions)
        _atomic_json(run / "configs/membership.json", partition)
        _atomic_json(run / "environment/source_state.json", source_state_snapshot(Path(__file__).parent))
    link_local_history(run)
    train_cols, val_cols = (
        tuple(record["name"] for record in definitions[key]) for key in ("training_columns", "validation_columns")
    )
    seed_all(config["model_seed"])
    torch.use_deterministic_algorithms(True)
    constrained = config["configuration"] in CONSTRAINED_CONFIGURATIONS
    if constrained:
        from .constrained_network import ConstrainedNetwork

        model = ConstrainedNetwork(provider.spec, residual=config["residual"]).to(device)
    else:
        model = LocalAssemblyNetwork(provider.spec).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["peak_lr"], weight_decay=config["weight_decay"])
    scheduler = (
        provider if constrained else VisitSchedule(provider.fit_views, config["input_seed"], config["curriculum"])
    )
    completed, updates = 0, 0
    best = {"epoch": None, "loss_common": None}
    public_normalization = provider.normalization if constrained else provider.public_normalization
    training_normalization = {} if constrained else provider.training_normalization
    spec = asdict(provider.spec)
    period = config["validation_period"]
    if resume:
        state = load_trusted_checkpoint(checkpoint)
        completed, updates, best = (state[key] for key in ("epoch", "updates", "best"))
        if (
            (constrained and state["configuration"] != config["configuration"])
            or state["spec"] != spec
            or not _equal_tree(state["public_normalization"], public_normalization)
            or not _equal_tree(state["training_normalization"], training_normalization)
        ):
            raise ValueError("Saved model or fit-derived normalization differs")
        for path, columns, expected_epochs in (
            (history, train_cols, range(1, completed + 1)),
            (validation, val_cols, range(period, completed + 1, period)),
        ):
            validate_scalar_header(path, columns)
            actual = [int(row["epoch"]) for row in read_scalar_rows(path) if int(row["epoch"]) <= completed]
            if actual != list(expected_epochs):
                raise ValueError(f"Missing or reordered committed epochs in {path}")
            recover_scalar_rows(path, completed, writer_lock_held=True)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["provider"])
        restore_rng_state(state["rng"], device=device)
        if optimizer.param_groups[0]["lr"] != learning_rate(config, completed):
            raise ValueError("Saved optimizer learning rate does not match the resumed epoch")
        if completed % period == 0 and not (checkpoint.parent / f"epoch_{completed:04d}.pt").exists():
            _snapshot_alias(checkpoint, checkpoint.parent / f"epoch_{completed:04d}.pt")
        if best["epoch"] == completed:
            _snapshot_alias(checkpoint, checkpoint.parent / "best_common.pt")
    if not completed < stop <= config["schedule_epochs"]:
        raise ValueError(f"Training stop {stop} must advance epoch {completed} within the declared schedule")
    environment = environment_snapshot()
    environment.update(device=str(device), visible_devices=os.getenv("CUDA_VISIBLE_DEVICES"))
    if device.type == "cuda":
        properties = torch.cuda.get_device_properties(device)
        environment.update(uuid=str(properties.uuid), gpu_name=properties.name)
        torch.cuda.reset_peak_memory_stats(device)
    _atomic_json(run / f"environment/start_{completed:04d}.json", environment)
    if resume:
        plot_local_losses(run)
    ready = perf_counter()
    timings = {
        "setup_seconds": ready - start_process,
        "training_seconds": 0.0,
        "validation_seconds": 0.0,
        "save_seconds": 0.0,
        "plot_seconds": 0.0,
    }
    size = config["batch_size"]

    def minibatches(batch):
        return (batch.select(slice(i, i + size)) for i in range(0, len(batch.time), size))

    validation_panel = provider.validation(config["validation_seed"]) if constrained else None
    objective_key = "loss_total" if constrained else "loss_common"
    bar = tqdm(range(completed + 1, stop + 1), desc=run.name, disable=not progress)
    for epoch in bar:
        begin = perf_counter()
        for group in optimizer.param_groups:
            group["lr"] = learning_rate(config, epoch)
        if constrained:
            examples = provider.epoch(epoch)
            if len(examples.time) != sum(config["visits"].values()):
                raise ValueError("Wrong number of constrained visits")
            batches = minibatches(examples)
        else:
            rows, views = scheduler.plan(epoch)
            batches = (
                provider.batch(rows[start : start + size], views[start : start + size], scheduler.draw)
                for start in range(0, len(rows), size)
            )
        row = _run_objective(model, provider, batches, config, definitions, epoch, device, optimizer)
        trained = perf_counter()
        row_val = None
        if epoch % period == 0:
            validation_batches = minibatches(validation_panel) if constrained else _validation_batches(provider, config)
            row_val = _run_objective(model, provider, validation_batches, config, definitions, epoch, device)
            value = row_val[objective_key]
            if best["epoch"] is None or value < best["loss_common"]:
                best = {"epoch": epoch, "loss_common": value}
        validated = perf_counter()
        updates += row["optimizer_updates"]
        append_scalar_rows(history, train_cols, [row])
        if row_val is not None:
            append_scalar_rows(validation, val_cols, [row_val])
        _atomic_torch_save(
            checkpoint,
            {
                **({"configuration": config["configuration"]} if constrained else {}),
                "spec": spec,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "public_normalization": public_normalization,
                "training_normalization": training_normalization,
                "provider": scheduler.state_dict(),
                "rng": capture_rng_state(device),
                "epoch": epoch,
                "updates": updates,
                "best": best,
            },
        )
        if constrained and (row_val is not None or epoch == stop):
            _atomic_json(run / "metrics" / f"exposures_{epoch:04d}.json", provider.audit())
        if row_val is not None:
            _snapshot_alias(checkpoint, checkpoint.parent / f"epoch_{epoch:04d}.pt")
        if best["epoch"] == epoch:
            _snapshot_alias(checkpoint, checkpoint.parent / "best_common.pt")
        if epoch == config["schedule_epochs"]:
            _snapshot_alias(checkpoint, checkpoint.parent / "final.pt")
        saved = perf_counter()
        if epoch == 1 or epoch % config["runtime"]["plot_every_steps"] == 0 or row_val is not None or epoch == stop:
            plot_local_losses(run)
        end = perf_counter()
        work = {
            "training_seconds": trained - begin,
            "validation_seconds": validated - trained,
            "save_seconds": saved - validated,
            "plot_seconds": end - saved,
        }
        for name, seconds in work.items():
            timings[name] += seconds
        with (run / "logs/timings.jsonl").open("a", encoding="utf-8") as stream:
            print(json.dumps(dict(epoch=epoch, **work)), file=stream)
        _atomic_json(
            run / "logs/progress.json",
            {
                "epoch": epoch,
                "updates": updates,
                "stop_after": stop,
                "elapsed_seconds": end - start_process,
            },
        )
        bar.set_postfix(common=f"{row[objective_key]:.5f}")
    auxiliary = sum(
        parameter.numel() for name, parameter in model.named_parameters() if name.startswith("context_projection.")
    )
    summary = {
        "start_epoch": completed,
        "epoch": stop,
        "updates": updates,
        "best": best,
        "shared_parameters": sum(parameter.numel() for parameter in model.parameters()) - auxiliary,
        "auxiliary_parameters": auxiliary,
        "elapsed_seconds": perf_counter() - start_process,
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(device) if device.type == "cuda" else None,
        **timings,
    }
    _atomic_json(run / "metrics" / f"segment_{completed:04d}_{stop:04d}.json", summary)
    return summary
