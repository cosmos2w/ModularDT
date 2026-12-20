"""FP32 supervised conditional flow fitting and recovery for spatial requests."""

from functools import partial
import math
from time import perf_counter

import torch

from honf_runtime.compat import load_trusted_checkpoint
from honf_runtime.reproducibility import seed_all

from .inventory_decisions import TERMS
from .inventory_objective import objective
from .multiregion_fit import fit_multiregion, resolved_configuration
from .multiregion_recording import plot_and_link, recording_definitions
from .spatial_network import restore_model as build_model

CHECKPOINT_SCHEMA = "honf_spatial_flow_v1"
CONFIGURATIONS = ("Compiled_Moment_Flow", "Spatial_Geometry_Flow", "Spatial_Member_Flow", "Spatial_Marginal_Flow",
                  "Spatial_Reassigned_Flow", "Spatial_Routed_Flow")
CONTINUATIONS = ("Spatial_Routed_Flow", "Spatial_Member_Flow")
PRIMARY_EPOCHS = 1000
EXTENDED_EPOCHS = 2000
BATCH_SOURCES = 16


def configuration(data, seed, technical, *, bank, capture, dimensions):
    name = data.configuration
    if name not in CONFIGURATIONS or seed not in (0, 1, 2):
        raise ValueError("Unknown spatial fit configuration or seed")
    config = resolved_configuration(configuration=name, seed=seed, bank=bank, dimensions=dimensions,
                                    parents=[], technical=technical, recipe="straight_conditional_flow")
    reviews = [100, 500, PRIMARY_EPOCHS]
    if name in CONTINUATIONS:
        reviews.extend((1500, EXTENDED_EPOCHS))
    config.update(capture=str(capture), total_epochs=PRIMARY_EPOCHS, review_epochs=[2, *reviews] if technical else reviews,
                  batch_size=BATCH_SOURCES, draws_per_family=data.draws_per_family,
                  technical_limit=200, technical_review_every_epoch=False)
    return config


def definitions(strata):
    result = recording_definitions([(term, 1.) for term in TERMS])
    for group in ("training_columns", "validation_columns"):
        for column in result[group]:
            name = column["name"]
            if name == "total":
                column.update(meaning="Mean sum of discrete negative log probabilities and projected velocity loss per draw")
            elif name in TERMS:
                column.update(unit="squared normalized velocity" if name == "flow" else "nat",
                              meaning=("Mean squared projected velocity error per free direction, on positive-rank draws"
                                       if name == "flow" else f"Mean negative log probability among eligible {name} draws"))
            elif name.endswith("_eligible"):
                column.update(meaning=f"Draws contributing to the {name.removesuffix('_eligible')} component mean")
            elif name == "base_visits":
                column.update(meaning="Current physical source layouts visited")
            elif name == "partition":
                column.update(meaning="Exposed Forward TRAIN on familiar questions (training_diagnostic) or withheld forms (monitoring)")
        result[group] += [
            dict(name="draws", unit="count", dtype="int", meaning="Compatible request and edit draws"),
            dict(name="discrete_nll", unit="nat", dtype="float", meaning="Mean discrete negative log probability per draw"),
            *(dict(name=f"{name}_total", unit="dimensionless", dtype="float",
                   meaning=f"Average full objective for draws from the realized {name} stratum") for name in strata),
            *(dict(name=f"{name}_draws", unit="count", dtype="int",
                   meaning=f"Compatible request and edit draws from the realized {name} stratum") for name in strata),
        ]
    result["training_reduction"] = (
        "Sum the saved ordered terms per draw, with zero for forced decisions and zero-rank flow. "
        "Average eight draws within a source, then sources within each batch. Epoch totals weight source visits equally. "
        "Component summaries use eligible draws only."
    )
    result["validation_reduction"] = (
        "The same full objective with fixed compatible draws, permutations, noise and times on the same 35 exposed TRAIN sources. "
        "Familiar questions and withheld forms have separately recorded panels."
    )
    result["selection"] = (
        "The best alias marks the lowest scheduled exposed-monitor objective for diagnostics. "
        "The prespecified research checkpoint is raw Spatial_Routed_Flow seed 0 at epoch 1000."
    )
    return result


def _epoch(model, objective_fn, data, split, *, epoch, batch_size, microbatch_sources, definitions, device,
           optimizer=None, generator=None, trainable=(), gradient_clip=1., capture_gradients=False):
    training = optimizer is not None
    model.train(training)
    size = data.size(split)
    order = torch.randperm(size, generator=generator).numpy() if training else torch.arange(size).numpy()
    visits, random_inputs = data.draw_epoch(split, order)
    indices = [TERMS.index(name) for name in definitions["total_accumulation_order"]]
    weights = {item["name"]: item["weight"] for item in definitions["loss_terms"]}
    n_draws = data.draws_per_family
    sums = torch.zeros(len(TERMS), dtype=torch.float64, device=device)
    eligible = torch.zeros(len(TERMS), dtype=torch.int64, device=device)
    by_stratum = torch.zeros(len(data.strata), dtype=torch.float64, device=device)
    stratum_counts = torch.zeros(len(data.strata), dtype=torch.int64, device=device)
    strata = torch.arange(len(data.strata), device=device)[:, None]
    norm_sum = torch.zeros((), dtype=torch.float64, device=device)
    gradients = {}
    updates = 0
    for first in range(0, size, batch_size):
        end = min(first + batch_size, size)
        if training:
            optimizer.zero_grad(set_to_none=True)
        for start in range(first, end, microbatch_sources):
            stop = min(start + microbatch_sources, end)
            batch, strata_index = data.batch(visits, random_inputs, n_draws * start, n_draws * stop, device)
            with torch.set_grad_enabled(training), torch.autocast(device.type, enabled=False):
                values, mask, _ = objective_fn(model, batch)
                per_draw = sum(values[:, index] * weights[TERMS[index]] for index in indices)
                if training:
                    loss = per_draw.reshape(-1, n_draws).mean(1).sum() / (end - first)
                    loss.backward()
            sums += values.detach().sum(0, dtype=torch.float64)
            eligible += mask.sum(0)
            in_stratum = strata == strata_index
            by_stratum += torch.where(in_stratum, per_draw.detach(), 0.).sum(1, dtype=torch.float64)
            stratum_counts += in_stratum.sum(1)
        if training:
            if capture_gradients:
                for name, parameter in trainable:
                    if parameter.grad is not None:
                        group = name.partition(".")[0]
                        gradients[group] = gradients.get(group, 0) + parameter.grad.detach().square().sum()
            norm_sum += torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip, error_if_nonfinite=True)
            optimizer.step()
            updates += 1

    values, counts = sums.tolist(), eligible.tolist()
    draw_count = len(visits)
    row = dict(epoch=epoch, base_visits=size, draws=draw_count,
               total=sum(values[index] * weights[TERMS[index]] for index in indices) / draw_count,
               discrete_nll=sum(values[index] for index in indices if TERMS[index] != "flow") / draw_count)
    for name, value, count in zip(TERMS, values, counts, strict=True):
        row[name] = value / count if count else None
        row[f"{name}_eligible"] = count
    for name, value, count in zip(data.strata, by_stratum.tolist(), stratum_counts.tolist(), strict=True):
        row[f"{name}_total"] = value / count if count else None
        row[f"{name}_draws"] = count
    if training:
        row.update(optimizer_updates=updates, learning_rate=optimizer.param_groups[0]["lr"],
                   gradient_norm=norm_sum.item() / updates)
    gradient_rms = {name: math.sqrt(value.item() / updates) for name, value in gradients.items()}
    if any(value is not None and not math.isfinite(value) for value in (*row.values(), *gradient_rms.values())):
        raise FloatingPointError(f"Nonfinite spatial objective or gradient in {split} at epoch {epoch}")
    return row, gradient_rms


def train(data, *, bank, capture, seed, run, device, stop_after=None, resume=False, technical=False,
          extend_horizon=False, microbatch_sources=BATCH_SOURCES, disable_progress=False, started=None):
    if not 1 <= microbatch_sources <= BATCH_SOURCES:
        raise ValueError(f"Supply a microbatch size in [1, {BATCH_SOURCES}] sources")
    if extend_horizon and (not resume or technical or data.configuration not in CONTINUATIONS):
        raise ValueError("The extended horizon requires a resumed formal Spatial_Routed_Flow or Spatial_Member_Flow run")
    if extend_horizon and (stop_after is None or stop_after <= PRIMARY_EPOCHS):
        raise ValueError("Supply an authorized stop after epoch 1000 for continuation")
    seed_all(seed)
    model, dimensions = data.model()
    config = configuration(data, seed, technical, bank=bank, capture=capture, dimensions=dimensions)
    terminal = EXTENDED_EPOCHS if extend_horizon else PRIMARY_EPOCHS
    costs = {}

    def timed_epoch(trained, objective_fn, provider, split, **options):
        start = perf_counter()
        result = _epoch(trained, objective_fn, provider, split, microbatch_sources=microbatch_sources, **options)
        elapsed = perf_counter() - start
        summary = costs.setdefault(split, {"epochs": 0, "total": 0., "first": elapsed})
        summary["epochs"] += 1
        summary["total"] += elapsed
        summary["last"] = elapsed
        return result

    result = fit_multiregion(
        model.to(device), objective, data, terms=None, config=config, run=run, stop_after=stop_after, resume=resume,
        disable_progress=disable_progress, process_started=started,
        epoch_fn=timed_epoch, definitions=definitions(data.strata),
        checkpoint_schema=CHECKPOINT_SCHEMA, terminal_epoch=terminal,
        plotter=partial(plot_and_link, exposed_fit=True),
        review_diagnostics=lambda trained, provider, epoch: provider.monitor_diagnostics(trained, epoch),
        runtime_receipt={"microbatch_sources": microbatch_sources},
    )
    return {**result, "epoch_seconds": costs}


def restore_model(checkpoint, device="cpu"):
    """Load a run's raw generator and public normalization without its private labels."""
    state = load_trusted_checkpoint(checkpoint)
    if state["schema"] != CHECKPOINT_SCHEMA:
        raise ValueError("Expected a spatial flow checkpoint")
    model = build_model(state["configuration"], state["dimensions"])
    model.load_state_dict(state["model"])
    return model.to(device).eval(), state["normalization"]
