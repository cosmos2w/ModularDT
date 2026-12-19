"""Matched family visits, saved reductions and resumable inventory training."""

import math
from time import perf_counter

import torch

from honf_runtime.reproducibility import seed_all

from .inventory_decisions import TERMS
from .inventory_network import CONFIGURATIONS, InventoryFlow
from .inventory_objective import objective
from .multiregion_fit import fit_multiregion, resolved_configuration
from .multiregion_recording import recording_definitions

CHECKPOINT_SCHEMA = "honf_inventory_flow_v1"
DIAGNOSTICS = {
    "addition": "Fraction of sampled answers with more members",
    "removal": "Fraction with fewer members",
    "replacement": "Fraction with a continuous replacement",
    "hold_rate": "Fraction of continuous holds among all draws",
    "rank": "Mean number of free normalized directions per draw",
    "flow_fraction": "Fraction with at least one free direction",
    "schedule_ratio": "Mean norm of schedule displacement divided by bridge length on free records",
    "perpendicular_ratio": "Mean relative perpendicular schedule displacement on free records",
    "moving_axes": "Mean active survivor position axes per draw",
    "paying_members": "Mean active survivor powers per draw",
}


def definitions():
    result = recording_definitions([(term, 1.) for term in TERMS])
    for group in ("training_columns", "validation_columns"):
        for column in result[group]:
            name = column["name"]
            if name == "total":
                column["meaning"] = "Mean sum of discrete negative log probability and normalized free velocity error"
            elif name in TERMS:
                column["meaning"] = ("Mean squared velocity error per free direction among nonzero ranks"
                                     if name == "flow" else f"Mean negative log probability among stochastic {name} draws")
            elif name.endswith("_eligible"):
                column["meaning"] = f"Packet draws contributing to {name.removesuffix('_eligible')}"
            elif name == "base_visits":
                column["meaning"] = "Source families visited"
        result[group] += [
            dict(name="discrete_nll", dtype="float", unit="nat", meaning="Mean negative log probability per record"),
            dict(name="draws", dtype="int", unit="count", meaning="Packet and answer pairs drawn"),
            *(dict(name=key, dtype="float", unit="dimensionless", meaning=text) for key, text in DIAGNOSTICS.items()),
        ]
    result["training_reduction"] = (
        "Sum the saved ordered terms per draw. Deterministic factors and zero-rank flow cost zero. "
        "Average eight draws within family then average families. Component means use eligible draws only."
    )
    result["validation_reduction"] = "Same objective on fixed packet, answer, permutation, time and noise draws."
    return result


def _backward(model, batch, objective_fn, indices, draws_per_family):
    model.zero_grad(set_to_none=True)
    losses, mask, measures = objective_fn(model, batch)
    per_draw = sum(losses[:, i] for i in indices)
    per_draw.reshape(-1, draws_per_family).mean(1).mean().backward()
    return losses.detach(), mask, measures


class _CudaBatch:
    """Replay the same full-batch calculation. The optimizer remains eager.

    The first real update warms up eagerly. Capture records the next calculation
    without executing it. Each subsequent replay executes exactly one backward
    pass on new input tensors. No RNG, sampling, or optimizer step is captured.
    """

    def __init__(self, model, batch, objective_fn, indices, draws_per_family):
        self.buffers = {key: {k: v.clone() for k, v in value.items()} if isinstance(value, dict)
                        else value.clone() for key, value in batch.items()}
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.output = _backward(model, self.buffers, objective_fn, indices, draws_per_family)
        self.gradients = [(p, p.grad) for p in model.parameters()]

    def run(self, batch):
        for key, value in batch.items():
            if isinstance(value, dict):
                for name, tensor in value.items():
                    self.buffers[key][name].copy_(tensor)
            else:
                self.buffers[key].copy_(value)
        for p, gradient in self.gradients:
            p.grad = gradient
        self.graph.replay()
        return self.output


def _epoch(model, objective_fn, data, split, *, epoch, batch_size, definitions, device, optimizer=None,
           generator=None, trainable=(), gradient_clip=1., capture_gradients=False):
    training = optimizer is not None
    model.train(training)
    n = data.size(split)
    order = torch.randperm(n, generator=generator).numpy() if training else torch.arange(n).numpy()
    indices = [TERMS.index(name) for name in definitions["total_accumulation_order"]]
    batches = data.batches(split, order, batch_size, device)
    sums = torch.zeros(len(TERMS), dtype=torch.float64, device=device)
    eligible = torch.zeros_like(sums)
    diagnostics = torch.zeros(len(DIAGNOSTICS), dtype=torch.float64, device=device)
    gradients = {}
    norm_sum = torch.zeros((), device=device)
    updates = draws = 0
    for batch in batches:
        with torch.set_grad_enabled(training):
            if training:
                full = len(batch["target"]) == batch_size * data.draws_per_family
                if full and device.type == "cuda" and getattr(model, "capture_updates", False):
                    if not hasattr(model, "full_batch"):
                        model.full_batch = _CudaBatch(model, batch, objective_fn, indices, data.draws_per_family)
                    losses, mask, measures = model.full_batch.run(batch)
                else:
                    losses, mask, measures = _backward(model, batch, objective_fn, indices, data.draws_per_family)
                    model.capture_updates = getattr(data, "cuda_graph", True)
                if capture_gradients:
                    for name, parameter in trainable:
                        if parameter.grad is not None:
                            group = name.partition(".")[0]
                            gradients[group] = gradients.get(group, 0) + parameter.grad.detach().square().sum()
                norm_sum += torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip)
                optimizer.step()
                updates += 1
            else:
                losses, mask, measures = objective_fn(model, batch)
        sums += losses.detach().sum(0, dtype=torch.float64)
        eligible += mask.sum(0)
        diagnostics += measures.sum(0, dtype=torch.float64)
        draws += len(losses)
    if draws != n * data.draws_per_family:
        raise ValueError("Unequal packet exposure")
    values, counts, measurements = sums.tolist(), eligible.tolist(), diagnostics.tolist()
    row = dict(epoch=epoch, base_visits=n, draws=draws, total=sum(values[i] for i in indices) / draws,
               discrete_nll=sum(values[i] for i in indices if TERMS[i] != "flow") / draws)
    for name, value, count in zip(TERMS, values, counts, strict=True):
        row[name] = value / count if count else None
        row[name + "_eligible"] = int(count)
    for name, value in zip(DIAGNOSTICS, measurements, strict=True):
        row[name] = value / max(1, row["flow_eligible"] if name.endswith("_ratio") else draws)
    if training:
        row.update(optimizer_updates=updates, learning_rate=optimizer.param_groups[0]["lr"],
                   gradient_norm=norm_sum.item() / updates)
    gradient_rms = {key: math.sqrt(value.item() / updates) for key, value in gradients.items()}
    if any(value is not None and not math.isfinite(value) for value in (*row.values(), *gradient_rms.values())):
        raise FloatingPointError(f"Nonfinite {split} objective or gradient at epoch {epoch}")
    return row, gradient_rms


def train(data, configuration, seed, run, *, device, stop_after, resume=False, technical=False,
          disable_progress=False, started=None):
    start = perf_counter() if started is None else started
    if configuration not in CONFIGURATIONS or seed not in (0, 1, 2):
        raise ValueError("Unknown inventory configuration or seed")
    if technical and not 1 <= stop_after <= 200:
        raise ValueError("Technical fits are limited to 200 aggregate epochs")
    config = resolved_configuration(configuration=configuration, seed=seed, bank=data.bank,
                                    dimensions=data.dimensions, parents=[], technical=technical,
                                    recipe=dict(zip(("conditioning", "path"), CONFIGURATIONS[configuration])))
    config.update(batch_size=16, draws_per_family=data.draws_per_family)
    seed_all(seed)
    model = InventoryFlow(**data.dimensions).to(device)
    return fit_multiregion(model, objective, data, terms=None, config=config, run=run, stop_after=stop_after,
                           resume=resume, disable_progress=disable_progress, process_started=start,
                           epoch_fn=_epoch, definitions=definitions(), checkpoint_schema=CHECKPOINT_SCHEMA)
