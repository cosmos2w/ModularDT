"""FP32 fitting and public checkpoint loading for joint field proposals."""

from functools import partial
import math
from time import perf_counter

import torch

from honf_runtime.compat import load_trusted_checkpoint
from honf_runtime.reproducibility import seed_all

from .joint_network import JointFlow
from .joint_objective import CLEARANCE, LOSS_TERMS, contributions, weights
from .multiregion_fit import fit_multiregion, resolved_configuration
from .multiregion_recording import plot_and_link, recording_definitions

CHECKPOINT_SCHEMA = "honf_joint_proposals_v1"
CONFIGURATIONS = (
    "Routed_Compatible_Flow", "Routed_Ordered_Flow", "Routed_Nominal_Augmentation", "Routed_Guarded_Augmentation",
    "Geometry_Guarded_Augmentation", "Reassigned_Guarded_Augmentation", "Marginal_Guarded_Augmentation",
)
BATCH_SOURCES = 16
SEEDS = (0, 1, 2)


def _terms(configuration):
    return (*LOSS_TERMS, "clearance") if configuration == CLEARANCE else LOSS_TERMS


def definitions(configuration):
    terms = _terms(configuration)
    coefficients = weights(configuration != CONFIGURATIONS[0]) + ((.2 / 1.2,) if configuration == CLEARANCE else ())
    result = recording_definitions(zip(terms, coefficients, strict=True))
    result["training_reduction"] = (
        "Average eight original compatible draws per source. Add at most one common-noise measured ordering term "
        "and one auxiliary draw. Missing comparisons and forced decisions contribute zero. Combine the saved "
        "components in their declared order with the saved weights, then average sources within each AdamW batch. "
        "Epoch totals and components give every visited source equal weight."
    )
    result["validation_reduction"] = (
        "Identical objective with fixed compatible answers and measured paired draws on the declared 35 exposed FIT "
        "sources. Familiar and reserved question forms have separate panels. The common auxiliary slot is measured."
    )
    result["selection"] = (
        "The best alias records the minimum exposed FIT monitor loss for inspection. Formal comparison uses the "
        "prespecified checkpoint ages and never selects from this alias."
    )
    diagnostics = {
        "order_comparisons": "Measured comparisons with aligned legal action records",
        "order_correct": "Measured comparisons with strictly positive standardized directional score",
        "order_ties": "Measured comparisons with exactly zero directional score",
        "weak_order_comparisons": "Teacher comparisons with aligned legal action records",
        "weak_order_correct": "Teacher comparisons with strictly positive standardized directional score",
        "weak_order_ties": "Teacher comparisons with exactly zero directional score",
    }
    for table in ("training_columns", "validation_columns"):
        for column in result[table]:
            name = column["name"]
            if name == "clearance":
                column.update(meaning="Bounded pair and protected-site penetration averaged over both measured proposals")
            elif name in terms:
                column.update(meaning=f"Per-visited-source mean {name.replace('_', ' ')} contribution before outer weighting",
                              unit="nat" if name.endswith("discrete") else "dimensionless")
            elif name.endswith("_eligible"):
                column.update(meaning="Eligible drawn records, excluding forced decisions and zero-rank velocities")
            elif name == "partition":
                column.update(meaning="Exposed FIT familiar or reserved question forms")
        result[table] += [dict(name=name, meaning=meaning, dtype="int", unit="count")
                          for name, meaning in diagnostics.items()]
    return result


def _register_keys(batch):
    return tuple((key, _register_keys(value) if isinstance(value, dict) else (tuple(value.shape), value.dtype))
                 for key, value in batch.items())


def _copy_tree(tree, destination=None):
    if destination is None:
        return {key: _copy_tree(value) if isinstance(value, dict) else value.clone() for key, value in tree.items()}
    for key, value in tree.items():
        if isinstance(value, dict):
            _copy_tree(value, destination[key])
        else:
            destination[key].copy_(value)
    return destination


def _loss(model, batch, kind, weight):
    values, eligible, order = contributions(model, batch, kind)
    # Explicit accumulation order is the saved LOSS_TERMS order, including zero-weight controls.
    total = sum(values[:, index] * scale for index, scale in enumerate(weight))
    return total, values.detach(), eligible, order


def _backward(model, batch, kind, weight):
    model.zero_grad(set_to_none=True)
    total, values, eligible, order = _loss(model, batch, kind, weight)
    (total.sum() * batch["batch_inverse"]).backward()
    return values, eligible, order


class _CapturedBatch:
    """Capture graph-private gradients. The optimizer and source order stay outside replay."""

    def __init__(self, model, batch, kind, weight):
        self.inputs = _copy_tree(batch)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.output = _backward(model, self.inputs, kind, weight)
        self.gradients = tuple(param.grad for param in model.parameters())

    def run(self, batch):
        _copy_tree(batch, self.inputs)
        self.graph.replay()
        return self.output, self.gradients


class BatchEngine:
    """Accumulate microbatch gradients into one update over the original source batch."""

    def __init__(self, *, capture=False):
        self.capture = capture
        self.graphs = {}
        self.warmed = set()
        self.gradient_buffers = None
        self.eager_batches = self.replayed_batches = 0

    def begin(self, parameters):
        if self.gradient_buffers is None:
            self.gradient_buffers = tuple(torch.zeros_like(p) for p in parameters)
        else:
            torch._foreach_zero_(self.gradient_buffers)

    def run(self, model, batch, kind, weight, *, capture_ready):
        if self.capture and capture_ready:
            key = kind, _register_keys(batch)
            if key in self.warmed:
                if key not in self.graphs:
                    self.graphs[key] = _CapturedBatch(model, batch, kind, weight)
                self.replayed_batches += 1
                output, gradients = self.graphs[key].run(batch)
            else:
                self.warmed.add(key)
                output, gradients = self.eager(model, batch, kind, weight)
        else:
            output, gradients = self.eager(model, batch, kind, weight)
        pairs = [(buffer, g) for buffer, g in zip(self.gradient_buffers, gradients, strict=True) if g is not None]
        torch._foreach_add_([buffer for buffer, _ in pairs], [g for _, g in pairs])
        return output

    def eager(self, model, batch, kind, weight):
        self.eager_batches += 1
        output = _backward(model, batch, kind, weight)
        return output, tuple(param.grad for param in model.parameters())

    def gradients(self, parameters):
        for parameter, gradient in zip(parameters, self.gradient_buffers, strict=True):
            parameter.grad = gradient


def fit_epoch(model, objective, data, split, *, epoch, batch_size, definitions, device, engine,
              optimizer=None, generator=None, trainable=(), gradient_clip=1., capture_gradients=False):
    training = optimizer is not None
    model.train(training)
    count = data.size(split)
    order = torch.randperm(count, generator=generator).numpy() if training else torch.arange(count).numpy()
    coefficients = tuple(item["weight"] for item in definitions["loss_terms"])
    terms = _terms(data.configuration)
    if tuple(definitions["total_accumulation_order"]) != terms:
        raise ValueError("Recorded joint loss order differs from the executed objective")
    sums = torch.zeros(len(terms), dtype=torch.float64, device=device)
    counts = torch.zeros(len(terms), dtype=torch.int64, device=device)
    order_counts = torch.zeros((2, 3), dtype=torch.int64, device=device)
    norms = torch.zeros((), dtype=torch.float64, device=device)
    parameters = tuple(model.parameters())
    gradient_squares = {}
    updates = 0
    for microbatches in data.batches(split, order, batch_size, epoch=epoch, device=device):
        if training:
            engine.begin(parameters)
        for kind, batch, capture_ready in microbatches:
            if training:
                values, eligible, comparisons = engine.run(model, batch, kind, coefficients, capture_ready=capture_ready)
            else:
                with torch.no_grad():
                    values, eligible, comparisons = objective(model, batch, kind)
            sums += values.sum(0, dtype=torch.float64)
            counts += eligible.sum(0)
            order_counts += comparisons
        if training:
            engine.gradients(parameters)
            if capture_gradients:
                for name, parameter in trainable:
                    group = name.partition(".")[0]
                    gradient_squares[group] = gradient_squares.get(group, 0) + parameter.grad.detach().square().sum()
            norms += torch.nn.utils.clip_grad_norm_(parameters, gradient_clip)
            optimizer.step()
            updates += 1
    means = [value / count for value in sums.tolist()]
    row = dict(epoch=epoch, base_visits=count, total=sum(a * b for a, b in zip(means, coefficients, strict=True)))
    row.update(zip(terms, means, strict=True))
    row.update({f"{name}_eligible": value for name, value in zip(terms, counts.tolist(), strict=True)})
    for prefix, summary in zip(("order", "weak_order"), order_counts.tolist(), strict=True):
        row.update({f"{prefix}_{name}": value for name, value in zip(("comparisons", "correct", "ties"), summary, strict=True)})
    if training:
        row.update(optimizer_updates=updates, learning_rate=optimizer.param_groups[0]["lr"], gradient_norm=norms.item() / updates)
    gradients = {name: math.sqrt(value.item() / updates) for name, value in gradient_squares.items()}
    if any(not math.isfinite(value) for value in (*row.values(), *gradients.values())):
        raise FloatingPointError(f"Nonfinite joint proposal loss or gradient at epoch {epoch} ({split})")
    return row, gradients


def train(data, *, run, device, stop_after=None, resume=False, technical=False, cuda_graph=False,
          disable_progress=False, started=None):
    seed_all(data.seed)
    model, dimensions = data.model()
    config = resolved_configuration(configuration=data.configuration, seed=data.seed, bank=data.bank_path,
                                    dimensions=dimensions, parents=data.parents, technical=technical,
                                    recipe="joint_signed_response_compatibility_and_order")
    config.update(batch_size=BATCH_SOURCES, technical_limit=200, technical_review_every_epoch=False,
                  review_epochs=[2, 100, 500, 1000] if technical else [100, 500, 1000], **data.input_paths)
    engine = BatchEngine(capture=device.type == "cuda" and cuda_graph)
    elapsed = {}

    def timed_epoch(*args, **options):
        start = perf_counter()
        result = fit_epoch(*args, engine=engine, **options)
        delta = perf_counter() - start
        series = elapsed.setdefault(args[3], {"first": delta, "epochs": 0, "total": 0.})
        series.update(last=delta, epochs=series["epochs"] + 1, total=series["total"] + delta)
        return result

    output = fit_multiregion(model.to(device), contributions, data, terms=None, config=config, run=run,
                             stop_after=stop_after, resume=resume, disable_progress=disable_progress,
                             process_started=started, epoch_fn=timed_epoch, definitions=definitions(data.configuration),
                             checkpoint_schema=CHECKPOINT_SCHEMA, plotter=partial(plot_and_link, exposed_fit=True),
                             review_diagnostics=lambda trained, provider, epoch: provider.monitor_diagnostics(trained, epoch),
                             runtime_receipt=dict(cuda_graph=engine.capture, **data.runtime))
    return dict(output, epoch_seconds=elapsed, cuda_graph_shapes=len(engine.graphs),
                replayed_microbatches=engine.replayed_batches, eager_microbatches=engine.eager_batches)


def restore_model(checkpoint, device="cpu"):
    """Load raw proposal weights and public scales without the private fit labels."""
    state = load_trusted_checkpoint(checkpoint)
    if state["schema"] != CHECKPOINT_SCHEMA:
        raise ValueError("Expected a joint proposal generator checkpoint")
    model = JointFlow(**state["dimensions"])
    model.load_state_dict(state["model"])
    return model.to(device).eval(), state["normalization"]
