"""Source-balanced training of a conditional flow on measured and weak interventions."""

from functools import partial
import math

import torch

from honf_runtime.compat import load_trusted_checkpoint
from honf_runtime.reproducibility import seed_all

from .field_encoding import CONFIGURATIONS
from .field_objective import FIELD_LOSS_NAMES as TERMS, FIELD_LOSS_WEIGHTS as WEIGHTS
from .multiregion_fit import fit_multiregion, resolved_configuration
from .multiregion_recording import plot_and_link, recording_definitions

CHECKPOINT_SCHEMA = "honf_field_edit_flow_v1"
DIAGNOSTICS = {
    "measured_discrepancy": "Nonnegative descriptive kernel discrepancy on measured comparisons",
    "weak_discrepancy": "Nonnegative descriptive kernel discrepancy on weak comparisons",
    "weak_flow_mass": "Sum of effective question weights divided by four times source count",
    "weak_pair_mass": "Sum of minimum paired question weights divided by source count",
}


def definitions():
    result = recording_definitions(zip(TERMS, WEIGHTS, strict=True))
    result.update(
        training_reduction="Mean across source visits. Divide measured flow by eight and weak flow by four. "
                           "One pair per fidelity at most. Empty slots contribute zero. Apply weak question mass "
                           "once. Paired loss is a signed two-draw estimate. Combine terms in the saved order.",
        validation_reduction="Same fixed-denominator objective on frozen questions and noise for exposed FIT "
                             "diagnostics only. No inverse DEV, TEST or independent verification examples.",
        selection="Minimum exposed FIT diagnostic total for inspection. Comparisons use raw terminal weights.",
    )
    for table in ("training_columns", "validation_columns"):
        for column in result[table]:
            name = column["name"]
            if name in TERMS:
                column["meaning"] = f"Mean {name.replace('_', ' ')} per visited source before outer weighting"
            elif name.endswith("_eligible"):
                column["meaning"] = "Number of eligible sampled draws or paired comparisons"
            elif name == "partition":
                column["meaning"] = "Diagnostic on the fixed exposed FIT sources"
        result[table].extend(dict(name=name, meaning=meaning, dtype="float", unit="dimensionless")
                             for name, meaning in DIAGNOSTICS.items())
    return result


def fit_epoch(model, objective, data, split, *, epoch, batch_size, definitions, device, optimizer=None,
              generator=None, trainable=(), gradient_clip=1., capture_gradients=False):
    """Preserve one optimizer update per source batch, including a shorter last batch."""
    if (tuple(definitions["total_accumulation_order"]) != TERMS
            or tuple(t["weight"] for t in definitions["loss_terms"]) != WEIGHTS):
        raise ValueError("Saved field objective or accumulation order changed")
    training = optimizer is not None
    model.train(training)
    count = data.size(split)
    order = torch.randperm(count, generator=generator) if training else torch.arange(count)
    sums = torch.zeros(len(TERMS) + len(DIAGNOSTICS), dtype=torch.float64, device=device)
    eligible = torch.zeros(len(TERMS), dtype=torch.int64, device=device)
    norms = torch.zeros((), dtype=torch.float64, device=device)
    updates, seen = 0, 0
    gradient_squares = {}
    for indices in order.split(batch_size):
        size = len(indices)
        flow, pairs = data.batch(split, indices.tolist(), epoch=epoch, device=device)
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            values = objective(model, flow, pairs, sources=size)
            if training:
                values.total.backward()
        with torch.no_grad():
            seen += size
            components = [getattr(values, key) for key in (*TERMS, "measured_discrepancy", "weak_discrepancy")]
            sums[:6] += torch.stack(components).double() * size
            for index, batch in enumerate((flow, pairs)):
                if batch is None:
                    continue
                live = batch.weight > 0
                eligible[index] += (live & ~batch.weak).sum()
                eligible[index + 2] += (live & batch.weak).sum()
                sums[index + 6] += (batch.weight * batch.weak).sum(dtype=torch.float64) / (4 if index == 0 else 1)
            if training:
                if capture_gradients:
                    for name, parameter in trainable:
                        if parameter.grad is not None:
                            group = name.partition(".")[0]
                            gradient_squares[group] = gradient_squares.get(group, 0) + parameter.grad.square().sum()
                norms += torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip)
                optimizer.step()
                updates += 1
    if seen != count:
        raise ValueError("An epoch must use the entire declared source order exactly once")
    row = dict(zip((*TERMS, *DIAGNOSTICS), (sums / count).tolist(), strict=True))
    row.update(epoch=epoch, base_visits=count, total=sum(row[key] * w for key, w in zip(TERMS, WEIGHTS, strict=True)))
    row.update({f"{key}_eligible": value for key, value in zip(TERMS, eligible.tolist(), strict=True)})
    if training:
        row.update(optimizer_updates=updates, learning_rate=optimizer.param_groups[0]["lr"],
                   gradient_norm=norms.item() / updates)
    gradients = {key: math.sqrt(value.item() / updates) for key, value in gradient_squares.items()}
    if not all(math.isfinite(value) for value in (*row.values(), *gradients.values())):
        raise FloatingPointError(f"Nonfinite field-edit objective or gradient at epoch {epoch} ({split})")
    return row, gradients


def train(data, *, run, device, stop_after=None, resume=False, technical=False, disable_progress=False, started=None):
    from .field_objective import field_edit_objective

    seed_all(data.seed)
    model, dimensions = data.model()
    config = resolved_configuration(configuration=data.configuration, seed=data.seed, bank=str(data.bank_path),
                                    dimensions=dimensions, parents=data.parents, technical=technical,
                                    recipe="field_conditioned_continuous_action_flow")
    config.update(batch_size=16, technical_limit=100, technical_review_every_epoch=False,
                  review_epochs=[2, 100, 500, 1000] if technical else [100, 500, 1000], **data.input_paths)
    return fit_multiregion(
        model.to(device), field_edit_objective, data, terms=None, config=config, run=run, stop_after=stop_after,
        resume=resume, disable_progress=disable_progress, process_started=started, epoch_fn=fit_epoch,
        definitions=definitions(), checkpoint_schema=CHECKPOINT_SCHEMA,
        plotter=partial(plot_and_link, exposed_fit=True, monitor_label="Fixed exposed FIT requests"),
    )


def restore_model(checkpoint, device):
    from .field_flow import FieldFlow

    state = load_trusted_checkpoint(checkpoint, map_location="cpu")
    if state["schema"] != CHECKPOINT_SCHEMA or state["configuration"] not in CONFIGURATIONS:
        raise ValueError("Expected a field-edit flow checkpoint")
    model = FieldFlow(**state["dimensions"])
    model.load_state_dict(state["model"])
    return model.eval().to(device), state["normalization"], state["configuration"], state["seed"], state["epoch"]
