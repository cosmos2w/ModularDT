"""Source-balanced training of a conditional flow on measured and weak interventions."""

from functools import partial
import math

import torch

from honf_runtime.compat import load_trusted_checkpoint
from honf_runtime.reproducibility import seed_all

from .field_recipes import CONFIGURATIONS
from .field_replay import PreferenceReplay, REPLAY_DRAWS, REPLAY_TERMS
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


def _loss_spec(velocity, weak_velocity_weight=None):
    if not velocity:
        return TERMS, WEIGHTS
    from .field_objective import FIELD_VELOCITY_LOSS_NAMES, FIELD_VELOCITY_LOSS_WEIGHTS
    weights = FIELD_VELOCITY_LOSS_WEIGHTS
    if weak_velocity_weight is not None:
        if not math.isfinite(weak_velocity_weight) or weak_velocity_weight < 0:
            raise ValueError("Expected a finite nonnegative weak velocity weight")
        weights = (weights[0], weak_velocity_weight)
    return TERMS + FIELD_VELOCITY_LOSS_NAMES, WEIGHTS + weights


def definitions(*, velocity=False, focused=False, weak_velocity_weight=None, replay=None, analytic_path=False):
    if analytic_path and replay is None:
        raise ValueError("Analytic path targets require supplementary replay")
    if not velocity and (weak_velocity_weight is not None or replay is not None):
        raise ValueError("Conditional replay and velocity weights require paired velocity")
    terms, weights = _loss_spec(velocity, weak_velocity_weight)
    if replay is not None:
        if replay not in ("joint", "interleaved"):
            raise ValueError("Unknown preference replay mode")
        terms += REPLAY_TERMS
        weights += (1., 1.)
    result = recording_definitions(zip(terms, weights, strict=True))
    result.update(
        training_reduction="Mean across source visits. Divide measured flow by eight and weak flow by four. "
                           "One pair per fidelity at most. Empty slots contribute zero. Apply weak question mass "
                           "once. Paired loss is a signed two-draw estimate. Combine terms in the saved order.",
        validation_reduction="Same fixed-denominator objective on frozen questions and noise for exposed FIT "
                             "diagnostics only. No inverse DEV, TEST or independent verification examples.",
        selection="Minimum exposed FIT diagnostic total for inspection. Comparisons use raw terminal weights.",
    )
    if velocity:
        result["training_reduction"] += (
            " Compare both velocities at a common mixture state, averaging two draws per pair."
            " Weight by density overlap and divide by 0.01 plus squared reference change per free rank."
            " Use the oriented reference for the denominator even for neutral supervision."
        )
    if replay is not None:
        target = "absolute velocity along private posterior-mean paths" if analytic_path else "sampled flow"
        result["training_reduction"] += (
            f" Replay every reliable preference once with {REPLAY_DRAWS} matched Gaussian draws per sign."
            f" Add the question means of confidence-weighted {target} and normalized paired velocity."
            " A joint batch uses a single optimizer update. Interleaved replay updates after its source batch."
        )
        result["validation_reduction"] += " Include fixed replay draws on the same exposed FIT sources."
        result["preference_replay"] = replay
        if analytic_path:
            result["training_reduction"] += " Assign the eight projected Euler stages without replacement."
            result["validation_reduction"] += " Use identical analytic targets on fixed monitor noise."
            result["replay_flow_target"] = "analytic_path"
    if focused:
        result["training_columns"].append(dict(name="clipped_fraction", dtype="float", unit="fraction",
            meaning="Fraction of training batches with pre-clip parameter gradient norm above the limit"))
    for table in ("training_columns", "validation_columns"):
        for column in result[table]:
            name = column["name"]
            if name.removesuffix("_eligible") in REPLAY_TERMS:
                column["meaning"] = ("Number of replayed questions" if name.endswith("_eligible") else
                                     f"Confidence weighted mean {name.replace('_', ' ')} loss per replayed question")
            elif name in terms:
                column["meaning"] = f"Mean {name.replace('_', ' ')} per visited source before outer weighting"
            elif name.endswith("_eligible"):
                column["meaning"] = "Number of eligible sampled draws or paired comparisons"
            elif name == "partition":
                column["meaning"] = "Diagnostic on the fixed exposed FIT sources"
        result[table].extend(dict(name=name, meaning=meaning, dtype="float", unit="dimensionless")
                             for name, meaning in DIAGNOSTICS.items())
    return result


def fit_epoch(model, objective, data, split, *, epoch, batch_size, definitions, device, optimizer=None,
              generator=None, trainable=(), gradient_clip=1., capture_gradients=False,
              replay_batches=None, weak_velocity_weight=None):
    """Keep original source batches and optionally teach paired response at every batch."""
    terms, weights = _loss_spec(data.recipe.velocity, weak_velocity_weight)
    replay = None if replay_batches is None else replay_batches[split]
    mode = definitions.get("preference_replay")
    if (mode is None) != (replay is None):
        raise ValueError("Saved preference replay mode differs from the active batches")
    all_terms, all_weights = (terms, weights) if replay is None else (terms + REPLAY_TERMS, weights + (1., 1.))
    components_count = len(terms) + 2
    if (tuple(definitions["total_accumulation_order"]) != all_terms
            or tuple(t["weight"] for t in definitions["loss_terms"]) != all_weights):
        raise ValueError("Saved field objective or accumulation order changed")
    training = optimizer is not None
    model.train(training)
    count = data.size(split)
    order = torch.randperm(count, generator=generator) if training else torch.arange(count)
    sums = torch.zeros(len(terms) + len(DIAGNOSTICS), dtype=torch.float64, device=device)
    eligible = torch.zeros(len(terms), dtype=torch.int64, device=device)
    norms = torch.zeros((), dtype=torch.float64, device=device)
    clipped = torch.zeros((), dtype=torch.int64, device=device)
    updates, seen = 0, 0
    gradient_squares = {}
    replayed = 0
    replay_sums = sums.new_zeros(len(REPLAY_TERMS)) if replay is not None else None

    @torch.no_grad()
    def advance():
        nonlocal norms, clipped, updates
        if capture_gradients:
            for name, parameter in trainable:
                if parameter.grad is not None:
                    group = name.partition(".")[0]
                    gradient_squares[group] = gradient_squares.get(group, 0) + parameter.grad.square().sum()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip)
        norms += norm
        if data.recipe.focus:
            clipped += norm > gradient_clip
        optimizer.step()
        updates += 1

    for index_in_epoch, indices in enumerate(order.split(batch_size)):
        size = len(indices)
        flow, pairs = data.batch(split, indices.tolist(), epoch=epoch, device=device)
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            values = objective(model, flow, pairs, sources=size)
            if training:
                values.total.backward()
            extra = None
            if replay is not None:
                if training and mode == "interleaved":
                    advance()
                    optimizer.zero_grad(set_to_none=True)
                extra = replay.calculate(model, index_in_epoch, epoch, monitor=not training)
                if training and extra is not None:
                    sum(extra[1]).backward()
        with torch.no_grad():
            seen += size
            components = [getattr(values, key) for key in (*terms, "measured_discrepancy", "weak_discrepancy")]
            sums[:components_count] += torch.stack(components).double() * size
            for index, batch in enumerate((flow, pairs)):
                if batch is None:
                    continue
                live = batch.weight > 0
                eligible[index] += (live & ~batch.weak).sum()
                eligible[index + 2] += (live & batch.weak).sum()
                sums[index + components_count] += (batch.weight * batch.weak).sum(dtype=torch.float64) / (4 if index == 0 else 1)
            if data.recipe.velocity and pairs is not None:
                live = ((pairs.weight > 0) & (pairs.conditions["rank"][::2] > 0)
                        & (pairs.probabilities.sum(-1) > 0).all(1))
                eligible[4] += (live & ~pairs.weak).sum()
                eligible[5] += (live & pairs.weak).sum()
            if training and mode != "interleaved":
                advance()
            if extra is not None:
                questions, losses = extra
                replay_sums += torch.stack(losses).double() * questions
                replayed += questions
                if training and mode == "interleaved":
                    advance()
    if seen != count:
        raise ValueError("An epoch must use the entire declared source order exactly once")
    row = dict(zip((*terms, *DIAGNOSTICS), (sums / count).tolist(), strict=True))
    if replay is not None:
        if replayed != replay.size:
            raise ValueError("Replay did not cover every comparison exactly once")
        row.update(zip(REPLAY_TERMS, (replay_sums / replayed).tolist(), strict=True))
        row.update({f"{key}_eligible": replayed for key in REPLAY_TERMS})
    row.update(epoch=epoch, base_visits=count, total=sum(row[key] * w for key, w in zip(all_terms, all_weights, strict=True)))
    row.update({f"{key}_eligible": value for key, value in zip(terms, eligible.tolist(), strict=True)})
    if training:
        if data.recipe.focus:
            row.update(clipped_fraction=clipped.item() / updates)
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
    objective = field_edit_objective
    mode = config.get("preference_replay")
    weak_weight = config.get("weak_velocity_weight")
    analytic_path = config.get("analytic_replay_path", False)
    metrics = definitions(velocity=data.recipe.velocity, focused=bool(data.recipe.focus),
                          weak_velocity_weight=weak_weight, replay=mode, analytic_path=analytic_path)
    if config.get("include_unguarded_preferences"):
        metrics["training_reduction"] += " Include unguarded preference pairs only in supplementary training replay."
        metrics["validation_reduction"] += " The replay monitor uses only the original guarded preference pairs."
    if config.get("include_protected_reversals"):
        metrics["training_reduction"] += (
            " Include protected multi-demand hard reversals in the replay mean with their original progress rules."
        )
        metrics["validation_reduction"] += " Exclude supplementary hard reversals from the replay monitor."
    batches = None
    if mode is not None:
        batches = {split: PreferenceReplay(data.replay_examples(split), data.packet, seed=data.seed, device=device,
                                           analytic_path=analytic_path,
                                           batches=math.ceil(data.size(split) / config["batch_size"]))
                   for split in ("training", "monitoring")}
        config["replay_comparisons"] = {split: lesson.size for split, lesson in batches.items()}
        config["replay_draws"] = REPLAY_DRAWS
    epoch_fn = fit_epoch
    if weak_weight is not None or mode is not None:
        epoch_fn = partial(fit_epoch, replay_batches=batches, weak_velocity_weight=weak_weight)
    review = None
    if data.recipe.focus:
        from .field_gradients import review_field_gradients
        objective = partial(field_edit_objective, paired_velocity=data.recipe.velocity)
        if weak_weight is not None:
            objective = partial(objective, velocity_weights=_loss_spec(True, weak_weight)[1][-2:])
        review = partial(review_field_gradients, objective=objective, definitions=metrics)
        if batches is not None:
            review = partial(review, replay=batches["monitoring"])
    return fit_multiregion(
        model.to(device), objective, data, terms=None, config=config, run=run, stop_after=stop_after,
        resume=resume, disable_progress=disable_progress, process_started=started, epoch_fn=epoch_fn,
        definitions=metrics, checkpoint_schema=CHECKPOINT_SCHEMA, review_diagnostics=review,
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
