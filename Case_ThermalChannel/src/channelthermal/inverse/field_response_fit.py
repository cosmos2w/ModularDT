"""Fit and audit a stand-alone Thermal finite-edit response predictor."""

from functools import partial
from itertools import combinations
from time import perf_counter

import numpy as np
import torch
from torch.nn import ModuleDict

from honf_inverse_core.assembly.field_effect_batch import stack_effect_sites
from honf_inverse_core.assembly.field_effect_scoring import (
    finite_effect_loss, functional_effect_loss, paired_effect_components,
)
from honf_inverse_core.assembly.field_effects import FINITE_RESPONSE_SCHEMA, FiniteEffectDecoder, FiniteEffectEncoder
from honf_inverse_core.assembly.field_response_supervision import decision_response_loss
from honf_inverse_core.assembly.multiregion_fit import _fit_epoch, fit_multiregion, resolved_configuration
from honf_inverse_core.assembly.multiregion_recording import plot_and_link, recording_definitions
from honf_runtime.reproducibility import seed_all

from .field_response_data import MIXED, MONITOR_OPERATOR_TYPES
from .inventory_solver import CHANNELS


def _terms(recipe):
    terms = {}
    for fidelity, coefficient in (("measured", 1. / 1.2), ("weak", .2 / 1.2)):
        if fidelity == "weak" and recipe.budget != MIXED:
            continue
        terms[f"{fidelity}_single"] = coefficient
        terms[f"{fidelity}_difference"] = .5 * coefficient
        if recipe.decision_contrast:
            terms[f"{fidelity}_measurement_single"] = .25 * .75 * .5 * coefficient
            terms[f"{fidelity}_measurement_paired"] = .25 * .75 * .5 * coefficient
            terms[f"{fidelity}_edge_demand"] = .25 * .25 * .5 * coefficient
            terms[f"{fidelity}_edge_guard"] = .25 * .25 * .5 * coefficient
        elif recipe.functional:
            terms[f"{fidelity}_functional"] = .25 * coefficient
    return terms


def _record_effect_gradients(counts, fidelity, prediction, targets, observed, first, second):
    """Count nonzero prediction gradients separately from individual pair Huber signals."""
    def record(gradient):
        counts[f"{fidelity}_actions_with_gradient"] += int(gradient.ne(0).any((2, 3)).sum())

    prediction.register_hook(record)
    # On positive quadrature, a Huber pair has nonzero derivative before
    # summation exactly when the two standardized residuals differ.
    residual = prediction.detach() - targets
    signal = observed[:, first] & observed[:, second] & (residual[:, first] != residual[:, second])
    counts[f"{fidelity}_pairs_with_huber_signal"] += int(signal.any((2, 3)).sum())


def _loss(data, model, batch):
    result = {}
    for fidelity, view in batch.items():
        prediction = model["decoder"](model["encoder"], view.sites, view.actions)
        base = finite_effect_loss(prediction, view.targets, view.valid, view.quadrature)
        observed = view.valid & (view.quadrature[:, None, :, None] > 0.)
        first, second = torch.triu_indices(view.actions.shape[1], view.actions.shape[1], 1, device=prediction.device)
        if model.training:
            _record_effect_gradients(data.epoch_counts, fidelity, prediction, view.targets, observed, first, second)
        result[f"{fidelity}_single"] = base.absolute, observed.any((1, 2, 3))
        result[f"{fidelity}_difference"] = base.contrast, (observed[:, first] & observed[:, second]).any((1, 2, 3))
        if view.decision is not None:
            requested, scales, edges, widths, uncertainty = view.decision
            measured = decision_response_loss(prediction, view.targets, view.valid, view.operators, requested,
                                              scales, edges, widths, weak=fidelity == "weak", uncertainty=uncertainty)
            result[f"{fidelity}_measurement_single"] = measured.single, measured.available.any((1, 2, 3))
            result[f"{fidelity}_measurement_paired"] = measured.paired, (measured.paired_weight > 0.).any((1, 2, 3))
            result[f"{fidelity}_edge_demand"] = measured.demand, measured.edge_available[:, :, :-1].any((1, 2, 3))
            result[f"{fidelity}_edge_guard"] = measured.guard, measured.edge_available[:, :, -1].any((1, 2))
            if model.training:
                data.epoch_counts[f"{fidelity}_functional_weight"] += float(measured.paired_weight.detach().sum())
        elif data.recipe.functional:
            measured = functional_effect_loss(prediction, view.targets, view.valid, view.operators,
                                               view.channels, view.margins)
            result[f"{fidelity}_functional"] = measured.value, (measured.weight > 0.).any((1, 2, 3))
            if model.training:
                data.epoch_counts[f"{fidelity}_functional_weight"] += float(measured.weight.detach().sum())
    return result


def _count_columns(data):
    names = ("actions", "nonempty", "pairs", "quadrature_sites", "member_paths", "receiver_paths", "decoded_action_slots",
             "actions_with_gradient", "pairs_with_huber_signal")
    if data.recipe.functional:
        names += ("functional_available", "functional_calibrated", "functional_weight")
        types = data.operator_types if data.recipe.decision_contrast else MONITOR_OPERATOR_TYPES
        names += tuple(f"{operator}_{kind}" for operator in types
                       for kind in ("available", "calibrated"))
        if data.recipe.decision_contrast:
            names += ("single_projection_sites", "edge_available")
    return tuple(f"{fidelity}_{name}" for fidelity in data.fidelities for name in names)


def _response_epoch(model, objective, data, split, **kwargs):
    start = perf_counter()
    data.epoch_counts.clear()
    row, gradient = _fit_epoch(model, objective, data, split, **kwargs)
    if split == "training":
        counts = {name: data.epoch_counts[name] for name in _count_columns(data)}
        data.totals.update(counts)
        row.update(counts, training_seconds=perf_counter() - start)
    return row, gradient


def _definitions(data, terms):
    definitions = recording_definitions(terms.items())
    definitions.update(
        fixed_base_denominator=True,
        training_reduction="Weighted fidelity losses with all scheduled parent slots in the denominator. "
                           "Unavailable action and pair groups contribute zero.",
        validation_reduction="Same fixed parent denominator on the historical FIT monitors with shared "
                             "study sites and offered actions. This is a FIT diagnostic.",
        selection="Best fixed FIT monitor objective is for inspection. Compare raw prespecified epochs.",
    )
    for columns in (definitions["training_columns"], definitions["validation_columns"]):
        for column in columns:
            if column["name"] in terms:
                column["meaning"] = f"Mean {column['name'].replace('_', ' ')} loss across all scheduled parent slots"
    definitions["training_columns"] += [
        {"name": name, "dtype": "float" if name.endswith("_weight") else "int", "unit": "count",
         "meaning": f"Accumulated {name.replace('_', ' ')} over training parent visits this epoch"}
        for name in _count_columns(data)
    ]
    definitions["training_columns"].append({"name": "training_seconds", "dtype": "float", "unit": "s",
                                             "meaning": "Elapsed minibatch preparation, forward, backward and update"})
    return definitions


@torch.inference_mode()
def _review(model, data, epoch):
    """Reduce common and differing responses on identical FIT actions and physical sites."""
    device = next(model.parameters()).device
    detail = []
    maximum_reduction_error = 0.
    for indices in torch.arange(len(data.monitors)).split(4):
        batch = data.batch("monitoring", indices, epoch=0, device=device)
        for fidelity, view in batch.items():
            estimate = model["decoder"](model["encoder"], view.sites, view.actions)
            target, error, mass = paired_effect_components(estimate, view.targets, view.valid, view.quadrature)
            for terms in (target, error):
                residual = (terms[..., 0] + .25 * terms[..., 1] - terms[..., 2]).abs()
                if residual.numel():
                    maximum_reduction_error = max(maximum_reduction_error, float((residual / (1. + terms[..., 2])).max()))
            target, error, mass = (value.cpu().numpy() for value in (target, error, mass))
            for row, index in enumerate(indices):
                source = data.monitors[int(index)]
                catalog = data._catalog(source, fidelity)
                actions = data._actions(catalog, source, fidelity, 0, True)
                held = set(catalog.held)
                seen = set(catalog.train)
                for pair, (first, second) in enumerate(combinations(range(view.actions.shape[1]), 2)):
                    if second >= len(actions):
                        continue
                    left, right = actions[first], actions[second]
                    detail.append({
                        "source": source, "source_id": data.bank.sources[source]["source_id"], "fidelity": fidelity,
                        "physical_children": [catalog.identities[left], catalog.identities[right]],
                        "held_edits": int(left in held) + int(right in held),
                        "training_eligible_edits": int(left in seen) + int(right in seen),
                        "target_energy_standardized": target[row, pair].tolist(),
                        "squared_error_standardized": error[row, pair].tolist(),
                        "common_measure": mass[row, pair].tolist(),
                    })
    if maximum_reduction_error > 1.e-9:
        raise ArithmeticError(f"Paired response squared-error identity failed: {maximum_reduction_error}")
    summary = []
    for fidelity in data.fidelities:
        for held in (0, 1, 2):
            eligible = [row for row in detail if row["fidelity"] == fidelity and row["held_edits"] == held]
            if not eligible:
                continue
            target = np.asarray([row["target_energy_standardized"] for row in eligible]).sum(0)
            error = np.asarray([row["squared_error_standardized"] for row in eligible]).sum(0)
            measure = np.asarray([row["common_measure"] for row in eligible]).sum(0)
            summary.append({
                "fidelity": fidelity, "held_edits": held, "pairs": len(eligible),
                "parents": len({row["source"] for row in eligible}),
                "fields": {name: {"target_energy": target[i].tolist(), "squared_error": error[i].tolist(),
                                   "common_measure": float(measure[i])} for i, name in enumerate(CHANNELS)},
            })
    return {"pair_energy_columns": ["mean", "difference", "direct_average"], "fit_response_pairs": summary,
            "fit_pair_records": detail, "pair_identity_max_relative_residual": maximum_reduction_error,
            "fit_exposure_records": data.saved, "cumulative_training_exposures": dict(data.totals),
            "response_epoch": epoch}


def fit_thermal_response(data, *, name, device, stop=None, resume=False, process_started=None,
                         quiet=False, technical=False, runtime_receipt=None):
    """Use the shared fit, optimizer, recorder and recovery owners with response-specific batches."""
    recipe = data.recipe
    seed_all(recipe.seed)
    scene = data._prepared(data.train[0])
    sampled = stack_effect_sites([scene], [np.arange(4)], "cpu", receiver_value_dim=data.projected_width)
    encoder = FiniteEffectEncoder.from_sites(sampled, width=32)
    decoder = FiniteEffectDecoder(encoder.width, sampled.free.shape[-1])
    model = ModuleDict({"encoder": encoder, "decoder": decoder}).to(device)
    config = resolved_configuration(configuration=name, seed=recipe.seed, bank=data.provider["bank"],
                                    dimensions=encoder.dimensions, technical=technical,
                                    parents=dict(observer=data.capture.teacher, physical_view=recipe.physical,
                                                 relation_treatment=recipe.relation),
                                    recipe=dict(label_budget=recipe.budget, rotate_partners=recipe.rotate,
                                                concentrated_functional=recipe.functional))
    config.update(total_epochs=recipe.horizon, review_epochs=[100, 300, recipe.horizon], batch_size=16,
                  technical_limit=2, technical_review_every_epoch=True)
    config["schedule"].update(schedule_epochs=recipe.horizon, peak_lr=.001, final_lr=.0001)
    if recipe.decision_contrast:
        config["recipe"]["decision_contrast"] = True
    terms = _terms(recipe)
    return fit_multiregion(
        model, partial(_loss, data), data, terms=terms, config=config, run=data.run, stop_after=stop, resume=resume,
        disable_progress=quiet, process_started=process_started, epoch_fn=_response_epoch,
        definitions=_definitions(data, terms), checkpoint_schema=FINITE_RESPONSE_SCHEMA,
        plotter=partial(plot_and_link, exposed_fit=True, monitor_label="Fixed FIT response monitor"),
        review_diagnostics=_review, runtime_receipt=runtime_receipt,
    )
