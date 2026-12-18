"""Matched fixed-motion diagnostics using only the recorded FIT and internal bank."""

from __future__ import annotations

import csv
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from honf_inverse_core.assembly.multiregion_decisions import request_cost
from honf_inverse_core.assembly.multiregion_network import CONFIGURATIONS
from honf_inverse_core.assembly.multiregion_support import SupportedValues
from honf_inverse_core.assembly.response_fit import CONFIG_PATH, DEFINITION_PATH
from honf_inverse_core.assembly.response_objective import _huber

from .local_assembly import DOMAIN, MEMBER_LOW, MIN_CENTER_DISTANCE
from .multiregion_dataset import read_json, save_json
from .multiregion_operations import CHANNELS, DY, NAMES, SECTION, UNITS, XY
from .multiregion_requests import keyed
from .multiregion_train import load_multiregion_model
from .multiregion_train_inputs import prepare_multiregion_data
from .transport_geometry import MEMBER_RANGE

EPOCHS = (0, 100, 500, 1000)
PANELS = ("training_diagnostic", "monitoring", "visited_diagnostic")
MEMBER_PERMUTATION = "whole_member_permutation"


def _array(value):
    return value.detach().cpu().numpy()


def _nan(value, valid):
    return torch.where(valid, value, torch.nan)


def _best(cost, available):
    return _nan(cost.masked_fill(~available, torch.inf).amin(-1), available.any(-1))


def _choice(cost, available, hit, inward, tie):
    """Preserve ties after exact eligibility, then inward margin or violation."""
    exact = available & hit
    best_inward = inward.masked_fill(~exact, -torch.inf).amax(-1, keepdim=True)
    best_hit = exact & (inward >= best_inward - tie[:, None])
    minimum = _best(cost, available)
    return torch.where(exact.any(-1, keepdim=True), best_hit, available & (cost <= minimum[:, None] + tie[:, None]))


def _inward(values, request):
    lower, upper = request["bounds"].unbind(-1)
    by_term = torch.minimum(values.values - lower[:, None], upper[:, None] - values.values)
    margin = by_term.masked_fill(~request["terms"][:, None], torch.inf).amin(-1)
    return margin.masked_fill((request["terms"][:, None] & ~values.valid).any(-1), -torch.inf)


def _operation_hits(values, request):
    measured = values.values
    lower, upper = request["bounds"].unbind(-1)
    lower_closed, upper_closed = request["closure"].unbind(-1)
    lower_hit = torch.where(lower_closed[:, None], measured >= lower[:, None], measured > lower[:, None])
    upper_hit = torch.where(upper_closed[:, None], measured <= upper[:, None], measured < upper[:, None])
    accepted = (~request["terms"][:, None] | (lower_hit & upper_hit & values.valid)).all(-1)
    floor = request["distance_floor"][:, None]
    return accepted & ((floor == 0) | (request["distance"] > floor))


def _quantities(
    support, field, valid, after, after_valid, estimated_field, change, prediction, predicted_after, legal,
    correction=None,
):
    truth = support.operations(after, after_valid)
    base_truth = support.operations(field, valid)
    level_valid = truth.valid & predicted_after.valid & legal[..., None]
    change_valid = level_valid & base_truth.valid[:, None] & prediction.valid[:, None]
    common = after_valid & valid[:, None]
    actual, _ = support.operation_change(field[:, None], after - field[:, None], common)
    estimate, _ = support.operation_change(estimated_field[:, None], change, common)
    if correction is not None:
        estimate = estimate - correction
    return (
        _nan(predicted_after.values, level_valid), _nan(truth.values, level_valid),
        _nan(estimate, change_valid), _nan(actual, change_valid),
    )


def _field_error(support, error, valid):
    weights = support.field_reduction
    count = weights.ne(0).to(error.dtype) @ valid.to(error.dtype)
    divisor = weights @ valid.to(error.dtype)
    masked = torch.where(valid, error, 0.0)
    moment = lambda value: _nan((weights @ value) / divisor.clamp_min(1e-12), divisor > 0)
    peak = torch.stack([
        masked.abs().masked_fill(~(valid & selected[:, None]), -torch.inf).amax(-2)
        for selected in weights.ne(0)
    ], -2)
    return {
        "count": count.to(torch.int32), "weight": divisor, "bias": moment(masked),
        "mae": moment(masked.abs()), "rmse": moment(masked.square()).sqrt(), "max_abs": _nan(peak, divisor > 0),
    }


def _physical_contact(batch):
    active = batch["active"]
    position = batch["members"][..., :2] * batch["members"].new_tensor(MEMBER_RANGE[:2])
    position = position + batch["members"].new_tensor(MEMBER_LOW[:2])
    child = position[:, None] + batch["motion"][..., :2] * batch["motion"].new_tensor(MEMBER_RANGE[:2])
    distinct = ~torch.eye(active.size(-1), device=active.device, dtype=torch.bool)
    pairs = active[..., :, None] & active[..., None, :] & distinct

    def clearance(centers, mask):
        length = torch.linalg.vector_norm(centers[..., :, None, :] - centers[..., None, :, :], dim=-1)
        return length.masked_fill(~mask, torch.inf).amin((-2, -1)) - MIN_CENTER_DISTANCE

    return clearance(position, pairs), clearance(child, pairs[:, None])


def _transport(before, after, mask, corrected, forecast, channel_scale, legal):
    section = torch.as_tensor(SECTION, device=before.device)
    factors = torch.tensor([0, 4], device=before.device)

    def extract(field):
        return field.index_select(-2, section).index_select(-1, factors)

    def terms(base, delta):
        u, temperature = extract(base).unbind(-1)
        du, dt = extract(delta).unbind(-1)
        finite = torch.stack((temperature * du, u * dt, du * dt), -1)
        return finite.unflatten(-2, (2, 32)).sum(-2) * (DY * channel_scale[0] * channel_scale[4])

    eligible = extract(mask).reshape(*legal.shape, 2, 32, 2).all((-2, -1)) & legal[..., None]
    predicted = terms(corrected[:, None], forecast.physical_change)
    observed = terms(before[:, None], after - before[:, None])
    return _array(_nan(predicted, eligible[..., None])), _array(_nan(observed, eligible[..., None]))


def _fixed_direction(batch, measured_base):
    lower, upper = batch["bounds"].unbind(-1)
    midpoint = torch.where(lower.isfinite() & upper.isfinite(), (lower + upper) / 2, 0.0)
    sign = torch.where(
        ~upper.isfinite(), 1.0, torch.where(~lower.isfinite(), -1.0, (midpoint - measured_base.values).sign()),
    )
    scope = batch["terms"] & ~batch["guards"] & measured_base.valid
    direction = torch.where(scope, sign, 0.0)
    return direction / torch.linalg.vector_norm(direction, dim=-1, keepdim=True).clamp_min(1)


def _forecast_records(model, state, forecast, batch, normalization):
    support = model.support
    labels = support.label_mask
    legal = batch["motion_valid"]
    physical_base, physical_next = batch["physical_base"], batch["physical_next"]
    teacher_base, teacher_next = batch["values"], batch["teacher_next"]
    current = model.current(state)
    teacher_valid = batch["teacher_next_valid"] & labels & forecast.next_valid & legal[..., None, None]
    physical_valid = batch["physical_next_valid"] & labels & forecast.next_valid & legal[..., None, None]
    teacher_base_valid = batch["valid"] & labels
    physical_base_valid = batch["physical_base_valid"] & labels
    teacher_common = teacher_valid & teacher_base_valid[:, None]
    physical_common = physical_valid & physical_base_valid[:, None] & teacher_base_valid[:, None]
    field_scales = np.asarray(normalization["field"], np.float64)
    operation_scales = torch.as_tensor(normalization["level"], device=batch["values"].device)
    output, changes = {}, {}
    reduced = (
        None if state.reduced_coefficients is None else model.response.reduced_change_prediction(state, batch["motion"])
    )
    for prefix, reference, base_valid, after, after_valid, estimated_field, change, base_estimate, next_estimate in (
        ("teacher", teacher_base, teacher_base_valid, teacher_next, teacher_valid, state.values,
         forecast.teacher_change, forecast.teacher_base_operations, forecast.teacher_operations),
        ("physical", physical_base, physical_base_valid, physical_next, physical_valid, current.field,
         forecast.physical_change, forecast.physical_base_operations, forecast.physical_operations),
    ):
        quantities = _quantities(
            support, reference, base_valid, after, after_valid, estimated_field, change, base_estimate,
            next_estimate, legal, correction=reduced if prefix == "physical" else None,
        )
        changes[prefix] = quantities[2:]
        for suffix, value in zip(("forecast_level", "observed_level", "forecast_change", "observed_change"), quantities, strict=True):
            output[f"{prefix}_{suffix}"] = _array(value * operation_scales)
        predicted_delta, observed_delta = quantities[2:]
        known = observed_delta.abs() > batch["tie"][:, None, None]
        output[f"{prefix}_sign"] = _array(_nan(predicted_delta.sign().eq(observed_delta.sign()).to(predicted_delta.dtype), known))

    # Scalar corrections do not estimate a corrected field. Record teacher-only fields distinctly.
    native = (
        ("teacher_level", forecast.teacher_next - teacher_next, teacher_valid),
        ("teacher_change", forecast.teacher_change - teacher_next + teacher_base[:, None], teacher_common),
    )
    if model.has_physical_field:
        native += (
            ("physical_level", forecast.physical_next - physical_next, physical_valid),
            ("physical_change", forecast.physical_change - physical_next + physical_base[:, None], physical_common),
        )
    for name, error, valid in native:
        for statistic, values in _field_error(support, error, valid).items():
            output[f"{name}_field_{statistic}"] = _array(values)
    if model.has_physical_field:
        predicted, measured = _transport(
            physical_base, physical_next, physical_common, current.field, forecast, field_scales, legal,
        )
        output["transport_forecast_contributions"] = predicted
        output["transport_observed_contributions"] = measured
    base_operations = support.operations(physical_base, physical_base_valid)
    truth = support.operations(physical_next, physical_valid)
    predicted_cost, predicted_valid = request_cost(forecast.physical_operations, batch, batch["distance"], planning=False)
    comparable = batch["candidate_cost_valid"] & legal & predicted_valid
    measured_cost = batch["candidate_cost"]
    measured_inward = _inward(truth, batch)
    predicted_inward = _inward(forecast.physical_operations, batch)
    measured_best = _choice(measured_cost, comparable, batch["candidate_hit"], measured_inward, batch["tie"])
    predicted_hit = _operation_hits(forecast.physical_operations, batch)
    predicted_best = _choice(predicted_cost, comparable, predicted_hit, predicted_inward, batch["tie"])
    # Each visited action may be a different layout. Never combine component extrema into a reported hit.
    direction = _fixed_direction(batch, base_operations)
    predicted_change, measured_change = changes["physical"]
    common = measured_change.isfinite() & predicted_change.isfinite()
    directional_valid = (~direction.ne(0)[:, None] | common).all(-1) & direction.ne(0).any(-1)[:, None] & legal
    measured_projection = (measured_change.nan_to_num() * direction[:, None]).sum(-1)
    predicted_projection = (predicted_change.nan_to_num() * direction[:, None]).sum(-1)
    observed_level = truth.values * operation_scales
    eligible_levels = truth.valid & legal[..., None]
    op_min = _nan(observed_level.masked_fill(~eligible_levels, torch.inf).amin(1), eligible_levels.any(1))
    op_max = _nan(observed_level.masked_fill(~eligible_levels, -torch.inf).amax(1), eligible_levels.any(1))
    first_cost = measured_cost[:, :1]
    useful = (
        (measured_cost < first_cost - batch["tie"][:, None]) | batch["candidate_hit"]
    ) & legal & batch["candidate_cost_valid"] & batch["current_cost_valid"][:, None]
    useful &= ~(batch["guard_loss"] | batch["guard_worse"]) & batch["motion"].ne(0).any((-2, -1))
    nearest_root, nearest_action = _physical_contact(batch)
    dominant = torch.linalg.vector_norm(batch["motion"], dim=-1).argmax(-1)
    action_index = torch.arange(batch["motion"].size(1), device=legal.device)
    actual = batch["motion"][torch.arange(legal.size(0), device=legal.device)[:, None], action_index, dominant]
    axis = actual.abs().argmax(-1)
    sign = actual.gather(-1, axis[..., None]).squeeze(-1).sign().to(torch.int8)
    has_move = batch["motion"].ne(0).any((-2, -1)) & legal

    active_count = batch["active"].sum(-1, keepdim=True).clamp_min(1)
    component_square = batch["motion"].square().sum(-2)
    pos_rms = (component_square[..., :2].sum(-1) / (2 * active_count)).sqrt()
    power_rms = (component_square[..., 2] / active_count).sqrt()
    best_cost = _best(measured_cost, comparable)
    best_loss = _best(measured_cost, predicted_best)
    same_member = (dominant[:, :, None] == dominant[:, None, :]) & (axis[:, :, None] == axis[:, None, :])
    same_direction = same_member & (sign[:, :, None] == sign[:, None, :])
    joint_best = (predicted_best & has_move)[:, :, None] & (measured_best & has_move)[:, None, :]
    sign_available = joint_best.any((-2, -1))
    save = {
        "member_features": batch["members"], "active_members": batch["active"], "reynolds": 200 * batch["members"][:, 0, 3],
        "motion": batch["motion"], "legal": legal, "family_within_base": batch["family"], "wider": batch["wider"],
        "fixed_total": batch["fixed_total"], "terms": batch["terms"], "guards": batch["guards"],
        "bounds": batch["bounds"] * operation_scales[:, None], "closure": batch["closure"],
        "distance_floor": batch["distance_floor"], "assigned_position_distance": batch["distance"],
        "executed_position_rms": _nan(pos_rms, legal), "executed_power_rms": _nan(power_rms, legal),
        "maximum_position_range_fraction": _nan(batch["motion"][..., :2].abs().amax((-2, -1)), legal),
        "maximum_power_range_fraction": _nan(batch["motion"][..., 2].abs().amax(-1), legal),
        "physical_pair_clearance_before": nearest_root, "physical_pair_clearance_after": _nan(nearest_action, legal),
        "dominant_member": torch.where(has_move, dominant, -1), "dominant_axis": torch.where(has_move, axis, -1),
        "dominant_sign": sign, "absolute_change_error_forecast": _nan(forecast.change_error, legal[..., None]),
        "measured_cost": _nan(measured_cost, batch["candidate_cost_valid"] & legal),
        "predicted_cost": _nan(predicted_cost, legal & predicted_valid),
        "measured_inward": _nan(measured_inward, measured_inward.isfinite() & legal),
        "predicted_inward": _nan(predicted_inward, predicted_inward.isfinite() & legal),
        "actual_hit": legal & batch["candidate_hit"], "predicted_hit": legal & predicted_hit,
        "measured_best": measured_best, "predicted_best": predicted_best, "useful": useful,
        "regret_of_best_tied_prediction": best_loss - best_cost,
        "best_member_axis_matches": _nan((joint_best & same_member).any((-2, -1)).to(predicted_cost.dtype), sign_available),
        "best_member_axis_sign_matches": _nan((joint_best & same_direction).any((-2, -1)).to(predicted_cost.dtype), sign_available),
        "measured_reachable_low": op_min, "measured_reachable_high": op_max,
        "direction_in_operation_units": direction,
        "measured_directional_support": _nan(measured_projection.masked_fill(~directional_valid, -torch.inf).amax(-1), directional_valid.any(-1)),
        "predicted_directional_support": _nan(predicted_projection.masked_fill(~directional_valid, -torch.inf).amax(-1), directional_valid.any(-1)),
        "guard_lost": batch["guard_loss"] & legal, "guard_worse": batch["guard_worse"] & legal,
        "guard_label_available": batch["candidate_cost_valid"] & legal,
        "observed_continuation_cost": _nan(batch["continuation_cost"], batch["continuation_valid"] & legal),
        "nonfinite_forecast_cells": (
            (~forecast.teacher_next.isfinite() | ~forecast.physical_next.isfinite()) & forecast.next_valid
        ).sum((1, 2, 3)),
    }
    for label in ("physical", "teacher"):
        prefix = "physical" if label == "physical" else "teacher"
        pairs = batch["rectangles"]
        row = np.arange(legal.size(0))[:, None, None]
        indices = _array(pairs)
        available = _array(batch["rectangle_valid"] & legal[torch.arange(legal.size(0), device=legal.device)[:, None, None], pairs].all(-1))
        for kind in ("forecast", "observed"):
            selected = output[f"{prefix}_{kind}_change"][row, indices]
            interaction = selected[:, :, 2] - selected[:, :, 1] - selected[:, :, 0]
            output[f"{label}_{kind}_rectangle"] = np.where(available[..., None], interaction, np.nan)
    output.update({name: _array(value) for name, value in save.items()})
    return output, useful, predicted_cost, predicted_valid


def _modes(model, state, batch, forecast, proposal, best_valid, predicted_cost):
    support = model.support
    modes = proposal.increments
    weights = proposal.row_weight
    if model.recipe.proposal == "action":
        actual = expected = SupportedValues(batch["motion"], state.free[:, None] & batch["motion_valid"][..., None, None])
    else:
        observed_valid = batch["physical_next_valid"] & batch["physical_base_valid"][:, None] & support.label_mask
        actual = support.reduce_error(batch["physical_next"], batch["physical_base"][:, None], observed_valid)
        common = state.valid[:, None] & forecast.next_valid
        expected = support.reduce_error(forecast.physical_next, model.current(state).field[:, None], common)

    def distance(observations):
        error = _huber(modes[:, None] - observations.values[:, :, None])
        relevant = observations.valid[:, :, None] * weights[:, None, None]
        scale = relevant.sum((-2, -1))
        result = (relevant * error).sum((-2, -1)) / scale.clamp_min(1e-12)
        return _nan(result, scale > 0)

    measured = distance(actual)
    predicted = distance(expected)
    merit = predicted + predicted_cost[..., None]
    if model.recipe.horizon:
        compatibility = torch.where(predicted.isfinite(), -predicted / 0.1, -1e9).softmax(-1)
        merit = predicted + (compatibility * proposal.continuation_cost[:, None]).sum(-1, keepdim=True)
    eligible = best_valid[..., None] & merit.isfinite()
    selection = merit.masked_fill(~eligible, torch.inf).argmin(1)
    chosen = torch.where(eligible.any(1), selection, -1)
    report = dict(
        mode_increments=modes, mode_probabilities=proposal.probabilities, no_opportunity=proposal.no_opportunity,
        row_weight=weights, mode_selected_slot=chosen, forecast_mode_distance=predicted, measured_mode_distance=measured,
    )
    if proposal.continuation_cost is not None:
        report["mode_continuation_cost"] = proposal.continuation_cost
    return {name: _array(value) for name, value in report.items()}


def _whole_members(batch):
    order = torch.arange(batch["active"].size(1), device=batch["active"].device).flip(0)
    inverse = order.argsort()
    result = dict(batch)
    for name in ("members", "active", "free"):
        result[name] = batch[name].index_select(1, order)
    result["shares"] = batch["shares"].index_select(2, order)
    result["motion"] = batch["motion"].index_select(2, order)
    result["shuffle_index"] = inverse[batch["shuffle_index"].index_select(1, order)]
    return result, inverse


def variants(configuration, panel):
    selected = ["recorded_inputs"]
    if configuration in ("Direct_Aligned", "Adaptive_Field_Aligned"):
        selected += ["member_shares_reassigned", "member_shares_removed", MEMBER_PERMUTATION]
    if configuration == "Adaptive_Field_Aligned":
        selected += ["proposer_shares_reassigned"]
    if configuration == "Pair_Response_Mass":
        selected += ["without_pair_interaction"]
    if configuration == "Finite_Relocation_Mass":
        selected += ["without_finite_residual"]
    if configuration == "Adaptive_Field_Mass":
        selected += ["neutral_rows_removed", "neutral_targets_zero", "neutral_targets_reassigned"]
        if panel == "visited_diagnostic":
            selected += ["without_error_history", "reassigned_error_history"]
    return tuple(selected)


def _neutral_order(active):
    result = torch.arange(active.size(1), device=active.device).expand_as(active).clone()
    for index, available in enumerate(active):
        positions = available.nonzero().flatten()
        if positions.numel() > 1:
            result[index, positions] = positions.roll(1)
    return result


@torch.inference_mode()
def forecast_batch(model, batch, normalization, variant="recorded_inputs"):
    """Predict an identical bank menu, including matched correspondence controls."""
    source = batch
    intervention = {
        "member_shares_reassigned": "shuffled", "member_shares_removed": "masked",
    }.get(variant, "normal")
    inverse = None
    if variant == MEMBER_PERMUTATION:
        batch, inverse = _whole_members(batch)
    state = model.encode_state(batch, intervention)
    forecast = model.predict(
        state, batch["motion"], batch["next_valid"], interaction=variant != "without_pair_interaction",
        use_finite=variant != "without_finite_residual",
    )
    output, useful, predicted_cost, ranked = _forecast_records(model, state, forecast, batch, normalization)
    if inverse is not None:
        order = _array(inverse.argsort())
        output["dominant_member"] = np.where(
            output["dominant_member"] >= 0, order[output["dominant_member"].clip(min=0)], -1,
        )
        output["motion"] = _array(source["motion"])
        output["member_features"] = _array(source["members"])
        output["active_members"] = _array(source["active"])
    shares = batch["shares"]
    permuted = shares.gather(-1, batch["shuffle_index"][:, None].expand_as(shares))
    available = batch["valid"].any(-1) & batch["mass"][..., -1].gt(0)
    output["different_applied_shares"] = _array(((shares - permuted).abs().gt(1e-8) & available[..., None]).sum((1, 2)))
    output["applied_module_mass"] = _array(batch["mass"][..., 0])

    if model.proposal is not None:
        history = batch["history"]
        neutral = {
            "neutral_rows_removed": "removed", "neutral_targets_zero": "zero", "neutral_targets_reassigned": "shuffled",
        }.get(variant, "normal")
        permutation = None
        if neutral == "shuffled":
            current = model.support.reduce(state.values, state.valid)
            permutation = _neutral_order((batch["neutral_rows"] & current.valid).any(-1))
        if variant == "without_error_history":
            history = torch.zeros_like(history)
        if variant == "reassigned_error_history" and "history_reassigned" in batch:
            history = batch["history_reassigned"]
        context = model.decision_context(state, batch)
        proposer = state
        if variant == "proposer_shares_reassigned":
            proposer = model.encode_state(batch, "shuffled")
            context = model.decision_context(proposer, batch, current=model.current(state))
        proposal = model.propose(
            proposer, batch, context=context, current=model.current(state),
            history=history, neutral=neutral, neutral_permutation=permutation,
        )
        model_ranked = ranked & batch["motion_valid"]
        output.update(_modes(model, state, batch, forecast, proposal, model_ranked, predicted_cost))
        output["proposal_uses_history"] = _array(history)
        output["observed_opportunity"] = _array(useful.any(-1))
        if inverse is not None and model.recipe.proposal == "action":
            output["mode_increments"] = output["mode_increments"][..., _array(inverse), :]
    if model.scale is not None:
        scores = model.score_scale(state, batch, forecast, context=context)
        matched = batch["scale_menu"] & batch["candidate_cost_valid"] & batch["motion_valid"]
        cost = batch["candidate_cost"]
        advantage = _best(cost, matched & ~batch["wider"]) - _best(cost, matched & batch["wider"])
        output.update(
            scale_forecast_advantage=_array(_nan(scores.advantage, scores.valid)), scale_observed_advantage=_array(advantage),
            scale_preference_probability=_array(scores.preference_logits.softmax(-1)),
            guard_probability=_array(_nan(scores.guard_logits.sigmoid(), batch["guards"].any(-1, keepdim=True) & batch["motion_valid"])),
        )
        if "gap_motion" in batch and "gap_valid" in batch:
            gap = model.score_gaps(state, batch, batch["gap_motion"], context=context, proposal=proposal)
            scope = batch["gap_valid"] & batch["gap_cost_valid"]
            output["gap_ranking_logit"] = _array(_nan(gap, scope))
            output["gap_observed_cost"] = _array(_nan(batch["gap_cost"], scope))
        if model.safe is not None:
            reference = batch["continuation_reference"]
            choice = reference.clamp_min(0)
            continuation = batch["continuation_cost"]
            available = batch["continuation_valid"] & reference.ge(0)[:, None] & batch["motion_valid"]
            after = model.score_preparation(scores, choice)
            completion = model.score_completion(
                state, batch, forecast, scores, batch["teacher_next"], batch["teacher_next_valid"],
            )
            output.update(
                preparation_forecast_advantage=_array(_nan(after.advantage, available)),
                preparation_forecast_error=_array(_nan(after.absolute_error, available)),
                preparation_observed_advantage=_array(_nan(continuation.gather(1, choice[:, None]) - continuation, available)),
                completion_probability=_array(_nan(completion.softmax(-1), batch["completion_valid"][..., None] & batch["motion_valid"][..., None])),
                completion_label=_array(torch.where(batch["completion_valid"] & batch["motion_valid"], batch["completion"], -1)),
            )
    return output


def _known_support(batch):
    """Infer candidate site availability from recorded normalized commands and geometry."""
    position_range = batch["members"].new_tensor(MEMBER_RANGE[:2])
    positions = batch["members"][..., :2] * position_range + batch["members"].new_tensor(MEMBER_LOW[:2])
    sites = batch["members"].new_tensor(XY[:32])
    proposed = positions[:, None] + batch["motion"][..., :2] * position_range
    difference = proposed[..., :, None, :] - sites
    occupied = (difference.square().sum(-1) <= DOMAIN["module_radius"] ** 2) & batch["active"][:, None, :, None]
    shape = (*batch["motion_valid"].shape, *batch["valid"].shape[-2:])
    present = torch.ones(shape, device=proposed.device, dtype=torch.bool)
    present[:, :, :32] = ~occupied.any(-2)[..., None]
    hold = ~batch["motion"].ne(0).any((-2, -1))
    present &= ~hold[..., None, None] | batch["valid"][:, None]
    return present & batch["motion_valid"][..., None, None]


class DiagnosticBank:
    """Read the preassigned small panels once per seed, with a shared full measured menu."""

    def __init__(self, bank, seed, device):
        self.provider = prepare_multiregion_data(bank, "Adaptive_Field_Mass", seed, device)
        self.metadata = read_json(bank / "bank.json")
        self.device = device
        self.records = self.metadata["records"]
        panel = self.metadata["panel"]
        self.by_root = {item["root"]: item for item in self.records if item["root"] == item["base"]}
        visits = {
            self.records[index]["root"]: choices
            for index, choices in zip(panel["training"], panel["visited"], strict=True)
        }
        selected = []
        for index in panel["training_diagnostic"]:
            root = self.records[index]["root"]
            candidates = visits.get(root, ())
            if candidates:
                selected.append(min(candidates, key=lambda row: keyed("diagnostic_visit", self.records[row]["base"])))
        self.provider.indices["visited_diagnostic"] = torch.tensor(selected, dtype=torch.long)
        self.normalization = self.provider.normalization

    def _index(self, panel, indices):
        return self.provider.indices[panel][indices].to(self.device)

    def batches(self, panel, size):
        order = torch.arange(self.provider.size(panel))
        for indices in order.split(size):
            if indices.numel() == 0:
                continue
            bank_rows = self._index(panel, indices)
            batch = self.provider.batch(panel, indices, epoch=0, device=self.device)
            legal = self.provider.tables["inputs"]["fixed"][bank_rows] | ~batch["fixed_total"][:, None]
            batch["motion_valid"] &= legal
            batch["next_valid"] = _known_support(batch)
            if "gap_valid" in batch:
                gap = self.provider.tables["inputs"]["gap_index"][bank_rows]
                row = torch.arange(bank_rows.size(0), device=self.device)[:, None]
                batch["gap_motion"] = batch["motion"][row, gap]
                batch["gap_valid"] = batch["gap_valid"] & batch["motion_valid"][row, gap]
            yield indices, bank_rows, batch

    def panel_receipt(self, panel):
        indices = self.provider.indices[panel].tolist()
        inputs = self.provider.tables["inputs"]
        phase = _array(inputs["phase"][indices] % inputs["request_count"][indices])
        result = []
        for index, request_index in zip(indices, phase, strict=True):
            row = self.records[index]
            requests = self.by_root[row["root"]]["requests"]
            result.append(dict(
                bank_index=index, root_id=row["root"], base_id=row["base"],
                request_id=requests[int(request_index)], previous_id=row["previous"],
                action_ids=[f"hold:{row['base']}", *row["actions"]],
            ))
        return result

    @torch.inference_mode()
    def histories(self, model, batch_size):
        provider = self.provider
        indices = provider.indices["visited_diagnostic"]
        histories, depths = provider.replay_history(model, indices.tolist(), batch_size=batch_size)
        rows = indices.to(self.device)
        history = histories[rows]
        inputs = provider.tables["inputs"]
        parents = inputs["previous"][rows]
        motion = inputs["members"][rows, :, :model.axes] - inputs["members"][parents, :, :model.axes]
        maximum = motion.abs().amax((-2, -1))
        scales = torch.bucketize(maximum, maximum.new_tensor([0.03, 0.06, 0.12]))
        bins = torch.stack((depths[rows], scales), -1)
        permutation = torch.arange(len(history), device=history.device)
        for stratum in bins.unique(dim=0):
            comparable = (bins == stratum).all(-1).nonzero().flatten()
            if len(comparable) > 1:
                permutation[comparable] = comparable.roll(1)
        return history, history[permutation], _array(permutation)


def _training_health(run, epoch):
    """Prove the exact completed prefix from saved trainer rows, with no extra updates."""
    if not epoch:
        return dict(epochs=0, initialized=True)
    definitions = read_json(run / DEFINITION_PATH)
    terms = definitions["total_accumulation_order"]
    path = run / "metrics/history.csv"
    with path.open(newline="") as stream:
        history = [row for row in csv.DictReader(stream) if int(row["epoch"]) <= epoch]
    expected = list(range(1, epoch + 1))
    observed = [int(row["epoch"]) for row in history]
    if observed != expected:
        raise ValueError(f"Recorded epoch prefix differs from the requested raw checkpoint in {path}")
    gradients = np.array([float(row["gradient_norm"]) for row in history if row["gradient_norm"]])
    loss = {term: [float(row[term]) for row in history if row[term]] for term in terms}
    counts = {term: [int(row[f"{term}_eligible"]) for row in history] for term in terms}
    finite = np.isfinite(gradients).all() and all(np.isfinite(values).all() for values in loss.values())
    checkpoint_review = run / f"evaluations/epoch_{epoch}.json"
    review = read_json(checkpoint_review) if checkpoint_review.is_file() else {}
    return dict(
        epochs=epoch, finite=bool(finite), zero_gradient_epochs=int((gradients == 0).sum()),
        gradient_epochs=len(gradients), first_gradient=None if not len(gradients) else gradients[0],
        last_gradient=None if not len(gradients) else gradients[-1],
        cumulative_updates=sum(int(row["optimizer_updates"]) for row in history),
        last_gradient_by_module=review.get("gradient_rms_by_parameter_group"),
        terms={
            name: dict(
                observed_epochs=len(loss[name]), eligible_base_visits=sum(counts[name]),
                last_eligible_bases=counts[name][-1], first_loss=loss[name][0] if loss[name] else None,
                last_loss=loss[name][-1] if loss[name] else None,
            )
            for name in terms
        },
    )


def _save_arrays(path, arrays):
    with path.with_suffix(".npz.part").open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    path.with_suffix(".npz.part").replace(path)


def _summary(arrays):
    physical = arrays["physical_forecast_level"] - arrays["physical_observed_level"]
    delta = arrays["physical_forecast_change"] - arrays["physical_observed_change"]
    sign = arrays["physical_sign"]
    candidate = arrays["legal"]
    scopes = {
        "forecast_level": physical, "forecast_change": delta, "sign_match": sign,
    }
    summaries = {}
    for label, values in scopes.items():
        measures = []
        for index, name in enumerate(NAMES):
            samples = values[..., index]
            valid = samples[np.isfinite(samples)]
            measures.append(dict(
                operation=name, count=len(valid),
                mean=None if not len(valid) else float(valid.mean()),
                mae=None if not len(valid) else float(np.abs(valid).mean()),
                p95_abs=None if not len(valid) else float(np.quantile(np.abs(valid), .95)),
            ))
        summaries[label] = measures
    output = dict(
        bases=int(candidate.shape[0]), legal_slots=int(candidate.sum()),
        nonfinite_forecast_cells=int(arrays["nonfinite_forecast_cells"].sum()),
        sources_with_actual_hit=int(arrays["actual_hit"].any(-1).sum()), metrics=summaries,
    )
    if "mode_selected_slot" in arrays:
        modes = arrays["mode_selected_slot"]
        matched_mode = np.take_along_axis(arrays["useful"], modes.clip(min=0), axis=1) & (modes >= 0)
        covered = matched_mode.any(-1)
        unique = [len(set(row[row >= 0])) for row in modes]
        output.update(
            bases_with_observed_opportunity=int(arrays["observed_opportunity"].sum()),
            bases_with_covered_mode=int(covered.sum()), mean_distinct_selected_slots=float(np.mean(unique)),
        )
    return output


def _correspondence_difference(baseline, intervention, scales):
    changes = np.abs(baseline["physical_forecast_change"] - intervention["physical_forecast_change"])
    standardized = changes / scales
    eligible = np.isfinite(changes)
    functionals = changes[eligible]
    return dict(
        matching_action_slots=bool(np.array_equal(baseline["legal"], intervention["legal"])),
        matching_executed_motion=bool(np.array_equal(baseline["motion"], intervention["motion"])),
        matching_access_strengths=bool(np.array_equal(baseline["applied_module_mass"], intervention["applied_module_mass"])),
        pairs_with_physical_forecast_change=int(eligible.sum()),
        max_absolute_change_difference=None if not functionals.size else float(functionals.max()),
        max_standardized_change_difference=None if not functionals.size else float(standardized[eligible].max()),
        bases_with_changed_best_set=int(np.any(baseline["predicted_best"] != intervention["predicted_best"], axis=-1).sum()),
    )


def run_diagnostics(*, bank, runs_root, output, configurations, seeds, epochs, panels, device, batch_size=16):
    """Evaluate available raw snapshots on the same recorded panels, saving numerical receipts."""
    started = perf_counter()
    bank, runs_root, output = (Path(path).resolve() for path in (bank, runs_root, output))
    output.mkdir(parents=True, exist_ok=True)
    device = torch.device(device)
    results = []
    receipt = dict(
        bank=str(bank), raw_epochs=list(epochs), configurations=list(configurations), seeds=list(seeds),
        panels=list(panels), device=str(device), batch_size=batch_size,
        operation_order=NAMES, operation_units=UNITS, channels=CHANNELS,
        field_support_order=("public", "inlet", "outlet", "section"),
        field_error_units="training channel scales; multiply by normalization field scales for physical units",
        operation_error_units="physical; divide by normalization level scales for training IQR units",
        transport_order=("lower", "upper"), transport_terms=("velocity", "temperature", "finite_product"),
        mode_slot_rule="Finite prediction matched to logged legal alternatives in standardized units. No new solved proposals.",
        history="Full recorded predecessor prefixes with squared HONF prediction errors on common rows. "
                "Reassignment stays within the same prefix depth and normalized last-motion size bands.",
        evidence="Previously measured FIT and internal motions only. No additional reader or independent solver calls.",
    )
    for seed in seeds:
        schedule = []
        for configuration, epoch in product(configurations, epochs):
            run = runs_root / configuration / f"seed_{seed}"
            checkpoint = run / "checkpoints" / ("initial.pt" if epoch == 0 else f"epoch_{epoch}.pt")
            if checkpoint.is_file():
                schedule.append((configuration, epoch, run, checkpoint))
            else:
                results.append(dict(configuration=configuration, seed=seed, epoch=epoch, status="missing_checkpoint",
                                    checkpoint=str(checkpoint)))
        if not schedule:
            continue
        data = DiagnosticBank(bank, seed, device)
        receipt["normalization"] = data.normalization
        for configuration, epoch, run, checkpoint in schedule:
            plan = read_json(run / CONFIG_PATH)
            if Path(plan["bank"]).resolve() != bank:
                raise ValueError(f"Checkpoint belongs to a different training bank: {checkpoint}")
            model = load_multiregion_model(checkpoint, device, expected_epoch=epoch)
            if model.configuration != configuration or model.seed != seed or model.normalization != data.normalization:
                raise ValueError(f"Checkpoint recipe, seed or normalization differs at {checkpoint}")
            destination = output / configuration / f"seed_{seed}" / f"epoch_{epoch}"
            destination.mkdir(parents=True, exist_ok=True)
            model_receipt = dict(
                configuration=configuration, seed=seed, epoch=epoch, checkpoint=str(checkpoint),
                technical=bool(plan.get("technical")),
                trainable_parameters=sum(weight.numel() for weight in model.parameters() if weight.requires_grad),
                health=_training_health(run, epoch), panels={},
            )
            for panel in panels:
                membership = data.panel_receipt(panel)
                if not membership:
                    model_receipt["panels"][panel] = dict(status="empty_panel")
                    continue
                panel_dir = destination / panel
                panel_dir.mkdir(parents=True, exist_ok=True)
                if panel == "visited_diagnostic" and model.recipe.adaptive:
                    history, reassigned, order = data.histories(model, batch_size)
                    for row, partner in zip(membership, order, strict=True):
                        row["error_history_reassignment_from"] = membership[int(partner)]["base_id"]
                else:
                    history = reassigned = None
                save_json(panel_dir / "membership.json", membership)
                comparisons = {}
                baseline = None
                for variant in variants(configuration, panel):
                    chunks = []
                    for indices, _, batch in data.batches(panel, batch_size):
                        if history is not None:
                            batch["history"] = history[indices.to(device)]
                            batch["history_reassigned"] = reassigned[indices.to(device)]
                        chunks.append(forecast_batch(model, batch, data.normalization, variant))
                    arrays = {name: np.concatenate([row[name] for row in chunks]) for name in chunks[0]}
                    arrays["root_id"] = np.asarray([row["root_id"] for row in membership])
                    arrays["base_id"] = np.asarray([row["base_id"] for row in membership])
                    arrays["request_id"] = np.asarray([row["request_id"] for row in membership])
                    slots = arrays["legal"].shape[1]
                    arrays["action_id"] = np.asarray([
                        row["action_ids"] + [""] * (slots - len(row["action_ids"])) for row in membership
                    ])
                    _save_arrays(panel_dir / f"{variant}.npz", arrays)
                    comparison = _summary(arrays)
                    if baseline is None:
                        baseline = arrays
                    else:
                        comparison["paired_change"] = _correspondence_difference(
                            baseline, arrays, np.asarray(data.normalization["level"]),
                        )
                    comparisons[variant] = comparison
                model_receipt["panels"][panel] = comparisons
            save_json(destination / "receipt.json", model_receipt)
            results.append(dict(configuration=configuration, seed=seed, epoch=epoch, status="measured",
                                receipt=str(destination / "receipt.json")))
            del model
        del data
    receipt["results"] = results
    receipt["elapsed_seconds"] = perf_counter() - started
    save_json(output / "diagnostics.json", receipt)
    return receipt
