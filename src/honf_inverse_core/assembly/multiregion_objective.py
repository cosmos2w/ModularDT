"""Masked Round 7 losses, reduced to independent per-base contributions."""

import torch
from torch.nn import functional as F

from .multiregion_decisions import request_cost
from .multiregion_network import CONFIGURATIONS
from .multiregion_support import SupportedValues, update_history
from .response_objective import _huber


def active_terms(configuration):
    """Return the canonical positive loss weights in recorded accumulation order."""
    recipe = CONFIGURATIONS[configuration]
    if recipe.stage == "proposal":
        terms = (
            ("cover", 1.0), ("feasible", 0.5), ("no_opportunity", 0.5), ("request", 0.25),
            ("allocation_choice", 0.5), ("allocation_regret", 0.5),
        )
        return terms + (("continuation_value", 0.5),) if recipe.horizon else terms
    if recipe.stage == "scale":
        return (
            ("scale_advantage", 1.0), ("scale_preference", 0.5), ("guard_risk", 0.5),
            ("scale_regret", 0.25), ("gap_ranking", 0.5),
        )
    if recipe.stage == "safe":
        return (("preparation", 1.0), ("preparation_error", 0.25), ("completion", 1.0))
    terms = [("teacher_field", 1.0)]
    if recipe.bias == "native":
        if recipe.stage == "response":
            terms.append(("level_bias", 1.0))
        terms.extend((("change_bias", 1.0), ("physical_field", 1.0)))
    elif recipe.bias == "reduced":
        terms.extend((("operation_level_bias", 1.0), ("operation_change_bias", 1.0)))
    terms.extend((("operations", 0.5), ("ranking", 0.25), ("scale_error", 0.25)))
    if recipe.pair:
        terms.append(("mixed_change", 0.5))
    return tuple(terms)


def _mean(loss, valid, dim):
    count = valid.sum(dim)
    total = torch.where(valid, loss, 0.0).sum(dim)
    return total / count.clamp_min(1), count.gt(0)


def _action_mean(loss, valid):
    return _mean(*_mean(loss, valid, -1), -1)


def _sources(*items):
    return _mean(torch.stack([item[0] for item in items], -1), torch.stack([item[1] for item in items], -1), -1)


def _best(values, valid):
    best = values.masked_fill(~valid, torch.inf).amin(-1)
    return torch.where(valid.any(-1), best, 0.0)


def _probabilities(logits, valid):
    return logits.masked_fill(~valid, -1e9).softmax(-1) * valid


def _balanced_distribution(cost, eligible, family, base, tie, temperature):
    best = _best(cost, eligible)
    regret = torch.where(eligible, cost - best[:, None], 0.0)
    gain = (base[:, None] - cost).clamp_min(0) + tie[:, None].clamp_min(1e-6)
    weight = torch.where(eligible, (-regret / temperature).exp() * gain, 0.0)
    membership = F.one_hot(family, num_classes=cost.size(1)).to(cost.dtype)
    by_family = weight[:, None] @ membership
    normalizer = (by_family @ membership.transpose(1, 2)).squeeze(1)
    balanced = weight / normalizer.clamp_min(1e-12)
    return balanced / balanced.sum(-1, keepdim=True).clamp_min(1e-12)


def _scale_target(measured, hit, margin, local, wider, tie):
    """Keep zero shortfall for regression. Classify exact feasibility before inward margin."""
    low, high = _best(measured, local), _best(measured, wider)
    improvement = low - high
    preference = improvement.gt(tie).long() + improvement.ge(-tie).long()
    local_hit, wide_hit = local & hit, wider & hit
    local_ok, wide_ok = local_hit.any(-1), wide_hit.any(-1)
    headroom = _best(-margin, local_hit) - _best(-margin, wide_hit)
    within_band = headroom.gt(tie).long() + headroom.ge(-tie).long()
    on_boundary = 1 + wide_ok.long() - local_ok.long()
    resolved = torch.where(local_ok & wide_ok, within_band, on_boundary)
    return improvement, torch.where(low.eq(0) & high.eq(0), resolved, preference)


def _paired_ranking(prediction, target, valid, tie, temperature):
    truth = target[:, None] - target[:, :, None]
    scored = prediction[:, None] - prediction[:, :, None]
    pair = valid[:, None] & valid[:, :, None] & truth.abs().gt(tie[:, None, None])
    distinct = torch.ones_like(truth[0], dtype=torch.bool).triu(diagonal=1)
    return _mean(F.softplus(-truth.sign() * scored / temperature).flatten(1), (pair & distinct).flatten(1), -1)


def _proposal_distances(intent, alternatives, valid, weights, *, occlusion_cost=None):
    """Group-normalized mode-to-action distances in field or normalized command coordinates."""
    loss = _huber(intent[:, None] - alternatives[:, :, None])
    observed = valid[:, :, None]
    weight = weights[:, None, None]
    mass = (weight * observed).sum((-2, -1))
    total = torch.where(observed, loss, 0.0)
    if occlusion_cost is not None:
        total = torch.where(observed, loss, occlusion_cost[:, None, None])
        mass = weight.sum((-2, -1))
    mass = mass.clamp_min(1e-12)
    return (total * weight).sum((-2, -1)) / mass


class MultiregionObjective:
    """Compute ordered losses without treating unobserved physical labels as zeros."""

    def __init__(self, support, configuration, *, temperature=0.1, mode_temperature=0.1):
        self.support = support
        self.recipe = CONFIGURATIONS[configuration]
        self.terms = active_terms(configuration)
        self.temperature = temperature
        self.mode_temperature = mode_temperature

    def __call__(self, model, batch):
        state = model.encode_state(batch)
        forecast = model.predict(state, batch["motion"], batch.get("next_valid"))
        if self.recipe.stage in ("response", "finite"):
            losses = self.response_losses(model, state, forecast, batch)
        else:
            context = model.decision_context(state, batch)
            if self.recipe.stage == "proposal":
                losses = self.proposal_losses(model, state, forecast, context, batch)
            else:
                scale = model.score_scale(state, batch, forecast, context=context)
                if self.recipe.stage == "scale":
                    losses = self.scale_losses(model, state, scale, context, batch)
                else:
                    losses = self.safe_losses(model, state, forecast, scale, batch)
        return {name: losses[name] for name, _ in self.terms}

    def _field_loss(self, error, valid):
        measure = self.support.field_reduction
        count = measure @ valid.to(error.dtype)
        loss = measure @ torch.where(valid, _huber(error), 0.0)
        value = loss / count.clamp_min(1e-12)
        field, field_valid = _mean(value, count.gt(0), -2)
        if error.ndim == 4:
            return _action_mean(field, field_valid)
        return _mean(field, field_valid, -1)

    def response_losses(self, model, state, forecast, batch):
        labels = self.support.label_mask
        teacher = batch["teacher_next"]
        teacher_base_valid = state.valid & labels
        teacher_valid = batch["teacher_next_valid"] & forecast.next_valid & labels & batch["motion_valid"][..., None, None]
        teacher_delta = teacher - state.values[:, None]
        teacher_error = torch.where(
            teacher_base_valid[:, None], forecast.teacher_change - teacher_delta, forecast.teacher_next - teacher,
        )
        losses = {"teacher_field": self._field_loss(teacher_error, teacher_valid)}
        teacher_base = self.support.operations(state.values, teacher_base_valid)
        teacher_next = self.support.operations(teacher, teacher_valid)
        teacher_prediction = forecast.teacher_operations
        operations_train = batch.get("operations_train", torch.ones_like(teacher_base.valid))
        teacher_mask = teacher_next.valid & operations_train[:, None] & teacher_prediction.valid
        teacher_change_mask = teacher_mask & teacher_base.valid[:, None]
        teacher_change_error = (
            teacher_prediction.values - forecast.teacher_base_operations.values[:, None]
            - teacher_next.values + teacher_base.values[:, None]
        )
        teacher_ops = _sources(
            _action_mean(_huber(teacher_prediction.values - teacher_next.values), teacher_mask),
            _action_mean(_huber(teacher_change_error), teacher_change_mask),
        )

        request = batch
        if self.recipe.bias == "none":
            losses["operations"] = teacher_ops
            truth, truth_valid = request_cost(teacher_next, request, batch["distance"], planning=False)
            predicted, predicted_valid = request_cost(teacher_prediction, request, batch["distance"], planning=False)
            losses["ranking"] = _paired_ranking(
                predicted, truth, truth_valid & predicted_valid & batch["motion_valid"]
                & (~batch["terms"] | operations_train).all(-1, keepdim=True), batch["tie"], self.temperature,
            )
            losses["scale_error"] = _action_mean(
                _huber(forecast.change_error - teacher_change_error.detach().abs()), teacher_change_mask,
            )
            return losses

        physical_base_field = batch["physical_base"]
        physical_base_valid = batch["physical_base_valid"] & labels
        physical_field = batch["physical_next"]
        physical_valid = batch["physical_next_valid"] & forecast.next_valid & labels & batch["motion_valid"][..., None, None]
        physical_delta = physical_field - physical_base_field[:, None]
        if self.recipe.bias == "native":
            bias_base = state.values - physical_base_field
            bias_base_valid = teacher_base_valid & physical_base_valid
            bias_change = teacher_delta - physical_delta
            bias_valid = teacher_valid & physical_valid & bias_base_valid[:, None]
            if self.recipe.stage == "response":
                losses["level_bias"] = self._field_loss(forecast.level_bias - bias_base, bias_base_valid)
            losses["change_bias"] = self._field_loss(forecast.change_bias - bias_change, bias_valid)
            physical_error = torch.where(
                physical_base_valid[:, None] & state.valid[:, None],
                forecast.physical_change - physical_delta, forecast.physical_next - physical_field,
            )
            losses["physical_field"] = self._field_loss(physical_error, physical_valid)

        physical_base = self.support.operations(physical_base_field, physical_base_valid)
        physical_next = self.support.operations(physical_field, physical_valid)
        physical_prediction = forecast.physical_operations
        physical_mask = physical_next.valid & operations_train[:, None] & physical_prediction.valid
        physical_change_mask = physical_mask & physical_base.valid[:, None] & forecast.physical_base_operations.valid[:, None]
        physical_change_error = (
            physical_prediction.values - forecast.physical_base_operations.values[:, None]
            - physical_next.values + physical_base.values[:, None]
        )
        if self.recipe.bias == "reduced":
            level_bias = teacher_base.values - physical_base.values
            change_bias = teacher_change_error - physical_change_error
            losses["operation_level_bias"] = _mean(
                _huber(state.reduced_offset - level_bias), teacher_base.valid & physical_base.valid & operations_train, -1,
            )
            losses["operation_change_bias"] = _action_mean(
                _huber(change_bias), teacher_change_mask & physical_change_mask,
            )
        physical_ops = _sources(
            _action_mean(_huber(physical_prediction.values - physical_next.values), physical_mask),
            _action_mean(_huber(physical_change_error), physical_change_mask),
        )
        losses["operations"] = _sources(teacher_ops, physical_ops)
        target_allowed = (~batch["terms"][:, None] | physical_mask).all(-1)
        predicted, predicted_valid = request_cost(physical_prediction, request, batch["distance"], planning=False)
        losses["ranking"] = _paired_ranking(
            predicted, batch["candidate_cost"], target_allowed & batch["candidate_cost_valid"] & predicted_valid,
            batch["tie"], self.temperature,
        )
        losses["scale_error"] = _action_mean(
            _huber(forecast.change_error - physical_change_error.detach().abs()), physical_change_mask,
        )
        if self.recipe.pair:
            losses["mixed_change"] = self.rectangles(forecast, physical_delta, physical_valid, physical_base_valid, batch)
        return losses

    def rectangles(self, forecast, physical_delta, physical_valid, physical_base_valid, batch):
        indices = batch["rectangles"]
        rows = torch.arange(indices.size(0), device=indices.device)[:, None, None]
        common = physical_valid[rows, indices].all(2) & physical_base_valid[:, None] & batch["rectangle_valid"][..., None, None]
        residual = forecast.physical_change - physical_delta
        first, second, joint = residual[rows, indices].unbind(2)
        return self._field_loss(joint - first - second, common)

    def _useful_targets(self, batch, horizon):
        current = batch["current_cost"]
        if horizon:
            valid = batch["continuation_valid"] & batch["candidate_cost_valid"] & batch["motion_valid"]
            cost = batch["continuation_cost"]
        else:
            valid = batch["candidate_cost_valid"] & batch["motion_valid"]
            cost = batch["candidate_cost"]
        eligible = batch["current_cost_valid"] & valid.any(-1)
        improvement = cost.lt(current[:, None] - batch["tie"][:, None]) | batch["candidate_hit"]
        guard_worse = batch.get("guard_worse", batch["guard_loss"]) | batch["guard_loss"]
        moved = batch["motion"].ne(0).any((-2, -1))
        useful = valid & eligible[:, None] & ~guard_worse & improvement & moved
        return current, cost, valid, eligible, useful

    def proposal_losses(self, model, state, forecast, context, batch):
        history = batch["history"]
        if self.recipe.adaptive and "previous" in batch:
            # Keep the single-transition calculation for fits that saved that rule.
            # New fits receive the precomputed recorded prefix in batch["history"].
            with torch.no_grad():
                before = model.encode_state(batch["previous"])
                executed = batch["members"][..., :model.axes] - batch["previous"]["members"][..., :model.axes]
                prediction = model.predict(before, executed[:, None], state.valid[:, None])
                valid = before.valid & state.valid & self.support.label_mask
                error = self.support.reduce_error(state.values, prediction.teacher_next[:, 0], valid)
                history = update_history(history, error.values, error.valid & batch["visited"][:, None, None])
        proposal = model.propose(state, batch, context=context, history=history)
        current, cost, measured_valid, eligible, useful = self._useful_targets(batch, self.recipe.horizon)
        if self.recipe.proposal == "action":
            # Both the set loss and the frozen-model allocation use normalized command coordinates.
            measured_change = predicted_change = batch["motion"]
            measured_mask = predicted_mask = state.free[:, None] & batch["motion_valid"][..., None, None]
            modes = model.predict(state, proposal.increments)
            proposed_operations = modes.physical_operations
            weight = proposal.row_weight / proposal.row_weight.sum((-2, -1), keepdim=True).clamp_min(1)
        else:
            common = batch["physical_next_valid"] & batch["physical_base_valid"][:, None] & self.support.label_mask
            base = batch["physical_base"][:, None]
            actual = self.support.reduce_error(batch["physical_next"], base, common)
            expected_base = model.current(state).field[:, None]
            forecast_common = forecast.next_valid & state.valid[:, None]
            predicted = self.support.reduce_error(forecast.physical_next, expected_base, forecast_common)
            measured_change, measured_mask = actual.values, actual.valid
            predicted_change, predicted_mask = predicted.values, predicted.valid
            weight = proposal.row_weight
            change = torch.einsum("bkhc,ohc->bko", proposal.increments, self.support.operation_rows)
            proposed_operations = SupportedValues(
                context.current.values[:, None] + change,
                context.current.valid[:, None].expand(-1, self.recipe.modes, -1),
            )
        measured_rows = (measured_mask & weight[:, None].gt(0)).any((-2, -1))
        useful = useful & measured_rows
        measured_valid = measured_valid & measured_rows
        eligible = eligible & measured_valid.any(-1)
        has_useful = useful.any(-1)
        distribution = _balanced_distribution(cost, useful, batch["family"], current, batch["tie"], self.temperature)
        occlusion = None if self.recipe.proposal == "action" else batch.get("occlusion_cost")
        distance = _proposal_distances(proposal.increments, measured_change, measured_mask, weight,
                                       occlusion_cost=occlusion)
        mode_log_prob = proposal.logits.log_softmax(-1)
        coverage = -torch.logsumexp(mode_log_prob[:, None] - distance / self.mode_temperature, -1)
        nearest = distance.masked_fill(~useful[..., None], torch.inf).amin(1)
        nearest = torch.where(has_useful[:, None], nearest, 0.0)
        proposed_cost, cost_valid = request_cost(proposed_operations, batch)
        # The intended field is the first move even when usefulness is selected by continuation.
        best_first = _best(batch["candidate_cost"], useful)
        remaining = _huber((proposed_cost - best_first[:, None]).relu())
        losses = {
            "cover": ((distribution * coverage).sum(-1), has_useful),
            "feasible": ((proposal.probabilities * nearest).sum(-1), has_useful),
            "no_opportunity": (
                F.binary_cross_entropy_with_logits(proposal.no_opportunity_logit, (~has_useful).to(cost.dtype), reduction="none"),
                eligible,
            ),
            "request": ((proposal.probabilities * torch.where(cost_valid, remaining, 0.0)).sum(-1), has_useful & cost_valid.any(-1)),
        }

        predicted_distance = _proposal_distances(proposal.increments, predicted_change, predicted_mask, weight,
                                                 occlusion_cost=occlusion)
        predicted_merit, prediction_valid = request_cost(forecast.physical_operations, batch, batch["distance"])
        choice_valid = measured_valid & prediction_valid
        matching = -predicted_distance / self.mode_temperature + mode_log_prob[:, None]
        if self.recipe.horizon:
            values = proposal.continuation_cost
            weights = matching.softmax(-1)
            predicted_merit = (weights * values[:, None]).sum(-1)
            horizon_error = _huber(values[:, None] - cost[..., None])
            losses["continuation_value"] = _mean((horizon_error * weights).sum(-1), choice_valid, -1)
        logits = torch.logsumexp(matching, -1) - predicted_merit / self.temperature
        probabilities = _probabilities(logits, choice_valid)
        available = choice_valid.sum(-1) > 1
        targets = distribution * choice_valid
        targets = targets / targets.sum(-1, keepdim=True).clamp_min(1e-12)
        log_prob = logits.masked_fill(~choice_valid, -1e9).log_softmax(-1)
        losses["allocation_choice"] = (-(targets * log_prob).sum(-1), available & targets.sum(-1).gt(0))
        best = _best(cost, choice_valid)
        regret = torch.where(choice_valid, cost - best[:, None], 0.0)
        losses["allocation_regret"] = ((probabilities * regret).sum(-1), available)
        return losses

    def scale_losses(self, model, state, scale, context, batch):
        measured = batch["candidate_cost"]
        valid = batch["motion_valid"] & batch["candidate_cost_valid"] & batch["scale_menu"]
        local, wider = valid & ~batch["wider"], valid & batch["wider"]
        complete = (~batch["scale_menu"] | valid).all(-1)
        matched = local.any(-1) & wider.any(-1) & scale.valid & complete
        levels = self.support.operations(batch["physical_next"], batch["physical_next_valid"]).values
        lower, upper = batch["bounds"].unbind(-1)
        margin = torch.minimum(levels - lower[:, None], upper[:, None] - levels)
        margin = margin.masked_fill(~batch["terms"][:, None], torch.inf).amin(-1)
        improvement, preference = _scale_target(measured, batch["candidate_hit"], margin, local, wider, batch["tie"])
        class_prob = scale.preference_logits.softmax(-1)
        probability_wide = class_prob[:, 2] + class_prob[:, 1] / 2
        guard_valid = wider & batch["guards"].any(-1, keepdim=True)
        guard_loss = F.binary_cross_entropy_with_logits(
            scale.guard_logits, batch["guard_loss"].to(measured.dtype), reduction="none",
        )
        gap_logits = model.score_gaps(state, batch, batch["gap_motion"], context=context)
        gap_valid = batch["gap_valid"] & batch["gap_cost_valid"]
        gap_merit = batch["gap_cost"]
        targets = _probabilities(-gap_merit / self.temperature, gap_valid)
        gap_log_prob = gap_logits.masked_fill(~gap_valid, -1e9).log_softmax(-1)
        return {
            "scale_advantage": (_huber(scale.advantage - improvement), matched),
            "scale_preference": (F.cross_entropy(scale.preference_logits, preference, reduction="none"), matched),
            "guard_risk": _mean(guard_loss, guard_valid, -1),
            "scale_regret": (probability_wide * (-improvement).relu() + (1 - probability_wide) * improvement.relu(), matched),
            "gap_ranking": (-(targets * gap_log_prob).sum(-1), gap_valid.sum(-1) > 1),
        }

    @staticmethod
    def safe_losses(model, state, forecast, scale, batch):
        cost = batch["continuation_cost"]
        reference = batch["continuation_reference"]
        index = reference.clamp_min(0)
        prospective = model.score_preparation(scale, index)
        valid = batch["continuation_valid"] & batch["motion_valid"]
        reference_valid = valid.gather(1, index[:, None]) & reference.ge(0)[:, None]
        reference_cost = cost.gather(1, index[:, None])
        advantage = reference_cost - cost
        error = prospective.advantage - advantage
        target_valid = valid & reference_valid & batch["remaining_reads"].ge(2)[:, None]
        completion = model.score_completion(
            state, batch, forecast, scale, batch["teacher_next"], batch["teacher_next_valid"],
        )
        completion_loss = F.cross_entropy(completion.transpose(1, 2), batch["completion"], reduction="none")
        available = batch["completion_valid"] & batch["motion_valid"] & batch["teacher_next_valid"].flatten(2).any(-1)
        available &= batch["current_cost_valid"][:, None]
        return {
            "preparation": _mean(_huber(error), target_valid, -1),
            "preparation_error": _mean(_huber(prospective.absolute_error - error.detach().abs()), target_valid, -1),
            "completion": _mean(completion_loss, available, -1),
        }
