"""Request-conditioned field or action proposals and finite-motion decisions."""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from .multiregion_support import SupportedValues, analytic_lift


@dataclass(frozen=True)
class DecisionContext:
    features: torch.Tensor
    direction: torch.Tensor
    relevance: torch.Tensor
    current: SupportedValues


@dataclass(frozen=True)
class Proposal:
    increments: torch.Tensor
    logits: torch.Tensor
    no_opportunity_logit: torch.Tensor
    row_weight: torch.Tensor
    continuation_cost: torch.Tensor | None

    @property
    def probabilities(self):
        return self.logits.softmax(-1)

    @property
    def no_opportunity(self):
        return self.no_opportunity_logit.sigmoid()


@dataclass(frozen=True)
class ScaleScores:
    advantage: torch.Tensor
    preference_logits: torch.Tensor
    guard_logits: torch.Tensor
    features: torch.Tensor
    valid: torch.Tensor


@dataclass(frozen=True)
class PreparationScores:
    advantage: torch.Tensor
    absolute_error: torch.Tensor


def _mlp(inputs, width, outputs):
    return nn.Sequential(nn.Linear(inputs, width), nn.SiLU(), nn.Linear(width, outputs))


def motion_features(motion, free, spatial_dim):
    """RMS and maximum edits by coordinate and the fraction of edited members."""
    eligible = free[:, None]
    normalized = torch.where(eligible, motion, 0.0)
    count = eligible.sum(-2).clamp_min(1).sqrt()
    rms = torch.linalg.vector_norm(normalized, dim=-2) / count
    maximum = normalized.abs().amax(-2)
    active = eligible.any(-1)
    changed = normalized.ne(0).any(-1).sum(-1, keepdim=True)
    count_members = active.sum(-1, keepdim=True).clamp_min(1)
    position_rms = torch.linalg.vector_norm(normalized[..., :spatial_dim].flatten(-2), dim=-1)
    position_rms = position_rms / eligible[..., :spatial_dim].sum((-2, -1)).clamp_min(1).sqrt()
    return torch.cat((rms, maximum, changed / count_members, position_rms[..., None]), -1)


def _expand_request(values, forecast):
    return values.reshape(values.size(0), *((1,) * (forecast.ndim - 2)), values.size(-1))


def request_cost(operations, request, distance=None, *, planning=True):
    """Worst violation in operation-scale units and availability of the complete request."""
    values, valid = operations.values, operations.valid
    terms = _expand_request(request["terms"], values)
    lower, upper = (_expand_request(bound, values) for bound in request["bounds"].unbind(-1))
    if planning:
        inset = _expand_request(request["inset"], values)
        lower, upper = lower + inset, upper - inset
    violation = (lower - values).relu() + (values - upper).relu()
    merit = torch.where(terms & valid, violation, 0.0).amax(-1)
    if distance is not None:
        floor = request["distance_floor"]
        floor = floor.reshape(floor.size(0), *((1,) * (distance.ndim - 1)))
        deficit = torch.where(floor > 0, (floor - distance).relu() / floor.clamp_min(1e-8), 0.0)
        merit = torch.maximum(merit, deficit)
    return merit, (~terms | valid).all(-1)


def proposal_normal_equations(jacobian, increments, weights, *, movement_penalty=0.01, movement_metric=None):
    """Form weighted shared movement curvature and per-mode signed right-hand sides."""
    response = jacobian.flatten(-4, -3).flatten(-2)
    weight = weights.flatten(-2)
    weighted = response * weight[..., None]
    transposed = weighted.transpose(-2, -1)
    metric = movement_metric
    if metric is None:
        metric = torch.eye(response.size(-1), dtype=response.dtype, device=response.device)
    curvature = transposed @ response + movement_penalty * metric
    right_hand_side = increments.flatten(-2) @ weighted
    return curvature, right_hand_side


def estimate_missing_cost(changes, valid, *, weights=None):
    """Mean squared standardized change on measured FIT rows for occlusion charges."""
    if weights is None:
        weights = changes.new_ones(changes.size(0))
    weight = weights[:, None, None] * valid
    return (weight * torch.where(valid, changes, 0.0).square()).sum(0) / weight.sum(0).clamp_min(1e-12)


class ProposalHead(nn.Module):
    def __init__(self, width, outputs, axes, modes, proposal, horizon=False):
        super().__init__()
        self.request = _mlp(width + 11, width, width)
        self.context = _mlp(2 * width + 4, width, width)
        features = 6 * outputs if proposal == "field" else axes
        properties = outputs if proposal == "field" else axes
        self.local = _mlp(2 * width + features, width, modes * properties)
        self.distribution = _mlp(width, width, modes + 1)
        self.horizon = _mlp(width, width, modes) if horizon else None
        self.modes = modes


class ScaleHead(nn.Module):
    def __init__(self, width, axes, member_dim, outputs):
        super().__init__()
        self.encode_motion = _mlp(width + 2 * axes + 6, width, width)
        self.pool = _mlp(3 * width + 2, width, 4)
        self.guard = _mlp(width, width, 1)
        self.intent = nn.Linear(outputs, width)
        self.gap_member = _mlp(member_dim + axes + 2, width, width)
        self.gap_score = _mlp(4 * width, width, 1)


class SafeHead(nn.Module):
    def __init__(self, width, outputs):
        super().__init__()
        self.preparation = _mlp(2 * width, width, 2)
        self.observation = _mlp(5 * outputs, width, width)
        self.completion = _mlp(2 * width, width, 3)


class DecisionMixin:
    """Inference operations shared by frozen response and downstream decision stages."""

    def decision_context(self, state, request, *, current=None, sensitivity=None):
        """Encode operation meaning, sign and constraints using only current fields."""
        current = self.current(state) if current is None else current
        if self.proposal is None:
            raise ValueError("This response configuration has no learned request encoder")
        values = current.physical_operations.values
        terms = request["terms"]
        lower, upper = request["bounds"].unbind(-1)
        has_lower, has_upper = lower.isfinite(), upper.isfinite()
        below = torch.where(has_lower, lower + request["inset"] - values, 0.0)
        above = torch.where(has_upper, values - upper + request["inset"], 0.0)
        desired = torch.where(terms, below.relu() - above.relu(), 0.0)
        guards = request["guards"]
        closed_low, closed_high = request["closure"].unbind(-1)
        encoded = torch.stack((
            values, below, above, desired, request["inset"], has_lower, has_upper,
            closed_low, closed_high, guards, current.physical_operations.valid,
        ), -1)
        operation_context = self.support.operation_group @ state.groups
        request_tokens = self.proposal.request(torch.cat((operation_context, encoded), -1))
        counts = terms.sum(-1, keepdim=True).clamp_min(1)
        summary = torch.where(terms[..., None], request_tokens, 0.0).sum(-2) / counts
        features = self.proposal.context(torch.cat((
            summary, state.summary, torch.log1p(request["remaining_reads"])[:, None] / 3.0,
            request["distance_floor"][:, None], request["fixed_total"][:, None],
            (guards & terms).sum(-1, keepdim=True) / counts,
        ), -1))

        # The product derivatives use native field levels at the exact same cell.
        if sensitivity is None:
            sensitivity = self.support.sensitivity(torch.where(current.valid, current.field, 0.0))
        row_support = self.support.reduction.gt(0).to(values.dtype)
        field_rows = torch.einsum("hq,boqc->bohc", row_support, sensitivity)
        product_rows = self.support.operation_rows[..., self.channels:].expand(values.size(0), -1, -1, -1)
        sensitivity = torch.cat((field_rows, product_rows), -1)
        direction = (sensitivity * desired[..., None, None].clamp(-4.0, 4.0)).sum(1)
        relevant = (sensitivity.abs() * terms[..., None, None]).sum(1)
        return DecisionContext(features, direction, relevant, current.physical_operations)

    def propose(
        self, state, request, *, history=None, context=None, current=None, neutral="normal", neutral_permutation=None,
    ):
        """Predict signed field changes or commands before any candidate future is observed."""
        if self.proposal is None:
            raise ValueError("This configuration does not generate learned proposals")
        context = self.decision_context(state, request, current=current) if context is None else context
        if self.recipe.proposal == "action":
            global_features = context.features[:, None].expand(-1, state.members.size(1), -1)
            local = torch.cat((state.member_features, global_features, state.free), -1)
            increments = self.proposal.local(local).unflatten(-1, (self.recipe.modes, self.axes)).transpose(1, 2)
            increments = torch.where(state.free[:, None], increments, 0.0)
            weights = state.free.to(state.values.dtype)
        else:
            current = self.current(state) if current is None else current
            levels = self.support.reduce(current.field, current.valid)
            required = request["required_rows"] & levels.valid
            neutral_rows = request["neutral_rows"] & levels.valid
            if history is None:
                history = request["history"]
            if not self.recipe.adaptive:
                history = torch.zeros_like(history)
            groups = self.support.proposal_group @ state.groups
            global_features = context.features[:, None].expand(-1, self.support.rows, -1)
            local = torch.cat((
                groups, global_features, levels.values, required, neutral_rows, context.direction, context.relevance,
                history,
            ), -1)
            increments = self.proposal.local(local).unflatten(
                -1, (self.recipe.modes, self.support.outputs),
            ).transpose(1, 2)
            reliability = 1.0 / (1.0 + history)
            if not self.recipe.neutral or neutral == "removed":
                neutral_rows = torch.zeros_like(neutral_rows)
            if neutral == "zero":
                increments = torch.where(neutral_rows[:, None], 0.0, increments)
            elif neutral == "shuffled":
                if neutral_permutation is None:
                    raise ValueError("Neutral reassignment requires a coherent supplied row permutation")
                shuffled = increments.gather(
                    2, neutral_permutation[:, None, :, None].expand_as(increments),
                )
                increments = torch.where(neutral_rows[:, None], shuffled, increments)
            elif neutral not in ("normal", "removed"):
                raise ValueError(f"Unknown neutral proposal intervention {neutral!r}")
            increments = torch.where((required | neutral_rows)[:, None], increments, 0.0)
            weights = self.support.row_weights(required, reliability)
            weights = weights + 0.25 * self.support.row_weights(neutral_rows, reliability)

        logits = self.proposal.distribution(context.features)
        continuation = None
        if self.proposal.horizon is not None:
            continuation = F.softplus(self.proposal.horizon(context.features))
        return Proposal(increments, logits[..., :-1], logits[..., -1], weights, continuation)

    def analytic_proposal(self, state, request, *, covariance=None):
        """Lift the signed shortfall using quadrature or a FIT covariance of valid edits."""
        current = self.current(state)
        groups = self.support.reduce(current.field, current.valid)
        lower, upper = request["bounds"].unbind(-1)
        values = current.physical_operations.values
        selected = request["terms"] & current.physical_operations.valid
        wanted = (lower + request["inset"] - values).relu() - (values - upper + request["inset"]).relu()
        wanted = torch.where(selected, wanted, 0.0)
        required = request["required_rows"] & groups.valid
        neutral = request["neutral_rows"] & groups.valid
        eligible = required | neutral
        weight = self.support.row_weights(required) + 0.25 * self.support.row_weights(neutral)
        if covariance is None:
            field_weight = weight.flatten(-2)
            covariance = torch.diag_embed(torch.where(
                field_weight > 0, 1.0 / field_weight.clamp_min(1e-12), 0.0,
            ))
        else:
            mask = eligible.flatten(-2).to(values.dtype)
            covariance = covariance * mask[..., None] * mask[..., None, :]
        active = selected[..., None, None] & eligible[:, None]
        sensitivity = torch.where(active, self.support.operation_rows, 0.0).flatten(-2)
        increment, residual = analytic_lift(sensitivity, wanted, covariance)
        opportunity = wanted.abs().amax(-1) > 1e-8
        distribution = values.new_zeros((values.size(0), 1))
        proposal = Proposal(
            increment.unflatten(-1, (self.support.rows, self.support.outputs))[:, None],
            distribution, torch.where(opportunity, -20.0, 20.0), weight, None,
        )
        return proposal, residual

    def proposal_jacobian(self, state, *, physical=True, native=None, current=None):
        """Linearized grouped levels and product moments for the constrained motion solve."""
        native = self.native_jacobian(state, physical=physical) if native is None else native
        current = self.current(state) if current is None else current
        level = current.field if physical else state.values
        valid = state.valid
        first, second = self.support.product_channels.unbind(-1)
        left = native.index_select(2, first) * level.index_select(2, second)[..., None, None]
        right = native.index_select(2, second) * level.index_select(2, first)[..., None, None]
        product_valid = valid.index_select(2, first) & valid.index_select(2, second)
        derivative = torch.cat((native, left + right), 2)
        common = torch.cat((valid, product_valid), 2)
        masked = torch.where(common[..., None, None], derivative, 0.0)
        pooled = self.support.reduction @ masked.flatten(-3)
        pooled = pooled.unflatten(-1, derivative.shape[-3:])
        total = self.support.reduction @ common.to(derivative.dtype)
        result = pooled / total.clamp_min(1e-12)[..., None, None]
        field_rows = torch.ones((self.support.rows, self.channels), device=valid.device, dtype=torch.bool)
        supported = torch.cat((field_rows, self.support.moment_rows), -1)
        return torch.where(supported[..., None, None], result, 0.0)

    def score_scale(self, state, request, forecast, *, context=None):
        """Score a matched prospective local/wide menu plus each candidate's guard risk."""
        if self.scale is None:
            raise ValueError("This configuration has no scale decision head")
        context = self.decision_context(state, request) if context is None else context
        motion = request["motion"]
        stats = motion_features(motion, state.free, self.spatial_dim)
        merit, valid = request_cost(forecast.physical_operations, request, request["distance"])
        guards = request["guards"][:, None]
        guard_request = dict(request, terms=request["guards"])
        guard_merit, _ = request_cost(forecast.physical_operations, guard_request, planning=False)
        uncertainty = torch.where(request["terms"][:, None], forecast.change_error, 0.0).amax(-1)
        features = torch.cat((
            stats, merit[..., None], uncertainty[..., None], guard_merit[..., None], request["distance"][..., None],
        ), -1)
        local_context = context.features[:, None].expand(-1, motion.size(1), -1)
        encoded = self.scale.encode_motion(torch.cat((local_context, features), -1))
        valid = valid & request["motion_valid"] & request["scale_menu"]
        wider = request["wider"]
        local, wide = valid & ~wider, valid & wider

        def pool(scope):
            valid_count = scope.sum(-1, keepdim=True).clamp_min(1)
            mean = torch.where(scope[..., None], encoded, 0.0).sum(1) / valid_count
            best = merit.masked_fill(~scope, torch.inf).amin(-1, keepdim=True)
            return mean, torch.where(scope.any(-1, keepdim=True), best, 0.0)

        local_features, local_merit = pool(local)
        wide_features, wide_merit = pool(wide)
        decision = self.scale.pool(torch.cat((
            context.features, local_features, wide_features, local_merit, wide_merit,
        ), -1))
        return ScaleScores(
            decision[:, 0], decision[:, 1:],
            self.scale.guard(encoded).squeeze(-1) * guards.any(-1),
            encoded, local.any(-1) & wide.any(-1),
        )

    def score_gaps(self, state, request, gap_motion, *, context=None, proposal=None):
        """Rank legal destinations using current state, request and intended field change."""
        if self.scale is None:
            raise ValueError("This configuration has no learned gap ranking")
        context = self.decision_context(state, request) if context is None else context
        proposal = self.propose(state, request, context=context) if proposal is None else proposal
        levels = state.members[:, None].expand(-1, gap_motion.size(1), -1, -1)
        new_positions = levels[..., :self.spatial_dim] + gap_motion[..., :self.spatial_dim]
        moved = gap_motion.ne(0).any(-1) & state.active[:, None]
        old_others = (new_positions[..., :, None, :] - new_positions[..., None, :, :]).square().sum(-1)
        diagonal = torch.eye(levels.size(-2), dtype=torch.bool, device=levels.device)
        eligible_other = state.active[:, None, None, :] & ~diagonal
        nearest = torch.where(eligible_other, old_others, 4.0).amin(-1)
        features = self.scale.gap_member(torch.cat((
            levels, gap_motion, nearest[..., None], moved[..., None],
        ), -1))
        changed = torch.where(moved[..., None], features, 0.0).sum(2) / moved.sum(2, keepdim=True).clamp_min(1)
        active = state.active[:, None, :, None]
        all_members = torch.where(active, features, 0.0).sum(2) / active.sum(2).clamp_min(1)
        weighted = proposal.increments * proposal.row_weight[:, None] * proposal.probabilities[..., None, None]
        intended = self.scale.intent(weighted.sum((1, 2)))[:, None].expand_as(changed)
        context = context.features[:, None].expand_as(changed)
        return self.scale.gap_score(torch.cat((context, intended, changed, all_members), -1)).squeeze(-1)

    def score_preparation(self, scale_scores, local_index):
        """Compare a prospective first move to a matched local choice before reading it."""
        if self.safe is None:
            raise ValueError("This configuration has no preparation decision head")
        features = scale_scores.features
        reference = features.gather(1, local_index[:, None, None].expand(-1, 1, features.size(-1)))
        predicted = self.safe.preparation(torch.cat((features, reference.expand_as(features)), -1))
        return PreparationScores(predicted[..., 0], F.softplus(predicted[..., 1]))

    def score_completion(self, state, request, forecast, scale_scores, observed, observed_valid, *, selected=None):
        """Choose complete, contract or restore from the actual paid first observation."""
        if self.safe is None:
            raise ValueError("This configuration has no completion decision head")
        if observed.ndim == state.values.ndim:
            observed, observed_valid = observed[:, None], observed_valid[:, None]
        predicted = forecast.teacher_next
        predicted_valid = forecast.next_valid
        action_features = scale_scores.features
        if selected is not None:
            rows = torch.arange(selected.size(0), device=selected.device)
            predicted = predicted[rows, selected][:, None]
            predicted_valid = predicted_valid[rows, selected][:, None]
            action_features = action_features[rows, selected][:, None]
        if predicted.shape != observed.shape:
            raise ValueError("Pair each actual paid observation with the forecast of its executed first action")
        common = observed_valid & state.valid[:, None] & predicted_valid
        error = self.support.reduce_error(observed, predicted, common)
        levels = self.support.reduce(observed, observed_valid)
        required = request["required_rows"][:, None].expand_as(levels.valid)
        neutral = request["neutral_rows"][:, None].expand_as(levels.valid)
        features = self.safe.observation(torch.cat((
            levels.values, levels.valid, error.values, required, neutral,
        ), -1))
        useful = levels.valid.any(-1, keepdim=True)
        receipt = torch.where(useful, features, 0.0).sum(-2) / useful.sum(-2).clamp_min(1)
        return self.safe.completion(torch.cat((action_features, receipt), -1))
