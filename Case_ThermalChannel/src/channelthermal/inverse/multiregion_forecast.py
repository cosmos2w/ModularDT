"""Torch batch adapter for public Thermal reads, field systems and finite forecasts."""

from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import torch

from honf_inverse_core.assembly.multiregion_decisions import proposal_normal_equations, request_cost
from honf_inverse_core.assembly.multiregion_support import update_history

from ..native_design import _disk_contains
from .local_assembly import DOMAIN
from .multiregion_inputs import MAX_MEMBERS, encode_observation, encode_request, make_support, tensor_batch
from .multiregion_operations import CELLS, XY, evaluate
from .redesign_bank_plan import draw_key
from .transport_geometry import MEMBER_RANGE


def _array(tensor):
    return tensor.detach().cpu().numpy()


def _known_eligibility(observation, motions, legal):
    """Predict visibility from executed geometry on the exact native cell centres."""
    centers = observation.members[None, :, :2] + motions[..., :2] * MEMBER_RANGE[:2]
    occupied = _disk_contains(
        XY[None, :32, None, 0], XY[None, :32, None, 1],
        centers[:, None, :, 0], centers[:, None, :, 1], DOMAIN["module_radius"],
    ).any(-1)
    # Disks can occlude original public points but cannot reach either fixed native band.
    visible = np.ones((len(motions), len(CELLS)), bool)
    visible[:, :32] = ~occupied
    present = visible[..., None] & (observation.valid | ~observation.fluid[:, None])
    hold = ~motions.any((1, 2))
    present[hold] &= observation.valid
    return present & legal[:, None, None]


def _padded(motions, actions):
    result = np.zeros((len(motions), actions, MAX_MEMBERS, 3), np.float32)
    for index, menu in enumerate(motions):
        result[index, :len(menu), :menu.shape[1]] = menu
    return result


def _neutral_permutation(request_rows, observations, keys, seed, device):
    permutations = []
    for row, observation, key in zip(request_rows, observations, keys, strict=True):
        eligible = row["neutral_rows"][:32, :observation.valid.shape[-1]] & observation.valid[:32]
        order = np.arange(len(row["neutral_rows"]))
        rng = np.random.default_rng(draw_key("neutral_reassignment", str(key), seed))
        for mask in np.unique(eligible, axis=0):
            if mask.any():
                slots = np.flatnonzero((eligible == mask).all(1))
                if len(slots) > 1:
                    slots = rng.permutation(slots)
                    order[slots] = np.roll(slots, 1)
        permutations.append(order)
    return torch.as_tensor(np.stack(permutations), device=device)


class PreparedForecast:
    """One encoded observation batch, with request plans and its latest scored menu."""

    def __init__(self, model, states, batch, observations, current, context, proposal, group_jacobian, plans):
        self.model = model
        self.state = states
        self.batch = batch
        self.observations = observations
        self.current = current
        self.context = context
        self.proposal = proposal
        self.group_jacobian = group_jacobian
        self.plans = plans
        self.device = model.support.positions.device
        normalization = model.normalization
        self.fields = np.asarray(normalization["field"], np.float64)
        self.scales = np.asarray(normalization["level"], np.float64)
        self.counts = tuple(len(observation.members) for observation in observations)
        self.menu = None
        self.teacher_rows = None
        self.row_valid = None
        self.paid_predictions = None
        self.scale_scores = None
        self.local = None

    @torch.inference_mode()
    def votes(self):
        """Return signed movement votes by proposal mode, physical row and original member."""
        if self.group_jacobian is None:
            return [None] * len(self.counts)
        weight = self.proposal.row_weight[..., None, None]
        native = torch.einsum("bkhc,bhcnp->bkhnp", self.proposal.increments, self.group_jacobian * weight)
        return [row[..., :count, :] for row, count in zip(_array(native), self.counts, strict=True)]

    @torch.inference_mode()
    def rank_gaps(self, pools):
        """Score legal gap assignments once, preserving their exact coordinates and original ties."""
        if self.model.scale is None:
            return None
        if len(pools) != len(self.counts):
            raise ValueError("Provide one gap pool per observed layout")
        menus = [np.asarray(pool, np.float64).reshape(-1, count, 3) for pool, count in zip(pools, self.counts, strict=True)]
        actions = max(map(len, menus))
        if not actions:
            return menus
        moves = torch.as_tensor(_padded(menus, actions), device=self.device)
        logits = _array(self.model.score_gaps(
            self.state, self.batch, moves, context=self.context, proposal=self.proposal,
        ))
        return [pool[np.argsort(-score[:len(pool)], kind="stable")] for pool, score in zip(menus, logits, strict=True)]

    @torch.inference_mode()
    def score(self, motions, valid, wide, distances, local=None, *, scale_eligible=None):
        """Score repaired layouts and match executable non-hold choices for scale selection."""
        if len(motions) != len(valid) or len(motions) != len(wide) or len(motions) != len(distances):
            raise ValueError("Each candidate menu needs legality, scale flags and distances")
        if len(motions) != len(self.counts):
            raise ValueError("Provide one candidate menu per observed layout")
        motions = [np.asarray(menu, np.float64) for menu in motions]
        actions = len(motions[0])
        for menu, count, legal, larger, distance in zip(motions, self.counts, valid, wide, distances, strict=True):
            if menu.shape != (actions, count, 3) or any(np.shape(row) != (actions,) for row in (legal, larger, distance)):
                raise ValueError("Candidate menus must retain a common number of slots and their original members")
        legal = np.asarray(valid, bool)
        motions = [np.where(mask[:, None, None], menu, 0.0) for menu, mask in zip(motions, legal, strict=True)]
        magnitude = np.stack([np.abs(menu).max((1, 2)) for menu in motions])
        admissible = legal & (magnitude > 0)
        if scale_eligible is not None:
            scale_eligible = np.asarray(scale_eligible, bool)
            if scale_eligible.shape != legal.shape:
                raise ValueError("Scale eligibility must follow the same candidate slots as the finite forecast")
            admissible &= scale_eligible
        # The training label uses executed normalized movement after repair.
        scale_wide = admissible & (magnitude > .06 + 1e-10)
        distance = np.where(legal, np.asarray(distances, np.float32), 0.0)
        next_valid = np.stack([
            _known_eligibility(observation, menu, mask)
            for observation, menu, mask in zip(self.observations, motions, legal, strict=True)
        ])
        menu = dict(
            self.batch, motion=torch.as_tensor(_padded(motions, actions), device=self.device),
            motion_valid=torch.as_tensor(legal, device=self.device),
            wider=torch.as_tensor(scale_wide, device=self.device),
            distance=torch.as_tensor(distance, device=self.device),
        )
        prediction = self.model.predict(self.state, menu["motion"], torch.as_tensor(next_valid, device=self.device))
        physical = _array(prediction.physical_operations.values) * self.scales
        teacher = _array(prediction.teacher_operations.values) * self.scales
        physical_valid = _array(prediction.physical_operations.valid)
        teacher_valid = _array(prediction.teacher_operations.valid)
        physical = np.where(physical_valid, physical, np.nan)
        teacher = np.where(teacher_valid, teacher, np.nan)
        for index, (observation, commands) in enumerate(zip(self.observations, motions, strict=True)):
            hold = legal[index] & ~commands.any((1, 2))
            if hold.any():
                if self.model.recipe.bias != "reduced":
                    physical[index, hold] = evaluate(self.plans[index]["corrected"], observation.valid)
                teacher[index, hold] = evaluate(observation.fields, observation.valid)

        common = prediction.next_valid & self.state.valid[:, None]
        teacher_delta = self.model.support.reduce_error(prediction.teacher_next, self.state.values[:, None], common)
        physical_delta = self.model.support.reduce_error(prediction.physical_next, self.current.field[:, None], common)
        teacher_rows = _array(teacher_delta.values)
        physical_rows = _array(physical_delta.values)
        row_valid = _array(teacher_delta.valid)
        error = _array(prediction.change_error)
        risks = np.zeros_like(legal, dtype=np.float32)
        advantages = np.zeros(len(legal), np.float32)
        preferences = np.tile(np.array([0., 1., 0.], np.float32), (len(legal), 1))
        scale_valid = np.zeros(len(legal), bool)
        self.scale_scores = None
        matched = np.zeros_like(legal)
        if self.model.scale is not None:
            merit, forecast_valid = request_cost(prediction.physical_operations, menu, menu["distance"])
            merit = np.where(_array(forecast_valid), _array(merit), np.inf)
            for index, (keep, wide_slots) in enumerate(zip(admissible, scale_wide, strict=True)):
                local_slots = np.flatnonzero(keep & ~wide_slots & np.isfinite(merit[index]))
                remote_slots = np.flatnonzero(keep & wide_slots & np.isfinite(merit[index]))
                count = min(len(local_slots), len(remote_slots))
                for slots in (local_slots, remote_slots):
                    order = merit[index, slots].copy()
                    if local is not None and local[index] is not None:
                        order[slots == local[index]] = -np.inf
                    matched[index, slots[np.argsort(order, kind="stable")[:count]]] = True
            menu["scale_menu"] = torch.as_tensor(matched, device=self.device)
            self.scale_scores = self.model.score_scale(self.state, menu, prediction, context=self.context)
            scale_valid = _array(self.scale_scores.valid)
            advantages[scale_valid] = _array(self.scale_scores.advantage)[scale_valid]
            preferences[scale_valid] = _array(self.scale_scores.preference_logits.softmax(-1))[scale_valid]
            guard_applicable = _array(menu["guards"].any(-1))
            risks = np.where(legal & guard_applicable[:, None], _array(self.scale_scores.guard_logits.sigmoid()), 0.0)
        self.paid_predictions = None
        if self.model.safe is not None:
            # Preserve only the teacher forecast needed to compare with the next paid observation.
            self.paid_predictions = SimpleNamespace(teacher_next=prediction.teacher_next, next_valid=prediction.next_valid)
        self.menu = motions
        self.teacher_rows = teacher_rows
        self.row_valid = row_valid
        self.local = local
        return [
            dict(
                values=physical[index], teacher_values=teacher[index], valid=physical_valid[index], error=error[index],
                teacher_rows=teacher_rows[index], physical_rows=physical_rows[index], row_valid=row_valid[index],
                scale_advantage=float(advantages[index]), preference=preferences[index], risk=risks[index],
                scale_valid=bool(scale_valid[index]), scale_menu=matched[index], scale_wide=scale_wide[index],
            )
            for index in range(len(legal))
        ]

    @torch.inference_mode()
    def preparation(self, local_indices=None):
        """Estimate two-read gain and error before any future observation."""
        local_indices = self.local if local_indices is None else local_indices
        if local_indices is None or self.menu is None or len(local_indices) != len(self.menu):
            raise ValueError("Score a menu and supply one prospective local comparison slot per layout")
        available = np.asarray([index is not None and index >= 0 for index in local_indices])
        if self.model.safe is None:
            return [
                dict(gain=np.zeros(len(menu)), error=np.full(len(menu), np.inf), available=False)
                for menu in self.menu
            ]
        local = np.asarray([index if present else 0 for index, present in zip(local_indices, available, strict=True)])
        prepared = self.model.score_preparation(self.scale_scores, torch.as_tensor(local, device=self.device))
        gain = _array(prepared.advantage)
        error = _array(prepared.absolute_error)
        return [
            dict(gain=values, error=uncertainty, available=bool(valid))
            for values, uncertainty, valid in zip(gain, error, available, strict=True)
        ]

    def _actual_read(self, indices, new_observations):
        if self.menu is None or len(indices) != len(self.menu) or len(new_observations) != len(self.menu):
            raise ValueError("Pair observations with the last scored menu and executed first actions")
        lanes, choices, observed, valid = [], [], [], []
        for lane, (index, new) in enumerate(zip(indices, new_observations, strict=True)):
            if index is None or new is None:
                continue
            old = self.observations[lane]
            expected = old.members + self.menu[lane][index] * MEMBER_RANGE
            if old.member_ids != new.member_ids or not np.allclose(expected, new.members, rtol=0, atol=1e-8):
                raise ValueError("The fresh observation does not match the scored executed coordinates and member IDs")
            lanes.append(lane)
            choices.append(index)
            observed.append(np.where(new.valid, new.fields / self.fields, 0.0))
            valid.append(new.valid)
        if not lanes:
            return None
        return (
            torch.as_tensor(lanes, device=self.device), torch.as_tensor(choices, device=self.device),
            torch.as_tensor(np.asarray(observed, np.float32), device=self.device),
            torch.as_tensor(np.stack(valid), device=self.device),
        )

    @torch.inference_mode()
    def completion(self, indices, new_observations):
        """Classify complete, contract or restore only for actions with a paid observation."""
        probabilities = [None] * len(self.counts)
        if self.model.safe is None:
            return probabilities
        paid = self._actual_read(indices, new_observations)
        if paid is None:
            return probabilities
        lanes, choices, observed, valid = paid
        forecast = SimpleNamespace(
            teacher_next=self.paid_predictions.teacher_next[lanes, choices][:, None],
            next_valid=self.paid_predictions.next_valid[lanes, choices][:, None],
        )
        state = SimpleNamespace(values=self.state.values[lanes], valid=self.state.valid[lanes])
        scale = SimpleNamespace(features=self.scale_scores.features[lanes, choices][:, None])
        request = {name: self.batch[name][lanes] for name in ("required_rows", "neutral_rows")}
        logits = self.model.score_completion(state, request, forecast, scale, observed, valid).squeeze(1)
        for lane, distribution in zip(_array(lanes), _array(logits.softmax(-1)), strict=True):
            probabilities[int(lane)] = distribution
        return probabilities

    @torch.inference_mode()
    def history_after(self, indices, new_observations):
        """Update only the rows available in the paid HONF increment and its forecast."""
        result = _array(self.batch["history"]).copy()
        paid = self._actual_read(indices, new_observations)
        if paid is None:
            return list(result)
        lanes, choices, observed, valid = paid
        common = self.state.valid[lanes] & valid
        actual = self.model.support.reduce_error(observed, self.state.values[lanes], common)
        rows, slots = _array(lanes), _array(choices)
        predicted = torch.as_tensor(self.teacher_rows[rows, slots], device=self.device)
        eligibility = actual.valid & torch.as_tensor(self.row_valid[rows, slots], device=self.device)
        updated = update_history(self.batch["history"][lanes], actual.values - predicted, eligibility)
        result[rows] = _array(updated)
        return list(result)


@torch.inference_mode()
def prepare(
    model, observations, requests, histories, remaining, keys, *, intervention="normal", neutral="normal",
    allocation="learned", bins=8, covariance=None, proposer_intervention=None, neutral_ids=None, include_votes=False,
):
    """Encode available observations and construct the direct or spatial movement systems."""
    count = len(observations)
    if not count or any(len(rows) != count for rows in (requests, histories, remaining, keys)):
        raise ValueError("One observation, request, history, allowance and stable key is required for each scene")
    if allocation not in ("direct", "learned", "diagonal", "covariance"):
        raise ValueError(f"Unknown field allocation {allocation!r}")
    if model.support.rows != 32 + 3 * bins:
        proposal_rows = make_support(
            model.normalization, model.support.positions.device, bins=bins, dtype=model.support.positions.dtype,
        )
        model = deepcopy(model)
        model.support.use_proposal_rows(proposal_rows)
    support, normalization = model.support, model.normalization
    device = support.positions.device
    records = []
    neutral_ids = [None] * count if neutral_ids is None else neutral_ids
    for obs, request, history, allowance, key, sites in zip(
        observations, requests, histories, remaining, keys, neutral_ids, strict=True,
    ):
        row = encode_request(request, normalization, bins=bins, remaining_reads=allowance, neutral=sites)
        if history is not None:
            if np.shape(history) != row["history"].shape:
                raise ValueError("History must use the same physical proposal rows and moments as the service")
            row["history"] = np.asarray(history, dtype=np.float32)
        records.append(dict(**encode_observation(obs, request, normalization, model.seed, key), **row))
    batch = tensor_batch(records, device)
    state = model.encode_state(batch, intervention)
    current = model.current(state)
    jacobian = model.native_jacobian(state)
    values = torch.where(current.valid, current.field, 0.0)
    sensitivity = support.sensitivity(values)
    direct = sensitivity.flatten(2) @ jacobian.flatten(1, 2).flatten(-2)
    direct = direct.unflatten(-1, (MAX_MEMBERS, model.axes))
    if state.reduced_coefficients is not None:
        direct = direct - state.reduced_coefficients[:, :, 0]

    proposal = group_jacobian = curvature = rhs = residual = context = None
    if model.scale is not None or allocation == "learned" and model.proposal is not None:
        context = model.decision_context(state, batch, current=current, sensitivity=sensitivity)
    if allocation == "learned" and model.proposal is not None:
        proposer, proposal_context = state, context
        if proposer_intervention is not None and proposer_intervention != intervention:
            proposer = model.encode_state(batch, proposer_intervention)
            proposal_context = model.decision_context(proposer, batch, current=current, sensitivity=sensitivity)
        neutral = "shuffled" if neutral == "reassigned" else neutral
        permutation = None
        if neutral == "shuffled":
            permutation = _neutral_permutation(records, observations, keys, model.seed, device)
        proposal = model.propose(
            proposer, batch, context=proposal_context, current=current, neutral=neutral, neutral_permutation=permutation,
        )
    elif allocation in ("diagonal", "covariance"):
        if allocation == "covariance":
            if covariance is None:
                raise ValueError("Empirical allocation requires a FIT-only covariance of standardized signed edits")
            covariance = torch.as_tensor(covariance, dtype=values.dtype, device=device)
        else:
            covariance = None
        proposal, residual = model.analytic_proposal(state, batch, covariance=covariance)
    use_action = allocation == "learned" and model.recipe.proposal == "action"
    if proposal is not None and not use_action:
        group_jacobian = model.proposal_jacobian(state, native=jacobian, current=current)
        curvature, rhs = proposal_normal_equations(group_jacobian, proposal.increments, proposal.row_weight)

    current_operations = _array(current.physical_operations.values)
    operation_valid = _array(current.physical_operations.valid)
    channel_scale = np.asarray(normalization["field"], np.float64)
    operation_scale = np.asarray(normalization["level"], np.float64)
    offset = _array(state.offset) * channel_scale
    direct = _array(direct)
    increments = None if proposal is None else _array(proposal.increments)
    probabilities = None if proposal is None else _array(proposal.probabilities)
    no_opportunity = None if proposal is None else _array(proposal.no_opportunity)
    weights = None if proposal is None else _array(proposal.row_weight)
    horizon = None if proposal is None or proposal.continuation_cost is None else _array(proposal.continuation_cost)
    matrices = None if curvature is None else _array(curvature)
    forces = None if rhs is None else _array(rhs)
    unmet = None if residual is None else _array(residual)
    plans = []
    for index, (obs, request, row) in enumerate(zip(observations, requests, records, strict=True)):
        terms = [term.index for term in request.terms]
        count_members = len(obs.members)
        dofs = 3 * count_members
        corrected = obs.fields.astype(np.float64) - offset[index]
        values = current_operations[index] if state.reduced_offset is not None else evaluate(
            corrected, obs.valid,
        ) / operation_scale
        lower, upper = row["bounds"][terms].T
        inset = row["inset"][terms]
        valid = operation_valid[index, terms]
        actual = np.where(valid, values[terms], 0.0)
        target = np.where(valid, np.maximum(lower + inset - actual, 0) - np.maximum(actual - upper + inset, 0), 0.0)
        plans.append(dict(
            jacobian=direct[index, terms, :count_members], target=target, operations_valid=valid,
            directions=increments[index, :, :count_members] if use_action else None,
            curvature=None if matrices is None else matrices[index, :dofs, :dofs],
            rhs=None if forces is None else forces[index, :, :dofs],
            intent=None if proposal is None or use_action else increments[index],
            row_weight=None if proposal is None or use_action else weights[index],
            probabilities=None if probabilities is None else probabilities[index],
            no_opportunity=0.0 if no_opportunity is None else float(no_opportunity[index]),
            votes=None, corrected=corrected, horizon_cost=None if horizon is None else horizon[index],
            unallocated=None if unmet is None else unmet[index, terms],
            reduced_values=values * operation_scale,
        ))
    result = PreparedForecast(model, state, batch, observations, current, context, proposal, group_jacobian, plans)
    if include_votes:
        for plan, votes in zip(result.plans, result.votes(), strict=True):
            plan["votes"] = votes
    return result
