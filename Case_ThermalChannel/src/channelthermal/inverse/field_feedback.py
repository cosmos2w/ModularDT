"""Run the shared feedback loop with real Thermal fields and fixed-count edits."""

from dataclasses import dataclass

import numpy as np
import torch
from scipy.spatial.distance import pdist

from honf_inverse_core.assembly.field_encoding import FieldPreference, FieldRequest
from honf_inverse_core.assembly.field_feedback import FieldRealization, FieldStateRead, run_field_feedback
from honf_inverse_core.assembly.field_feedback_goals import (
    FieldGoalScore, FieldSupportUnavailable, evaluate_field_goal, remaining_field_request, validate_field_alignment,
)

from .field_correction import complete_draws, projected_draws
from .field_flow import thermal_field_observation
from .field_goals import centroid_condition, centroid_verdict, field_request
from .field_redistribution import REDISTRIBUTION, redistribution_request
from .inventory_encoding import SLOTS, SourceSnapshot
from .inventory_solver import physical_identity
from .joint_chart import chart
from .joint_service import FLOW_EVALUATIONS, matched_inputs
from .spatial_conditions import AREA, XY

REQUESTED = "Requested_Feedback"
EXCHANGED = "Exchanged_Request_Feedback"
RESTARTS = "Requested_Restarts"
LINEAR = "Linear_Response_Feedback"
BLIND = "Unconditioned_Edit_Feedback"
DIRECT = "Direct_Finite_Response_Search"
POLICIES = (REQUESTED, EXCHANGED, RESTARTS, LINEAR, BLIND, DIRECT)


def _field_data(observation):
    return observation.values, observation.valid


@dataclass(frozen=True)
class ThermalFeedbackGoal:
    """Use one original goal, including when rows must be translated at a new parent."""

    task: str
    orientation: int
    scales: dict
    original: FieldRequest | None

    def compile(self, initial, parent):
        if self.task == "outlet_centroid":
            validate_field_alignment(initial, parent)
            try:
                return FieldRequest(centroid_condition(
                    _field_data(initial), _field_data(parent), self.scales, self.orientation))
            except ValueError as error:
                raise FieldSupportUnavailable(str(error)) from error
        if self.original is None:
            raise FieldSupportUnavailable("No input-only regional support")
        return remaining_field_request(self.original, initial, parent)

    def evaluate(self, initial, candidate):
        if self.task == "outlet_centroid":
            validate_field_alignment(initial, candidate)
            try:
                verdict = centroid_verdict(_field_data(initial), _field_data(candidate), self.scales, self.orientation)
            except ValueError:
                return FieldGoalScore(False, False, False)
            if not verdict["available"]:
                return FieldGoalScore(False, False, False)
            return FieldGoalScore(True, verdict["passed"], verdict["margins"][-1] >= 0.,
                                  tuple(verdict["values"]), tuple(verdict["deficits"]))
        if self.original is None:
            return FieldGoalScore(False, False, False)
        return evaluate_field_goal(self.original, initial, candidate)


def thermal_feedback_goal(task, orientation, support, scales):
    if task == REDISTRIBUTION:
        return ThermalFeedbackGoal(task, orientation, scales, redistribution_request(support, scales, orientation))
    if orientation not in (0, 1) or task not in ("mixed_fields", "outlet_centroid", "conservation"):
        raise ValueError("Expected a Thermal feedback task and one paired orientation")
    original = None if task == "outlet_centroid" else field_request(task, orientation, support, scales)
    return ThermalFeedbackGoal(task, orientation, scales, original)


def profile_requests(support, scales):
    """Keep the warming interval and vary a zero-mean, two-dimensional spatial preference."""
    hard_only = field_request("temperature_profile", 0, support, scales, unhinted=True)
    shaped = field_request("temperature_profile", 0, support, scales)
    if hard_only is None:
        raise FieldSupportUnavailable("No input-only profile support")
    preference, = shaped.preferences
    sites = np.asarray(preference.sites)
    points = XY[sites]
    weights = np.full(len(points), AREA)
    weights /= weights.sum()
    major = np.ptp(points, axis=0).argmax()
    order = np.lexsort((sites, points[:, major]))
    split = np.searchsorted(np.cumsum(weights[order]), .5, side="left") + 1
    basis = np.zeros((len(sites), 2))
    for column, group in enumerate((order[:split], order[split:])):
        if len(group) < 2:
            raise FieldSupportUnavailable("A profile part lacks distinct sites")
        selected = points[group]
        mass = weights[group]
        width = .35 * pdist(selected).max()
        if width == 0.:
            raise FieldSupportUnavailable("A profile part has no spatial extent")
        center = np.average(selected, axis=0, weights=mass)
        values = np.exp(-.5 * np.square((selected - center) / width).sum(axis=1))
        values -= np.average(values, weights=mass)
        norm = np.sqrt(mass @ np.square(values))
        if norm <= np.finfo(float).eps:
            raise FieldSupportUnavailable("A profile part has no nonconstant bump")
        basis[group, column] = values / norm
    angles = np.deg2rad((15., 135., 255.))
    directions = np.column_stack((np.cos(angles), np.sin(angles)))
    requests = tuple(FieldRequest(hard_only.hard, (FieldPreference(
        preference.sites, preference.factor, .5 * preference.scale * (basis @ direction),
        np.ones(len(sites)), preference.scale, projection="demeaned", specified_mean=False),))
                     for direction in directions)
    profile = dict(sites=sites.tolist(), weights=weights.tolist(), basis=basis.tolist(),
                   directions=directions.tolist(), temperature_scale=preference.scale)
    return requests, profile


def identify_thermal_state(source):
    """Keep the solver's physical ID and the full ordered observer input distinct."""
    return (physical_identity(source["members"], source["reynolds"]), tuple(source["member_ids"]),
            tuple(source.get("required_public", ())), tuple(source["allowed_counts"]), source["power_mode"],
            tuple(source["power_bounds"]), tuple(source["locked_survival"]), tuple(map(tuple, source["locked_axes"])))


@dataclass(frozen=True)
class ThermalFeedbackRead:
    snapshot: SourceSnapshot
    contrast: np.ndarray
    projected: np.ndarray
    observation: object


def thermal_feedback_read(source, captured, reader_identity):
    observed, contrast, projected = captured
    if observed.field.identity != reader_identity:
        raise FieldSupportUnavailable("Captured layout uses a different Thermal reader")
    snapshot = SourceSnapshot(source, observed)
    observation = thermal_field_observation(observed, reynolds=source["reynolds"])
    return FieldStateRead(identify_thermal_state(source), ThermalFeedbackRead(snapshot, contrast, projected, observation))


def realized_thermal_state(parent, corrected):
    """Expose the corrected service's existing realization without repairing again."""
    stage = corrected["realized"]
    if not stage["legal"]:
        return FieldRealization(None, stage["reason"] or "Illegal realization")
    source = parent.state
    physical_id = physical_identity(stage["members"], source["reynolds"])
    if physical_id != stage["physical_id"] or tuple(stage["member_ids"]) != tuple(source["member_ids"]):
        raise ValueError("Realization changed identity or the prescribed member order")
    capture_id = source["capture_id"] if physical_id == identify_thermal_state(source)[0] else physical_id
    return FieldRealization(dict(source, members=stage["members"], member_ids=stage["member_ids"],
                                physical_id=physical_id, capture_id=capture_id))


@dataclass(frozen=True)
class BlindMotionPrior:
    """Draw one source uniformly, then one of that source's distinct FIT edit norms."""

    norms: dict

    def draw(self, power_mode, rank, key):
        for group in ((power_mode, rank), (power_mode, None), (None, None)):
            sources = self.norms.get(group)
            if sources:
                rng = np.random.default_rng([*key, 2])
                values = sources[int(rng.integers(len(sources)))]
                return values[int(rng.integers(len(values)))], group
        raise ValueError("The fitted blind motion prior has no legal non-hold edit")


def blind_draws(source, hard, scales, prior, seed, count, first_slot, device):
    """Match noise to the learned sampler and use the same joint feasibility map."""
    size = len(source["members"])
    final = np.arange(SLOTS) < size
    active = np.zeros((SLOTS, 3), bool)
    active[:size] = ~np.asarray(source["locked_axes"], bool)
    _, projector = chart(source, final, active, scales)
    rank = int(np.rint(np.trace(projector)))
    _, noise = matched_inputs(source, seed, count, first_slot, device)
    motions = (noise.cpu().numpy().reshape(count, -1) @ projector.T).reshape(count, SLOTS, 3)
    norm = np.linalg.norm(motions.reshape(count, -1), axis=1)
    targets = [prior.draw(source["power_mode"], rank, [*seed, first_slot + index]) for index in range(count)]
    lengths = np.array([target[0] for target in targets])
    multiplier = np.divide(lengths, norm, out=np.zeros_like(lengths), where=norm > 0.)
    records = projected_draws(source, hard, scales, motions * multiplier[:, None, None], first_slot=first_slot)
    for record, target in zip(records, targets, strict=True):
        record.update(prior_norm=target[0], prior_group=target[1], nfe=0)
    return records


@dataclass
class ThermalFeedbackService:
    """Use the same corrector for conditioned, wrong-request and non-neural draws."""

    generator: object
    linear: object
    prior: BlindMotionPrior
    correction_scales: np.ndarray
    device: torch.device

    def draw(self, scene, request, policy, seed, slots):
        first, count = slots[0], len(slots)
        if tuple(slots) != tuple(range(first, first + count)):
            raise ValueError("Thermal batches require consecutive global proposal slots")
        if policy == DIRECT:
            return self.generator.direct(scene.snapshot, request, scene.contrast, scene.projected,
                                         first_slot=first, count=count)
        if policy == LINEAR:
            record = self.linear.draw(scene.snapshot, request.hard, seed=seed, count=count, trace=True,
                                      slot_offset=first, keep_inventory=True, correct=False)
            record["draws"][0]["linear_batch_work"] = dict(
                source_response_evaluations=record["source_response_evaluations"],
                source_jacobian_evaluations=record["source_response_evaluations"] - 1,
                derivative_cache_sites=record["source_derivative_sites"],
                timing_seconds=record["timing_seconds"],
            )
            return record["draws"]
        if policy == BLIND:
            return blind_draws(scene.snapshot.source, request.hard, self.correction_scales, self.prior,
                               seed, count, first, self.device)
        records = self.generator.draw(scene.snapshot, request, scene.contrast, seed=seed, count=count,
                                      first_slot=first, trace=True, projected_values=scene.projected)
        for record in records:
            record["nfe"] = FLOW_EVALUATIONS
        return records

    def correct(self, scene, request, policy, draws, *, timing=None):
        if policy == LINEAR:
            proposal_scales = self.linear.normalization["coordinate_scales"]
        elif policy == BLIND:
            proposal_scales = self.correction_scales
        else:
            proposal_scales = self.generator.normalization["coordinate_scales"]
        return complete_draws(scene.snapshot, request.hard, self.correction_scales, self.linear.guidance, draws,
                              proposal_scales=proposal_scales, timing=timing)

    def run(self, start, initial_read, goal, opposite, policy, seed, observe, *,
            sample_batch=None, correct_batch=None, **callbacks):
        if policy not in POLICIES or (policy == EXCHANGED and opposite is None):
            raise ValueError("A feedback policy requires its assigned original goal")

        # Each independent search pays for its own first observation and
        # predictions. Later draws within this search can reuse both.
        if policy == LINEAR:
            self.linear.clear_cache()
        elif policy != BLIND:
            self.generator.clear_cache()

        def sample(parent, request, slots):
            inner = opposite.compile(initial_read.scene.observation, parent.observation) if policy == EXCHANGED else request
            return self.draw(parent.read.scene, inner, policy, seed, slots)

        def correct(parent, request, proposals):
            return self.correct(parent.read.scene, request, policy, proposals)

        return run_field_feedback(
            start, goal, identify=identify_thermal_state, observe=observe, initial_read=initial_read,
            sample_batch=sample if sample_batch is None else sample_batch,
            correct_batch=correct if correct_batch is None else correct_batch,
            realize=lambda parent, request, action: realized_thermal_state(parent, action),
            budget=6, draws_per_round=2, fixed_prefix=True, repeat_initial=policy == RESTARTS,
            compile_request=lambda aim, initial, parent: aim.compile(initial, parent),
            evaluate=lambda aim, initial, candidate: aim.evaluate(initial, candidate), **callbacks,
        )
