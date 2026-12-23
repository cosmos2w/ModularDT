"""Source-balanced flow matching and paired distribution comparison."""

from dataclasses import dataclass
from typing import NamedTuple

import torch

from .field_bridge import PairedBridgeDraws, bridge_targets
from .field_flow import integrate_field_flow
from .field_scale import posterior_velocity
from .joint_network import project


FIELD_LOSS_NAMES = ("measured_flow", "measured_pair", "weak_flow", "weak_pair")
FIELD_LOSS_WEIGHTS = (1 / 1.2, .1 / 1.2, .2 / 1.2, .02 / 1.2)
FIELD_VELOCITY_LOSS_NAMES = ("measured_velocity", "weak_velocity")
FIELD_VELOCITY_LOSS_WEIGHTS = (.1 / 1.2, .02 / 1.2)


@dataclass(frozen=True)
class FlowMatchingBatch:
    conditions: dict
    target: torch.Tensor
    noise: torch.Tensor
    time: torch.Tensor
    weak: torch.Tensor
    weight: torch.Tensor
    action_scale: torch.Tensor | None = None


@dataclass(frozen=True)
class PairedFieldBatch:
    conditions: dict
    actions: torch.Tensor
    probabilities: torch.Tensor
    noise: torch.Tensor
    weak: torch.Tensor
    weight: torch.Tensor
    bridge: PairedBridgeDraws | None = None
    kinds: tuple[str | None, ...] = ()
    action_scale: torch.Tensor | None = None
    control_only: torch.Tensor | None = None
    scale_uniforms: torch.Tensor | None = None


class FieldObjective(NamedTuple):
    total: torch.Tensor
    measured_flow: torch.Tensor
    measured_pair: torch.Tensor
    weak_flow: torch.Tensor
    weak_pair: torch.Tensor
    measured_discrepancy: torch.Tensor
    weak_discrepancy: torch.Tensor


class FieldVelocityObjective(NamedTuple):
    total: torch.Tensor
    measured_flow: torch.Tensor
    measured_pair: torch.Tensor
    weak_flow: torch.Tensor
    weak_pair: torch.Tensor
    measured_discrepancy: torch.Tensor
    weak_discrepancy: torch.Tensor
    measured_velocity: torch.Tensor
    weak_velocity: torch.Tensor
    pair_diagnostics: dict[str, torch.Tensor]


def flow_matching(model, batch, target, noise, time, *, action_scale=None):
    """One velocity loss for each eligible whole action from its own question."""
    context = model.encode(batch)
    if action_scale is not None:
        context = model.condition_rollout_scale(context, action_scale)
    origin = project(context.projector, noise)
    velocity = project(context.projector, target) - origin
    state = origin + time[:, None, None] * velocity
    estimated = model.velocity(context, state, time)
    return (estimated - velocity).square().sum((1, 2)) / batch["rank"].clamp_min(1)


def _kernel(first, second, rank):
    first, second = first.flatten(-2), second.flatten(-2)
    distance_sq = (first.square().sum(-1)[..., None] + second.square().sum(-1)[..., None, :]
                   - 2 * (first @ second.transpose(-1, -2))).clamp_min(0.)
    distance_sq = distance_sq / rank.clamp_min(1)[:, None, None]
    return (torch.exp(-8 * distance_sq) + torch.exp(-.5 * distance_sq)
            + torch.exp(-distance_sq / 32)) / 3


def _contraction(left, kernel, right):
    return (left[:, None] @ kernel @ right[..., None])[:, 0, 0]


def paired_kernel_loss(proposals, actions, probabilities, rank, *, return_parts=False):
    """Two independent matched draws estimate the discrepancy of distribution changes.

    Proposals have axes [comparison, draw, request, owner, coordinate]. Both
    probability lists use the same support [comparison, action, owner, coordinate].
    """
    proposal_one, proposal_two = proposals.unbind(1)
    target_delta = probabilities[:, 0] - probabilities[:, 1]
    unit_signs = proposal_one.new_tensor([1., -1.]).expand(len(proposal_one), -1)
    target = _contraction(target_delta, _kernel(actions, actions, rank), target_delta)
    correction_one = _contraction(unit_signs, _kernel(proposal_one, actions, rank), target_delta)
    correction_two = _contraction(unit_signs, _kernel(proposal_two, actions, rank), target_delta)
    cross = _contraction(unit_signs, _kernel(proposal_one, proposal_two, rank), unit_signs)
    signed = cross - correction_one - correction_two + target
    # The discrepancy of the empirical mean of the two draws is descriptive.
    # Unlike the cross term above, its expectation includes sampling variance.
    with torch.no_grad():
        diagonal_one = _contraction(unit_signs, _kernel(proposal_one, proposal_one, rank), unit_signs)
        diagonal_two = _contraction(unit_signs, _kernel(proposal_two, proposal_two, rank), unit_signs)
        descriptive = ((diagonal_one + diagonal_two + 2 * cross) / 4
                       - correction_one - correction_two + target).clamp_min(0.)
    if return_parts:
        return signed, descriptive, dict(kernel_target=target, kernel_generated=cross,
                                         kernel_cross=correction_one + correction_two)
    return signed, descriptive


def paired_comparison(model, batch, *, context=None, return_parts=False):
    """Share each Gaussian draw across both requests and integrate twice per request."""
    noise = batch.noise.repeat_interleave(2, dim=0)
    if batch.scale_uniforms is not None:
        context = model.encode(batch.conditions) if context is None else context
        scale = model.sample_rollout_scale(context, batch.scale_uniforms.repeat_interleave(2, dim=0))
        context = model.condition_rollout_scale(context, scale)
    sampled = integrate_field_flow(model, batch.conditions if context is None else context, noise)
    proposals = sampled.reshape(len(batch.noise), 2, 2, *sampled.shape[-2:]).transpose(1, 2)
    rank = batch.conditions["rank"][::2]
    return paired_kernel_loss(proposals, batch.actions, batch.probabilities, rank, return_parts=return_parts)


def _paired_velocity(model, batch, context, *, return_parts, return_work=False):
    draws = batch.bridge
    if draws is None:
        raise ValueError("Paired velocity requires the private source-aligned bridge draws")
    rank = batch.conditions["rank"][::2]
    args = context.projector[::2], rank, batch.actions, batch.probabilities, batch.noise, draws
    work = 0
    if batch.action_scale is None:
        targets = bridge_targets(*args)
    else:
        targets, posterior = bridge_targets(*args, action_scale=batch.action_scale, scale_count=len(model.scale_classes))
        posterior = posterior.transpose(1, 2).flatten(0, 1)
    common_state = targets.state.repeat_interleave(2, dim=0)
    time = draws.time.detach().repeat_interleave(2)
    if batch.action_scale is None:
        estimated = model.velocity(context, common_state, time)
    else:
        estimated, work = posterior_velocity(model, context, common_state, time, posterior)
    contrast = estimated[::2] - estimated[1::2]
    divisor = rank.clamp_min(1)[:, None]
    squared_error = (contrast - targets.difference).square().sum((-1, -2)) / divisor
    loss = (targets.overlap * squared_error / (.01 + targets.oriented_energy)).mean(1)
    metrics = {}
    if return_parts:
        reference_energy = targets.difference.square().sum((-1, -2)) / divisor
        predicted_energy = contrast.square().sum((-1, -2)) / divisor
        metrics = dict(velocity_loss=loss, velocity_overlap=targets.overlap.mean(1),
                       velocity_oriented_target_sq=targets.oriented_energy.mean(1),
                       velocity_reference_sq=reference_energy.mean(1), velocity_predicted_sq=predicted_energy.mean(1))
    return (loss, metrics, work) if return_work else (loss, metrics)


def _pair_diagnostics(batch, sources, metrics):
    metrics = dict(pair_mass=torch.ones_like(batch.weight), **metrics)
    values = torch.stack(tuple(metrics.values()), -1) * batch.weight[:, None]
    kinds = batch.kinds or (None,) * len(batch.weight)
    results = {}
    for kind in ("hard_reversal", "preference", None):
        family = torch.tensor([name == kind for name in kinds], device=batch.weak.device)
        for fidelity, is_weak in (("measured", False), ("weak", True)):
            active = family & (batch.weak == is_weak)
            reduced = torch.where(active[:, None], values, 0.).sum(0) / sources
            prefix = f"{fidelity}_{kind or 'unspecified'}"
            results.update({f"{prefix}_{name}": value for name, value in zip(metrics, reduced.unbind(), strict=True)})
    return results


def _fidelity_reduce(values, batch, sources, *, measured_slots=1, weak_slots=1):
    values = values * batch.weight
    measured = torch.where(batch.weak, 0., values).sum() / (sources * measured_slots)
    weak = torch.where(batch.weak, values, 0.).sum() / (sources * weak_slots)
    return measured, weak


def field_edit_objective(model, flow, pairs, *, sources, paired_velocity=False, pair_diagnostics=False,
                         velocity_weights=None):
    """Apply question mass once, with fixed slot denominators and a visit mean."""
    if sources < 1:
        raise ValueError("The source-balanced loss requires at least one source visit")
    zero = next(model.parameters()).sum() * 0.
    measured_flow = weak_flow = measured_pair = weak_pair = measured_discrepancy = weak_discrepancy = zero
    measured_velocity = weak_velocity = zero
    diagnostics = {}
    if flow is not None:
        values = flow_matching(model, flow.conditions, flow.target, flow.noise, flow.time, action_scale=flow.action_scale)
        measured_flow, weak_flow = _fidelity_reduce(values, flow, sources, measured_slots=8, weak_slots=4)
    if pairs is not None:
        context = model.encode(pairs.conditions) if paired_velocity else None
        components = paired_comparison(model, pairs, context=context, return_parts=pair_diagnostics)
        signed, described = components[:2]
        measured_pair, weak_pair = _fidelity_reduce(signed, pairs, sources)
        measured_discrepancy, weak_discrepancy = _fidelity_reduce(described, pairs, sources)
        velocity_metrics = {}
        if paired_velocity:
            velocities, velocity_metrics = _paired_velocity(model, pairs, context, return_parts=pair_diagnostics)
            measured_velocity, weak_velocity = _fidelity_reduce(velocities, pairs, sources)
        if pair_diagnostics:
            diagnostics = _pair_diagnostics(pairs, sources, {**components[2], **velocity_metrics})
    parts = (measured_flow, measured_pair, weak_flow, weak_pair)
    total = sum(value * weight for value, weight in zip(parts, FIELD_LOSS_WEIGHTS, strict=True))
    if not (paired_velocity or pair_diagnostics):
        return FieldObjective(total, *parts, measured_discrepancy, weak_discrepancy)
    if paired_velocity:
        weights = FIELD_VELOCITY_LOSS_WEIGHTS if velocity_weights is None else velocity_weights
        for value, weight in zip((measured_velocity, weak_velocity), weights, strict=True):
            total = total + value * weight
    return FieldVelocityObjective(total, *parts, measured_discrepancy, weak_discrepancy,
                                  measured_velocity, weak_velocity, diagnostics)
