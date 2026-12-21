"""Source-balanced flow matching and paired distribution comparison."""

from dataclasses import dataclass
from typing import NamedTuple

import torch

from .field_flow import integrate_field_flow
from .joint_network import project


FIELD_LOSS_NAMES = ("measured_flow", "measured_pair", "weak_flow", "weak_pair")
FIELD_LOSS_WEIGHTS = (1 / 1.2, .1 / 1.2, .2 / 1.2, .02 / 1.2)


@dataclass(frozen=True)
class FlowMatchingBatch:
    conditions: dict
    target: torch.Tensor
    noise: torch.Tensor
    time: torch.Tensor
    weak: torch.Tensor
    weight: torch.Tensor


@dataclass(frozen=True)
class PairedFieldBatch:
    conditions: dict
    actions: torch.Tensor
    probabilities: torch.Tensor
    noise: torch.Tensor
    weak: torch.Tensor
    weight: torch.Tensor


class FieldObjective(NamedTuple):
    total: torch.Tensor
    measured_flow: torch.Tensor
    measured_pair: torch.Tensor
    weak_flow: torch.Tensor
    weak_pair: torch.Tensor
    measured_discrepancy: torch.Tensor
    weak_discrepancy: torch.Tensor


def flow_matching(model, batch, target, noise, time):
    """One velocity loss for each eligible whole action from its own question."""
    context = model.encode(batch)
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


def paired_kernel_loss(proposals, actions, probabilities, rank):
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
    return signed, descriptive


def paired_comparison(model, batch):
    """Share each Gaussian draw across both requests and integrate twice per request."""
    noise = batch.noise.repeat_interleave(2, dim=0)
    sampled = integrate_field_flow(model, batch.conditions, noise)
    proposals = sampled.reshape(len(batch.noise), 2, 2, *sampled.shape[-2:]).transpose(1, 2)
    rank = batch.conditions["rank"][::2]
    return paired_kernel_loss(proposals, batch.actions, batch.probabilities, rank)


def _fidelity_reduce(values, batch, sources, *, measured_slots=1, weak_slots=1):
    values = values * batch.weight
    measured = torch.where(batch.weak, 0., values).sum() / (sources * measured_slots)
    weak = torch.where(batch.weak, values, 0.).sum() / (sources * weak_slots)
    return measured, weak


def field_edit_objective(model, flow, pairs, *, sources):
    """Apply question mass once, with fixed slot denominators and a visit mean."""
    if sources < 1:
        raise ValueError("The source-balanced loss requires at least one source visit")
    zero = next(model.parameters()).sum() * 0.
    measured_flow = weak_flow = measured_pair = weak_pair = measured_discrepancy = weak_discrepancy = zero
    if flow is not None:
        values = flow_matching(model, flow.conditions, flow.target, flow.noise, flow.time)
        measured_flow, weak_flow = _fidelity_reduce(values, flow, sources, measured_slots=8, weak_slots=4)
    if pairs is not None:
        signed, described = paired_comparison(model, pairs)
        measured_pair, weak_pair = _fidelity_reduce(signed, pairs, sources)
        measured_discrepancy, weak_discrepancy = _fidelity_reduce(described, pairs, sources)
    parts = (measured_flow, measured_pair, weak_flow, weak_pair)
    total = sum(value * weight for value, weight in zip(parts, FIELD_LOSS_WEIGHTS, strict=True))
    return FieldObjective(total, *parts, measured_discrepancy, weak_discrepancy)
