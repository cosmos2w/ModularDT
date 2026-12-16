"""Conditional straight-path training with optional detached teacher targets."""

from collections.abc import Callable
from dataclasses import dataclass

import torch
from torch import Tensor

from ..models.rectified_flow import flow_interpolation
from .batches import align_slots
from .local_network import LocalAssemblyNetwork, LocalPrediction
from .local_types import LocalInitial, LocalPublic, clamp_fields, clamp_members, normalized_measure


@dataclass(frozen=True)
class LocalBatch:
    public: LocalPublic
    initial: LocalInitial
    target_members: Tensor
    target_fields: Tensor
    field_valid: Tensor
    time: Tensor
    state_weight: Tensor
    teacher_context: Tensor | None = None
    context_valid: Tensor | None = None
    context_variable: Tensor | None = None
    teacher_incidence: Tensor | None = None
    teacher_strength: Tensor | None = None
    teacher_valid: Tensor | None = None
    original_member_ids: Tensor | None = None
    base_center_trials: Tensor | None = None
    base_attribute_trials: Tensor | None = None

    def to(self, device):
        item = {name: value.to(device) if value is not None else None for name, value in vars(self).items()}
        return type(self)(**item)


def align_local_slots(
    base_positions: Tensor, target_positions: Tensor, exchangeable_groups: Tensor | None, active: Tensor
) -> Tensor:
    """Match physical positions in common length units and return target-slot indices."""
    movable = active if exchangeable_groups is None else active & (exchangeable_groups >= 0)
    groups = None if exchangeable_groups is None else exchangeable_groups.cpu()
    order = align_slots(base_positions.cpu(), target_positions.cpu(), movable.cpu(), groups)
    return order.to(base_positions.device)


def interpolate_local(batch: LocalBatch) -> tuple[LocalInitial, LocalInitial]:
    """Construct the joint flow path while clamping every supplied entry."""
    public = batch.public
    clean_members = clamp_members(public, batch.target_members)
    base_members = clamp_members(public, batch.initial.members)
    members, member_target, _, _ = flow_interpolation(clean_members, noise=base_members, time=batch.time)
    clean_fields = clamp_fields(public, batch.target_fields.masked_fill(~batch.field_valid, 0))
    base_fields = clamp_fields(public, batch.initial.fields)
    fields, field_target, _, _ = flow_interpolation(clean_fields, noise=base_fields, time=batch.time)
    state = LocalInitial(clamp_members(public, members), clamp_fields(public, fields))
    return state, LocalInitial(member_target, field_target)


def _masked_mean(values: Tensor, weight: Tensor, dim) -> tuple[Tensor, Tensor]:
    mass = weight.sum(dim=dim)
    present = mass > 0
    mean = (values * weight).sum(dim=dim) / mass.masked_fill(~present, 1)
    return mean, present


def _context_loss(
    batch: LocalBatch, prediction: LocalPrediction, context_dims: tuple[int, ...], measure: Tensor
) -> tuple[Tensor, Tensor]:
    target, valid, variable = batch.teacher_context, batch.context_valid, batch.context_variable
    if prediction.context is None or target is None or valid is None or variable is None:
        raise ValueError("Context supervision requires a projection and all context labels and masks")
    if valid.ndim == 2:
        valid = valid[..., None].expand(-1, -1, len(context_dims))
    if target.shape != prediction.context.shape or valid.shape != (*measure.shape, len(context_dims)):
        raise ValueError("Context labels and valid locations must follow the declared block shapes")
    if variable.shape != (sum(context_dims),):
        raise ValueError("The context channel mask must follow the declared concatenated block widths")

    residual = prediction.context - target.detach()
    block_losses, present = [], []
    blocks = residual.split(context_dims, dim=-1)
    channels = variable.split(context_dims)
    for block, mask, locations in zip(blocks, channels, valid.unbind(dim=-1), strict=True):
        eligible = locations[..., None] & mask & (measure > 0)[..., None]
        error = block.masked_fill(~eligible, 0).square()
        loss, found = _masked_mean(error, measure[..., None] * eligible, dim=(1, 2))
        block_losses.append(loss)
        present.append(found)
    return torch.stack(block_losses, dim=-1).mean(dim=-1), torch.stack(present, dim=-1)


def _member_loss(batch: LocalBatch, prediction: LocalPrediction, measure: Tensor) -> tuple[Tensor, Tensor]:
    target_share, target_strength, valid = batch.teacher_incidence, batch.teacher_strength, batch.teacher_valid
    if target_share is None or target_strength is None or valid is None:
        raise ValueError("Member supervision requires aligned shares, both role strengths and valid locations")
    if target_share.shape != prediction.assignment.shape or target_strength.shape != prediction.strength.shape:
        raise ValueError("Teacher reads must match the applied query and member slots")
    if valid.shape != measure.shape:
        raise ValueError("Teacher valid locations must match public query slots")

    valid = valid & (measure > 0)
    strength = target_strength.detach().masked_fill(~valid[..., None], 0)
    positive = strength[..., 0] > 0
    eligible = valid & positive & (batch.public.active.sum(dim=1, keepdim=True) > 1)
    aligned = eligible[..., None] & batch.public.active[:, None, :]
    shares = target_share.detach().masked_fill(~aligned, 0)
    divergence = (torch.xlogy(shares, shares) - shares * prediction.log_assignment).sum(dim=-1)
    conditional, _ = _masked_mean(divergence, measure * strength[..., 0] * eligible, dim=1)
    role_error = (prediction.strength - strength).masked_fill(~valid[..., None], 0).square().sum(dim=-1)
    strength_loss, present = _masked_mean(role_error, measure * valid, dim=1)
    return conditional + 0.25 * strength_loss, present


def local_losses(
    model: LocalAssemblyNetwork,
    batch: LocalBatch,
    geometry_penalty: Callable[[Tensor, LocalPublic], Tensor],
    *,
    context_weight: float = 0.0,
    member_weight: float = 0.0,
) -> dict[str, Tensor]:
    """Return per-state losses with fixed membership weights and no batch renormalization."""
    public = batch.public
    state, target = interpolate_local(batch)
    prediction = model(public, state.members, state.fields, batch.time, project_context=bool(context_weight))
    spatial = model.spec.spatial_dim
    free = public.active[..., None] & public.free
    squared = (prediction.member_velocity - target.members).square()
    position, position_present = _masked_mean(squared[..., :spatial], free[..., :spatial], dim=(1, 2))
    attribute, attribute_present = _masked_mean(squared[..., spatial:], free[..., spatial:], dim=(1, 2))
    design = 0.5 * (position + attribute)

    measure = normalized_measure(public.measure)
    free_fields = batch.field_valid & ~public.observed & (measure > 0)[..., None]
    physical = (prediction.field_velocity - target.fields).masked_fill(~free_fields, 0).square()
    by_channel, channels_present = _masked_mean(physical, measure[..., None] * free_fields, dim=1)
    field, field_present = _masked_mean(by_channel, channels_present, dim=1)

    time_squared = batch.time.square()
    provisional = clamp_members(public, state.members + (1.0 - batch.time[:, None, None]) * prediction.member_velocity)
    violation = geometry_penalty(provisional, public)
    if violation.shape != batch.time.shape:
        raise ValueError("Geometry must return one normalized violation per state")
    geometry = time_squared * violation.clamp_min(0).square()

    context = member = torch.zeros_like(design)
    context_present = member_present = torch.zeros_like(field_present)
    if context_weight:
        context, blocks_present = _context_loss(batch, prediction, model.spec.context_dims, measure)
        context = time_squared * context
        context_present = blocks_present.any(dim=-1)
    if member_weight:
        member, member_present = _member_loss(batch, prediction, measure)
        member = time_squared * member

    state_weight = batch.state_weight.detach()
    if state_weight.shape != design.shape:
        raise ValueError("State weights must contain one fixed weight per state")
    design = design * state_weight
    field = field * state_weight
    geometry = geometry * state_weight
    context = context * state_weight
    member = member * state_weight
    common = design + 0.5 * field + 0.1 * geometry
    total = common + context_weight * context + member_weight * member
    return {
        "total": total,
        "common": common,
        "design": design,
        "field": field,
        "geometry": geometry,
        "context": context,
        "member": member,
        "position_missing": ~position_present,
        "attribute_missing": ~attribute_present,
        "design_missing": ~(position_present | attribute_present),
        "field_missing": ~field_present,
        "context_missing": ~context_present,
        "member_missing": ~member_present,
    }
