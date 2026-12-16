"""Straight-path flow matching for constrained direct and revision examples."""

from collections.abc import Callable
from dataclasses import replace

import torch
from torch import Tensor

from .constrained_network import ConstrainedNetwork
from .constrained_types import ConstrainedBatch
from .local_objective import _masked_mean, interpolate_local
from .local_types import LocalInitial, LocalPublic, clamp_members, normalized_measure


def interpolate_constrained(batch: ConstrainedBatch) -> tuple[LocalInitial, LocalInitial]:
    """Use the supplied revision layout and keep the shared Gaussian field base."""
    base_members = torch.where(batch.source.revision[:, None, None], batch.source.members, batch.initial.members)
    initial = LocalInitial(base_members.detach(), batch.initial.fields)
    return interpolate_local(replace(batch, initial=initial))


def _field_velocity_loss(error: Tensor, free: Tensor, measure: Tensor) -> Tensor:
    squared = error.masked_fill(~free, 0).square()
    by_channel, present = _masked_mean(squared, measure[..., None] * free, dim=1)
    loss, _ = _masked_mean(by_channel, present, dim=1)
    return loss


def constrained_losses(
    model: ConstrainedNetwork,
    batch: ConstrainedBatch,
    geometry_penalty: Callable[[Tensor, LocalPublic], Tensor],
) -> dict[str, Tensor]:
    """Return per-example components with their fixed stream weights applied."""
    public = batch.public
    state, target = interpolate_constrained(batch)
    prediction = model(public, state.members, state.fields, batch.time, batch.demand, batch.source)
    spatial = model.spec.spatial_dim
    free = public.active[..., None] & public.free
    squared = (prediction.member_velocity - target.members).masked_fill(~free, 0).square()
    position, _ = _masked_mean(squared[..., :spatial], free[..., :spatial], dim=(1, 2))
    attribute, _ = _masked_mean(squared[..., spatial:], free[..., spatial:], dim=(1, 2))
    design = 0.5 * (position + attribute)

    measure = normalized_measure(public.measure)
    free_fields = batch.field_valid & ~public.observed & (measure > 0)[..., None]
    field = _field_velocity_loss(prediction.field_velocity - target.fields, free_fields, measure)
    early = _field_velocity_loss(prediction.early_field_velocity - target.fields, free_fields, measure)

    provisional = clamp_members(public, state.members + (1 - batch.time[:, None, None]) * prediction.member_velocity)
    violation = geometry_penalty(provisional, public)
    if violation.shape != batch.time.shape:
        raise ValueError("Geometry must return one normalized violation per state")
    geometry = batch.time.square() * violation.clamp_min(0).square()

    weight = batch.state_weight.detach()
    if weight.shape != design.shape:
        raise ValueError("State weights must contain one fixed weight per state")
    design = design * weight
    field = field * weight
    geometry = geometry * weight
    early = early * weight
    total = design + 0.5 * field + 0.1 * geometry + 0.1 * early
    return {"total": total, "design": design, "field": field, "geometry": geometry, "early": early}
