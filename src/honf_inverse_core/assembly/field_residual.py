"""Supervise a response correction using physical alternatives at one common parent."""

from dataclasses import dataclass

import torch
from torch.nn import functional as F

from .field_effect_batch import EffectSites
from .field_response_supervision import response_projections


@dataclass(frozen=True)
class ResidualBatch:
    sites: EffectSites
    actions: torch.Tensor
    base: torch.Tensor
    observed: torch.Tensor
    valid: torch.Tensor
    quadrature: torch.Tensor
    operators: torch.Tensor
    joint: torch.Tensor
    allowance: torch.Tensor | None = None


def residual_terms():
    return {f'{fidelity}_{name}': coefficient * weight / 1.2
            for fidelity, coefficient in [('measured', 1.), ('weak', .2)]
            for name, weight in [('parent', 1.), ('anchor', 1.), ('rows', .5), ('joint', .25)]}


def _penalty(error, target, weight, allowance=None):
    """Normalize on available observations before applying any confidence penalty."""
    dims = tuple(range(1, error.ndim))
    total = weight.sum(dims)
    if allowance is not None:
        confidence = (1. - allowance / target.abs().clamp_min(1.e-12)).clamp_min(0.)
        weight = weight * confidence
    loss = F.huber_loss(error, torch.zeros_like(error), reduction='none')
    return (loss * weight).sum(dims) / total.clamp_min(1.e-20), weight.sum(dims) > 0.


def residual_losses(residual, batch):
    """Rows are fixed linear measurements of standardized physical *field* changes.

    The first offer is the anchor. A controlled triplet uses its first two
    offers as the singles and its third as their physical composition.
    No request or predicted ranking enters the correction network.
    """
    valid, actual = batch.valid, batch.observed
    if (residual.ndim != 4 or residual.shape != actual.shape or residual.shape != valid.shape
            or residual.shape != batch.base.shape or residual.shape[1] != 3):
        raise ValueError("Expected three padded alternatives on the same sites and fields")
    target = torch.where(valid, actual, 0.)
    error = torch.where(valid, batch.base + residual - target, 0.)
    weight = batch.quadrature[:, None, :, None]
    allowance = batch.allowance
    if allowance is not None:
        allowance = allowance[:, None, None, :] if allowance.ndim == 2 else allowance[:, :, None, :]
        allowance = allowance.expand(-1, target.shape[1], -1, -1)
    result = {'parent': _penalty(error, target, weight * valid, allowance)}
    paired = valid[:, 1:] & valid[:, :1]
    result['anchor'] = _penalty(error[:, 1:] - error[:, :1], target[:, 1:] - target[:, :1],
                                weight * paired, None if allowance is None else allowance[:, 1:] + allowance[:, :1])

    requested = batch.operators.ne(0).any(-1, keepdim=True)
    values, seen = response_projections(target, valid, batch.operators, requested)
    projected, _ = response_projections(error, valid, batch.operators, requested)
    row_floor = None if allowance is None else allowance * batch.operators.abs().sum(-1)[:, None, :, None]
    single, one = _penalty(projected, values, seen.to(error), row_floor)
    contrast, two = _penalty(projected[:, 1:] - projected[:, :1], values[:, 1:] - values[:, :1],
                             (seen[:, 1:] & seen[:, :1]).to(error),
                             None if row_floor is None else row_floor[:, 1:] + row_floor[:, :1])
    result['rows'] = .5 * (single + contrast), one | two
    joint = valid.all(1) & batch.joint[:, None, None]
    result['joint'] = _penalty(error[:, 2] - error[:, 0] - error[:, 1],
                               target[:, 2] - target[:, 0] - target[:, 1], weight[:, 0] * joint)
    return result
