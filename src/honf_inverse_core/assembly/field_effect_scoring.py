"""Private supervision and evaluation for offered structural edits."""

from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .field_bank import (
    FieldAlternative, FieldExampleJoin, _discrepancy_bounds, _interval_pass, _preference_basis,
)
from .inventory_network import mlp


class KnownEditScorer(nn.Module):
    """A direct baseline using request-conditioned parent tokens and offered actions."""

    def __init__(self, width, axes):
        super().__init__()
        self.edit = mlp(width + 2 * axes, width, width)
        self.score = mlp(2 * width, width, 1)

    def forward(self, context, actions):
        if actions.ndim != 4 or actions.shape[2:] != context.free.shape[1:]:
            raise ValueError("Expected standardized actions with shape [request, action, member, axis]")
        batch, offered, owners, _ = actions.shape
        valid = context.member_valid[..., None]
        count = valid.sum(1).clamp_min(1)
        parent = (context.members * valid).sum(1) / count
        members = context.members[:, None].expand(batch, offered, owners, -1)
        allowed = context.free[:, None].expand_as(actions)
        coordinates = torch.where(allowed, actions, 0.)
        tokens = self.edit(torch.cat((members, coordinates.asinh(), allowed), -1))
        action = (tokens * valid[:, None]).sum(2) / count[:, None]
        return self.score(torch.cat((parent[:, None].expand_as(action), action), -1)).squeeze(-1)


def known_edit_order_loss(scores, votes, owner_index=None):
    """Average vote-weighted logistic losses within requests, then within owners."""
    if scores.ndim != 2 or votes.shape != (*scores.shape, scores.shape[-1]):
        raise ValueError("Expected scores [request, action] and directed votes [request, action, action]")
    weights = votes.clamp_min(0.)
    total = weights.sum((-1, -2))
    weight = torch.where(total > 0., total, 1.)
    delta = scores[:, None, :] - scores[:, :, None]
    losses = F.softplus(torch.where(weights > 0., delta, 0.)) * weights
    per_request = losses.sum((-1, -2)) / weight
    observed = total > 0.
    if owner_index is None:
        return per_request.sum() / observed.sum().clamp_min(1)
    if owner_index.shape != (len(scores),):
        raise ValueError("Expected one parent index for each request")
    parents, members = torch.unique(owner_index, return_inverse=True)
    owner_losses = per_request.new_zeros(len(parents)).index_add(0, members, per_request)
    owner_count = owner_losses.new_zeros(len(parents)).index_add(0, members, observed.to(owner_losses))
    return (owner_losses / owner_count.clamp_min(1)).sum() / (owner_count > 0.).sum().clamp_min(1)


class FiniteEffectLoss(NamedTuple):
    absolute: torch.Tensor
    contrast: torch.Tensor
    total: torch.Tensor


def finite_effect_loss(prediction, changes, valid, weights, *, action_valid=None, spatial_contrast=False):
    """Reduce standardized Huber errors by site measure then channel within each parent.

    Returns one loss per source (including zeros for empty slots). Call separately
    by fidelity so the experiment can retain its fixed source denominators.
    """
    if prediction.ndim != 4 or prediction.shape != changes.shape or changes.shape != valid.shape:
        raise ValueError("Expected predictions, labels and masks [parent, action, site, factor]")
    batch, actions, sites, _ = prediction.shape
    if weights.shape != (batch, sites):
        raise ValueError("Expected one sampling-adjusted measure per parent and site")
    if action_valid is not None:
        if action_valid.shape != (batch, actions):
            raise ValueError("Expected one availability flag per action")
        valid = valid & action_valid[:, :, None, None]
    error = torch.where(valid, prediction - changes, 0.)

    def reduce(delta, available):
        measure = weights[:, None, :, None] * available
        support = measure.sum((1, 2))
        cost = (F.huber_loss(delta, torch.zeros_like(delta), reduction="none") * measure).sum((1, 2))
        cost = cost / torch.where(support > 0., support, 1.)
        return cost.sum(-1) / (support > 0.).sum(-1).clamp_min(1)

    absolute = reduce(error, valid)
    first, second = torch.triu_indices(actions, actions, offset=1, device=prediction.device)
    paired_valid = valid[:, first] & valid[:, second]
    pair_error = error[:, first] - error[:, second]
    if spatial_contrast:
        # Compare spatial structure within each pair, using only their common support.
        # The absolute branch and the measure-weighted reduction across pairs stay fixed.
        measure = weights[:, None, :, None] * paired_valid
        mass = measure.sum(2, keepdim=True)
        quadrature = measure / torch.where(mass > 0, mass, 1.)

        def centered(values):
            finite = torch.where(paired_valid, values, 0.)
            return finite - (finite * quadrature).sum(2, keepdim=True)

        target = centered(changes[:, first] - changes[:, second])
        rms = (target.square() * quadrature).sum(2, keepdim=True).sqrt().clamp_min(.1)
        pair_error = centered(pair_error) / rms
    contrast = reduce(pair_error, paired_valid)
    return FiniteEffectLoss(absolute, contrast, absolute + .5 * contrast)


@dataclass(frozen=True, slots=True)
class OfferedEditScores:
    """Raw physical scoring for all offered actions, before selection."""

    scores: np.ndarray
    eligible: np.ndarray
    hard_known: np.ndarray
    preference_known: np.ndarray


def score_effect_predictions(observation, request, changes, valid, *, field_scale=1., eligible=None):
    """Apply the existing outer rows and discrepancy to predicted standardized effects.

    Pass the same changes to every request. The optional adapter eligibility mask
    defines known physical action admissibility independently of predicted fields.
    An unavailable component yields a missing score or hard decision.
    """
    changes = np.asarray(changes, dtype=float) * np.asarray(field_scale, dtype=float)
    valid = np.asarray(valid, dtype=bool)
    if (changes.ndim != 3 or changes.shape != valid.shape
            or changes.shape[1:] != observation.values.shape):
        raise ValueError("Expected one predicted field change and availability mask per offered edit")
    common = valid & observation.valid
    children = observation.values + np.where(common, changes, 0.)
    alternatives = tuple(
        FieldAlternative(i, values, mask, ("offered",), False)
        for i, (values, mask) in enumerate(zip(children, common, strict=True))
    )
    joined = FieldExampleJoin(observation, alternatives)
    levels, _, _ = joined.row_scores(request)
    hard_known = np.isfinite(levels).all(1)
    admissible = hard_known & _interval_pass(request.hard.rows, levels, levels) & (not request.hard.impossible)
    if eligible is not None:
        eligible = np.asarray(eligible, dtype=bool)
        if eligible.shape != admissible.shape:
            raise ValueError("Expected one adapter eligibility flag per offered edit")
        admissible &= eligible
    preference_known = np.ones(len(changes), bool)
    components = 0
    for preference in request.preferences:
        for weights, _ in _preference_basis(preference, observation):
            support = np.asarray(preference.sites)[np.abs(weights) > 1.e-14]
            preference_known &= common[:, support, preference.factor].all(1)
            components += 1
    scores = np.full(len(changes), np.nan)
    indices = np.flatnonzero(preference_known)
    if components and len(indices):
        bounds = _discrepancy_bounds(changes, common, indices, request, observation, None, ())
        scores[indices] = -bounds[1]
    return OfferedEditScores(scores, admissible, hard_known, preference_known & (components > 0))
