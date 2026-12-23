"""Private conditional velocity targets for paired field requests."""

from dataclasses import dataclass
from typing import NamedTuple

import torch
from torch.nn.functional import one_hot

from .joint_network import project


@dataclass(frozen=True)
class PairedBridgeDraws:
    time: torch.Tensor
    uniforms: torch.Tensor
    oriented_probabilities: torch.Tensor | None = None
    neutral: torch.Tensor | None = None


class BridgeTargets(NamedTuple):
    state: torch.Tensor
    difference: torch.Tensor
    overlap: torch.Tensor
    oriented_energy: torch.Tensor


def sampled_action_indices(law, uniforms):
    """Inverse CDF of a finite weighted law, retaining zero-mass padding."""
    cumulative = law.cumsum(-1, dtype=torch.float64)
    thresholds = uniforms.to(cumulative.dtype) * cumulative[..., -1:]
    return torch.searchsorted(cumulative, thresholds.contiguous(), right=True)


def normalized_bridge_laws(law):
    mass = law.sum(-1, keepdim=True)
    return law / torch.where(mass > 0, mass, 1.), mass


@torch.no_grad()
def bridge_targets(projector, rank, actions, probabilities, noise, draws, *, action_scale=None, scale_count=None):
    """Condition the two answer laws on the same Gaussian bridge state.

    Projectors come from the checked standardized scene chart. Projecting
    standard normal noise gives unit covariance in the projector's range.
    The Gaussian normalizer is common to both signs at a given time.
    """
    origin = project(projector, noise)
    if actions.shape[1] == 0:
        targets = BridgeTargets(origin, torch.zeros_like(origin),
                                origin.new_zeros(origin.shape[:2]), origin.new_zeros(origin.shape[:2]))
        if action_scale is not None:
            return targets, origin.new_zeros((*origin.shape[:2], 2, scale_count))
        return targets
    law = probabilities if draws.oriented_probabilities is None else draws.oriented_probabilities
    law, mass = normalized_bridge_laws(law)
    eligible = (mass[:, :, 0] > 0).all(-1) & (rank > 0)
    support = (law > 0).any(1)
    actions = project(projector, actions.masked_fill(~support[..., None, None], 0.))

    # Draw from the equal mixture. Scaling by the final cumulative mass keeps
    # trailing zero-mass entries out even when probabilities round in storage.
    indices = sampled_action_indices(law.mean(1), draws.uniforms).clamp_max(actions.shape[1] - 1)
    selected = actions.gather(1, indices[..., None, None].expand_as(origin))
    time = draws.time[:, None, None, None]
    scale = 1. - time
    state = scale * origin + time * selected
    state = torch.where(eligible[:, None, None, None], state, origin)

    residual = (state[:, :, None] - time[:, :, None] * actions[:, None]) / scale[:, :, None]
    log_scores = law[:, None].log() - .5 * residual.square().sum((-1, -2))[:, :, None]
    log_density = log_scores.logsumexp(-1)
    log_posterior = (log_scores - log_density[..., None]).masked_fill(~eligible[:, None, None, None], -torch.inf)
    posterior = log_posterior.exp()
    means = posterior @ actions.flatten(-2)[:, None]
    oriented = (means[:, :, 0] - means[:, :, 1]).reshape_as(origin) / scale
    energy = oriented.square().sum((-1, -2)) / rank.clamp_min(1)[:, None]
    log_ratio = log_density[:, :, 0] - log_density[:, :, 1]
    overlap = 2. * (-log_ratio.abs()).sigmoid()
    overlap = torch.where(draws.time[:, None] == 0, 1., overlap)
    overlap = torch.where(eligible[:, None], overlap, 0.)
    difference = oriented if draws.neutral is None else oriented.masked_fill(draws.neutral[:, None, None, None], 0.)
    targets = BridgeTargets(state, difference, overlap, energy)
    if action_scale is not None:
        # The same density weights that define the exact reference velocities
        # also give the class posterior, including exactly zero support.
        membership = one_hot(action_scale, scale_count).to(posterior)
        return targets, posterior @ membership[:, None]
    return targets
