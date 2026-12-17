"""Matched action objectives over the same measured state and candidate collections."""

import torch
from torch.nn import functional as F

from .action_network import (
    IMMEDIATE_PROPOSER,
    INTERVAL_RANKER,
    MOTION_SCALE,
    PROPOSER_CONFIGURATIONS,
    SCORER_CONFIGURATIONS,
)


def _candidate_means(values, weights):
    """Average eligible candidates within states, and count states with evidence."""
    evidence = weights.sum(dim=-1)
    normalizer = evidence.clamp_min(torch.finfo(values.dtype).eps)
    count = (evidence > 0).sum()
    return ((values * weights).sum(dim=-1) / normalizer).sum() / count.clamp_min(1), count


def _scorer_losses(head, context, batch, configuration):
    scores = head(context, batch["motion"])
    error = F.smooth_l1_loss(scores, batch["immediate_gain"], reduction="none")
    immediate, immediate_count = _candidate_means(error, batch["immediate_known"])
    rank = immediate.new_zeros(())
    rank_count = immediate_count.new_zeros(())
    if configuration == INTERVAL_RANKER:
        order = batch["interval_order"]
        compared = order >= 0
        wins = compared[:, :, None] & compared[:, None, :] & (order[:, :, None] < order[:, None, :])
        difference = scores[:, :, None] - scores[:, None, :]
        rank, rank_count = _candidate_means(F.softplus(-difference).flatten(1), wins.flatten(1))
    return {
        "total": immediate + rank,
        "immediate_gain": immediate,
        "pairwise_rank": rank,
        "immediate_gain_examples": immediate_count,
        "pairwise_rank_examples": rank_count,
    }


def _proposer_losses(head, context, batch, configuration):
    target_kind = "immediate" if configuration == IMMEDIATE_PROPOSER else "continuation"
    target = batch[f"{target_kind}_useful"]
    known = batch[f"{target_kind}_utility_known"]
    weight = batch[f"{target_kind}_flow_weight"]
    radius = batch["radius"]
    exchange = batch["exchange"]
    motion = batch["motion"] / MOTION_SCALE
    if head.training:
        noise = torch.randn_like(motion)
        time = torch.rand_like(radius)
    else:
        noise = batch["flow_noise"]
        time = batch["flow_time"]
    allowed = head.allowed(context, exchange)
    noise = torch.where(allowed, noise, 0.0)
    target_motion = torch.where(allowed, motion, 0.0)
    time_axis = time[..., None, None]
    state = (1.0 - time_axis) * noise + time_axis * target_motion
    velocity = head.velocity(context, state, radius, exchange, time)
    error = (velocity - (target_motion - noise)).square().sum(dim=(-1, -2))
    error = error / allowed.sum(dim=(-1, -2)).clamp_min(1)
    flow, flow_count = _candidate_means(error, weight)
    logits = head.utility(context, motion, radius, exchange)
    error = F.binary_cross_entropy_with_logits(logits, target.to(logits.dtype), reduction="none")
    utility, utility_count = _candidate_means(error, known)
    return {
        "total": flow + utility,
        "motion_flow": flow,
        "action_utility": utility,
        "motion_flow_examples": flow_count,
        "action_utility_examples": utility_count,
    }


def action_losses(head, batch, configuration):
    context = head.condition(batch)
    if configuration in SCORER_CONFIGURATIONS:
        return _scorer_losses(head, context, batch, configuration)
    if configuration in PROPOSER_CONFIGURATIONS:
        return _proposer_losses(head, context, batch, configuration)
    raise ValueError(f"Unknown action configuration {configuration!r}")
