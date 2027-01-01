"""Choose edits using their joint effect on requested and protected field rows."""

import torch
from torch.nn import functional as F

from .guarded_motion import GuardedMotion


def field_gain(deficit, guard, changes, *, penalty=0.5):
    """Reduction in violation norm, penalizing extra damage on protected rows.

    The last axis is a vector of normalized engineering inequalities. The
    penultimate axis of changes indexes proposals. Positive changes help.
    The result is relative to holding the current structure fixed.
    """
    before = deficit.unsqueeze(-2).relu()
    after = (deficit.unsqueeze(-2) - changes).relu()
    damage = ((after - before).relu() * guard.unsqueeze(-2)).norm(dim=-1)
    return before.norm(dim=-1) - after.norm(dim=-1) - penalty * damage


def projected_gain(response, moves, groups, benefit, deficit, guard, *, row_mask=None):
    """Apply the signed local response to each group's own proposed movement.

    Response has axes batch, member, observation and coordinate. The two
    displacement slots of each proposal use the same coordinate convention.
    A singleton's second slot is zero. Sum both effects before clipping.
    """
    if benefit.ndim == 2:
        rows = torch.einsum("kp,bnpd->bnkd", benefit, response)
        change = torch.einsum("bgskd,bqgsd->bqgk", rows[:, groups], moves)
    else:
        prediction = torch.einsum("bgspd,bqgsd->bqgp", response[:, groups], moves)
        change = torch.einsum("bqkp,bqgp->bqgk", benefit, prediction)
    if row_mask is not None:
        deficit = deficit.masked_fill(~row_mask, 0.)
        change = change.masked_fill(~row_mask.unsqueeze(-2), 0.)
    return field_gain(deficit, guard, change)


class CompetitiveMotion(GuardedMotion):
    """Expose the estimated consequence of the generated move before top-k.

    Detaching this logit offset keeps a selection gradient from inflating
    response predictions or stretching motion just to win a comparison.
    The generator still learns the signed response and the group decision
    jointly through the inherited contextual features.
    """

    def forward(self, edges, tangent, overlap, benefit, deficit, guard, xy, groups, allowed,
                *, row_mask=None, present=None, response_edges=None, receiver_paths=None):
        logits, moves, response = super().forward(
            edges, tangent, overlap, benefit, deficit, guard, xy, groups, allowed,
            row_mask=row_mask, present=present, response_edges=response_edges, receiver_paths=receiver_paths,
        )
        with torch.no_grad():
            gain = projected_gain(response, moves, groups, benefit, deficit, guard, row_mask=row_mask)
            offset = .65 * (3 * gain).asinh().clamp(-3., 3.)
        return logits + offset, moves, response


def competitive_targets(utility, valid, group_ids, group_count, *, sharpness=4.):
    """Return action probabilities, sampled groups and a positive-gain mask.

    Compare all requests independently on the same legal observations. A
    shared optimum can receive high probability for either request. Repeating
    every observation of one group equally leaves its probability unchanged.
    Mask zero-gain and losing actions and skip imitation if holding wins.
    """
    if valid.ndim == 3:
        ids = group_ids[:, None].expand_as(valid)
        count = utility.new_zeros((*utility.shape[:2], group_count))
        count.scatter_add_(2, ids, valid.to(utility))
        frequency = count.gather(2, ids).clamp_min(1)
        useful = valid & (utility > 0)
        weight = sharpness * (4. * utility).asinh() - frequency.log()
        probs = weight.masked_fill(~useful, torch.finfo(weight.dtype).min).softmax(-1)
        return probs * useful, count > 0, useful.any(-1)
    count = utility.new_zeros(len(utility), group_count)
    count.scatter_add_(1, group_ids, valid.to(utility))
    frequency = count.gather(1, group_ids).clamp_min(1)
    useful = valid[:, None] & (utility > 0)
    weight = sharpness * (4. * utility).asinh() - frequency[:, None].log()
    probs = weight.masked_fill(~useful, torch.finfo(weight.dtype).min).softmax(-1)
    return probs * useful, count > 0, useful.any(-1)


def motion_error(moves, ids, targets):
    """Per-action heading and radius error over actual nonzero movers."""
    proposal = moves.gather(2, ids[..., None, None].expand(-1, -1, -1, 2, 2))
    actual = targets[:, None]
    active = actual.norm(dim=-1) > 0.
    heading = 1. - F.cosine_similarity(proposal, actual, dim=-1)
    radius = (proposal.norm(dim=-1) - actual.norm(dim=-1)).square()
    return ((heading + radius) * active).sum(-1) / active.sum(-1).clamp_min(1)


def weighted_imitation(logits, moves, group_ids, targets, weights, support, motion_weights=None):
    ids = group_ids[:, None].expand_as(weights)
    support = support.unsqueeze(1) if support.ndim == 2 else support
    logp = logits.masked_fill(~support, -1.e6).log_softmax(-1)
    group = -(logp.gather(2, ids) * weights).sum(-1)
    motion = ((weights if motion_weights is None else motion_weights) * motion_error(moves, ids, targets)).sum(-1)
    return group, motion


def competitive_imitation(logits, moves, utility, valid, group_ids, targets):
    """Distill finite responses only on supported groups and active movers."""
    weights, support, teach = competitive_targets(utility, valid, group_ids, logits.size(-1))
    group, motion = weighted_imitation(logits, moves, group_ids, targets, weights, support)
    return group, motion, teach


def protected_step(deficit, guard, change, *, minimum=.45, penalty=3., iterations=16):
    """Minimize a convex local squared violation along each proposed ray.

    Inputs are arrays with one column per normalized constraint. Positive
    change reduces a signed deficit at unit step. The second term penalizes
    only *additional* guard deterioration. A flat minimum takes the largest
    step, preserving movement when the local response is uninformative.
    This calculation uses no new field evaluations. The caller must still
    check geometric legality at the resulting displacement.
    """
    import numpy as np

    z, flags, gain = np.broadcast_arrays(np.asarray(deficit, dtype=float),
                                         np.asarray(guard, dtype=float),
                                         np.asarray(change, dtype=float))
    if not (0 <= minimum <= 1 and penalty >= 0 and iterations > 0):
        raise ValueError("Expected a bounded step and a nonnegative protection penalty")
    left = np.full(z.shape[:-1], minimum, dtype=float)
    right = np.ones_like(left)
    original = np.maximum(z, 0.)
    for _ in range(iterations):
        mid = .5 * (left + right)
        after = np.maximum(z - mid[..., None] * gain, 0.)
        damage = flags * np.maximum(after - original, 0.)
        derivative = -(gain * (after + penalty * damage)).sum(axis=-1)
        left = np.where(derivative <= 0, mid, left)
        right = np.where(derivative > 0, mid, right)
    return np.where(right == 1., right, left)
