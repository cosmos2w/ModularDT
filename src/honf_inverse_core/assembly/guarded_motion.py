"""Member-resolved editing with signed field requests and remaining protection margins."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .path_moments import receiver_moments


def routing_features(weights, receivers, readings):
    """Compute edge descriptors and pairwise overlap on the same executed receivers.

    The last matrix preserves the inner products of all square-root receiver
    distributions for each reading. A missing donor has zero overlap even
    with itself. The edge channels separately preserve the scale of access.
    """
    mass, centered = receiver_moments(weights, receivers, readings)
    weights = np.asarray(weights, dtype=float)
    n = mass.shape[1]
    probs = np.divide(weights, mass[:, None], out=np.zeros_like(weights), where=mass[:, None] > 0.)
    root = np.sqrt(probs)
    overlap = root.transpose(0, 2, 1) @ root
    features = np.concatenate([
        np.log1p(n * mass)[..., None], np.arcsinh(n * centered),
        (probs ** 2).sum(1)[..., None],
        probs.max(1)[..., None],
    ], axis=-1)
    return features.transpose(1, 0, 2), overlap


def protection_pairs(benefit, *, floor=.03, tolerance=.25):
    """Index near-matched improvements with opposite effects on a neighbor.

    Rows are interventions. Columns are spatial objectives in improvement
    units. The less effective action must be safer. Return indices of the
    target, neighbor, safer action and riskier action, respectively.
    """
    change = np.asarray(benefit, dtype=float)
    if change.ndim != 2 or not np.isfinite(change).all() or floor <= 0 or not 0 < tolerance < 1:
        raise ValueError("Expected finite action responses, positive floor and fractional tolerance")
    rows = []
    for target, values in enumerate(change.T):
        safe, risky = np.where((values[:, None] >= floor)
                               & (values[:, None] < values[None, :])
                               & (values[:, None] >= (1 - tolerance) * values[None, :]))
        pair, guard = np.where((change[safe] >= floor) & (change[risky] <= -floor))
        if len(pair):
            rows.append(np.stack([np.full_like(guard, target), guard, safe[pair], risky[pair]], -1))
    return np.concatenate(rows, axis=0) if rows else np.empty((0, 4), dtype=np.int64)


def _layers(channels, width, outputs):
    return nn.Sequential(nn.Linear(channels, width), nn.SiLU(), nn.Linear(width, outputs))


def receiver_directions(response, paths, benefit, row_weights):
    """Apply signed response and bound each receiver contribution before summing.

    Paths retain the reading, receiver and heater axes. Row weights have a
    separate axis for the target and protection calculations.
    """
    if benefit.ndim == 2:
        demand = row_weights @ benefit
    else:
        demand = torch.einsum("btqk,bqkp->btqp", row_weights, benefit)
    batch, readings, receivers, members = paths.shape
    axes = demand.shape[1:3]
    demand = demand.flatten(1, 2)
    mass = (demand.abs() @ paths.flatten(2)).reshape(batch, *axes, receivers, members, 1)
    weighted = paths.unsqueeze(-1) * response.transpose(1, 2).unsqueeze(2)
    numerator = (demand @ weighted.flatten(2)).reshape(batch, *axes, receivers, members, 2)
    local = numerator / (mass + 1.e-8)
    return (mass * local / (1 + local.norm(dim=-1, keepdim=True))).sum(-3)


class GuardedMotion(nn.Module):
    """Propose joint continuous movements without reading candidate layouts.

    Supply one set of observation edges, linear KPI rows (higher benefit
    means less violation), request-specific signed deficits and guard flags.
    The same network layout accepts any number of members and KPI rows.
    The calibrated tangent has observation units per diameter. It is shared
    across the geometry and applied-route controls.
    """

    def __init__(self, channels, width=40, *, pooling="original"):
        super().__init__()
        self.edge = _layers(channels, width, width + 2)
        self.condition = _layers(width + 8, width, width)
        self.fuse = _layers(2 * width + 6, width, width)
        self.pair = _layers(2 * width + 7, width, width)
        self.score = nn.Linear(width, 1)
        self.motion = _layers(2 * width, width, 3)
        self.pooling = pooling
        if pooling == "attention":
            self.rows = nn.MultiheadAttention(width, num_heads=2, batch_first=True)
        elif pooling == "feedforward":
            self.rows = _layers(2 * width, round(4 * width / 3), width)
        elif pooling != "original":
            raise ValueError("Expected original, attention or feedforward row pooling")

    def forward(self, edges, tangent, overlap, benefit, deficit, guard, xy, groups, allowed,
                *, row_mask=None, present=None, response_edges=None, receiver_paths=None):
        encoded = self.edge(edges)
        # An intervention may change the path features used to score groups
        # while holding both parts of the learned motion response fixed.
        residual = encoded if response_edges is None else self.edge(response_edges)
        response = tangent + .35 * residual[..., :2]
        if present is not None:
            response = response * present[..., None, None]
        if row_mask is not None:
            deficit = deficit.masked_fill(~row_mask, 0.)
            guard = guard.masked_fill(~row_mask, 0.)
            benefit = benefit.masked_fill(~row_mask.unsqueeze(-1), 0.)
        # Pool only within each spatial row. Keep the row identity until its
        # deficit, local response and guard state interact with each member.
        basis = F.normalize(benefit.abs(), p=1, dim=-1)
        if benefit.ndim == 2:
            per_row = torch.einsum("kp,bnph->bnkh", basis, encoded[..., 2:])[:, None]
            slope = torch.einsum("kp,bnpd->bnkd", benefit, response)[:, None]
        else:
            per_row = torch.einsum("bqkp,bnph->bqnkh", basis, encoded[..., 2:])
            slope = torch.einsum("bqkp,bnpd->bqnkd", benefit, response)
        pressure = deficit.relu()
        influence = F.normalize(pressure, p=1, dim=-1)
        risk = guard * torch.exp(2.5 * deficit.clamp(max=0))
        proximity = risk / risk.sum(-1, keepdim=True).clamp_min(1.)
        condition = torch.stack([pressure.asinh(), deficit.clamp(-3., 3.), guard, risk,
                                 influence, proximity], -1)
        q = condition.size(1)
        n = edges.size(1)
        static = torch.cat([per_row, slope.asinh()], -1).expand(-1, q, -1, -1, -1)
        query = condition[:, :, None].expand(-1, -1, n, -1, -1)
        features = self.condition(torch.cat([static, query], -1))

        def pool(w, x):
            return (w[:, :, None, :, None] * x).sum(3)

        if receiver_paths is None:
            force, protect = pool(influence, slope), pool(proximity, slope)
        else:
            direction_weights = torch.stack([influence, proximity], dim=1)
            force, protect = receiver_directions(response, receiver_paths, benefit, direction_weights).unbind(1)
        norm = force.norm(dim=-1, keepdim=True)
        relative = norm / norm.amax(2, keepdim=True).clamp_min(1.e-6)
        direction = F.normalize(force, dim=-1, eps=1.e-6)
        state = self.fuse(torch.cat([pool(influence, features), pool(proximity, features),
                                     direction, relative, norm.asinh(), protect.asinh()], -1))
        if self.pooling != "original":
            valid = torch.ones_like(guard, dtype=torch.bool) if row_mask is None else row_mask
            valid = valid[:, :, None].expand(-1, -1, n, -1)
            masked = features.masked_fill(~valid[..., None], 0.)
            if self.pooling == "attention":
                tokens = masked.flatten(0, 2)
                # A fully padded request contributes no update. Avoid an
                # all-masked softmax by exposing its zero tokens temporarily.
                padding = (~valid & valid.any(-1, keepdim=True)).flatten(0, 2)
                extra, _ = self.rows(state.reshape(-1, 1, state.size(-1)), tokens, tokens,
                                     key_padding_mask=padding, need_weights=False)
                extra = extra.reshape_as(state)
            else:
                mean = masked.sum(3) / valid.sum(-1, keepdim=True).clamp_min(1)
                extra = self.rows(torch.cat([state, mean], -1))
            state = state + extra * valid.any(-1, keepdim=True)
        left, right = groups.unbind(1)
        a, other = state[:, :, left], state[:, :, right]
        delta = xy[:, left] - xy[:, right]
        sep = delta.norm(dim=-1)[:, None].expand(-1, q, -1)
        distinct = (left != right).to(sep).expand_as(sep)
        # Shared routing is measured separately for desired and protected areas.
        affinity = overlap[:, :, left, right]
        def observed_overlap(weights):
            if basis.ndim == 2:
                return (weights @ basis) @ affinity
            return torch.einsum("bqk,bqkp->bqp", weights, basis) @ affinity

        active_overlap = observed_overlap(influence)
        guard_overlap = observed_overlap(proximity)
        closing = ((direction[:, :, right] - direction[:, :, left])
                   * F.normalize(delta, dim=-1)[:, None]).sum(-1)
        strength = relative.squeeze(-1)
        total = strength[:, :, left] + distinct * strength[:, :, right]
        interaction = torch.stack([distinct, sep / 10, active_overlap, guard_overlap, closing,
                                   total, closing / (1. + sep)], -1)
        context = self.pair(torch.cat([a + other, (a - other).abs(), interaction], -1))
        allowed = allowed.unsqueeze(1) if allowed.ndim == 2 else allowed
        live = allowed[..., left] & allowed[..., right]
        logits = (self.score(context).squeeze(-1) + total).masked_fill(~live, -1.e6)
        states = torch.stack([a, other], -2)
        raw = self.motion(torch.cat([states, context.unsqueeze(-2).expand_as(states)], -1))
        guide = torch.stack([direction[:, :, left], direction[:, :, right]], -2)
        heading = F.normalize(guide + raw[..., :2], dim=-1, eps=1.e-6)
        radius = .08 + .92 * raw[..., 2:].sigmoid()
        mask = torch.stack([torch.ones_like(distinct), distinct], -1)
        return logits, heading * radius * mask[..., None], response


def paired_preferences(logits, moves, groups, targets, *, margin=.35):
    """Two independent margins on log group weight plus motion agreement.

    Each sample supplies two requests and the same two demonstrated actions.
    The first request prefers the first action, the second the other one.
    Group indices may coincide, leaving only the motion gradient.
    """
    ids = groups[:, None].expand(-1, 2, -1)
    selected = moves.gather(2, ids[..., None, None].expand(-1, -1, -1, 2, 2))
    active = (targets.norm(dim=-1) > 0).to(moves)
    cosine = F.cosine_similarity(selected, targets[:, None], dim=-1)
    radial = (selected.norm(dim=-1) - targets[:, None].norm(dim=-1)).square()
    log_fit = ((cosine - radial) * active[:, None]).sum(-1) / active.sum(-1)[:, None].clamp_min(1)
    scores = logits.gather(2, ids) + 2 * log_fit
    difference = scores[:, :, 0] - scores[:, :, 1]
    signed = torch.stack([difference[:, 0], -difference[:, 1]], -1)
    return F.softplus(margin - signed), signed
