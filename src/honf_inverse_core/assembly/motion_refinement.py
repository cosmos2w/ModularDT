"""Local continuous refinement on member groups chosen by a field editor."""

import math

import numpy as np
import torch
from torch.nn import functional as F


def project_motion(trials, origin, angle):
    """Project planar moves onto a unit sector centered on a proposed direction.

    Angles are in radians. Zero slots remain zero. The bound on the angle
    refers to the original proposal, even after several gradient updates.
    """
    if not 0. <= angle <= math.pi / 2:
        raise ValueError("Expected an angular radius between zero and a right angle")
    direction = F.normalize(origin, dim=-1)
    tangent = torch.stack((-direction[..., 1], direction[..., 0]), -1)
    side = (trials * tangent).sum(-1, keepdim=True)
    forward = (trials * direction).sum(-1, keepdim=True)
    boundary = direction * math.cos(angle) + side.sign() * tangent * math.sin(angle)
    projected = boundary * (trials * boundary).sum(-1, keepdim=True).clamp_min(0)
    inside = (forward >= 0.) & (side.abs() * math.cos(angle) <= forward * math.sin(angle))
    result = torch.where(inside, trials, projected)
    result = result / result.norm(dim=-1, keepdim=True).clamp_min(1.)
    return torch.where(origin.ne(0).any(-1, keepdim=True), result, 0.)


def local_ascent(proposals, score, *, angle, steps, initial_fraction=1.):
    """Maximize one independent score per group, keeping its member support.

    Proposals have shape (groups, movers, 2). The callback is a differentiable
    local objective, with no access to a candidate's actual physical outcome.
    Return the best iterate for each group, including its original proposal.
    """
    if proposals.ndim != 3 or proposals.shape[-1] != 2 or not 0 < initial_fraction <= 1.:
        raise ValueError("Expected planar movements and a positive initial fraction at most one")
    origin = proposals.detach()
    best = project_motion(origin, origin, angle)
    with torch.no_grad():
        optimum = score(best)
    if optimum.shape != origin.shape[:1]:
        raise ValueError("The local score must return one value per group")
    current = best * initial_fraction
    for step in steps:
        if step <= 0:
            raise ValueError("Step sizes must be positive")
        with torch.enable_grad():
            current.requires_grad_(True)
            values = score(current)
            gradient, = torch.autograd.grad(values.sum(), current)
        with torch.no_grad():
            update = current + step * F.normalize(gradient, dim=-1)
            current = project_motion(update, origin, angle)
            values = score(current)
            take = values > optimum
            best = torch.where(take[:, None, None], current, best)
            optimum = torch.where(take, values, optimum)
    return best


def feasible_motion(proposals, force, legal, *, angle, bisections=6):
    """Choose a feasible unit-bounded move on each proposed support.

    Each row of force is the signed marginal gain per diameter at the
    current layout. The callback accepts a full delta from that layout.
    Process high-value coordinates first. Test the best linear direction
    in the sector, then its axis and edges if blocked. Bisection keeps a
    known feasible length. It need not find a global maximum on a ray
    that crosses a forbidden interval. Fall back to the original proposal
    when no positive correction is found, for caller-side backtracking.
    """
    proposals = np.asarray(proposals, dtype=float)
    force = np.asarray(force, dtype=float)
    if (proposals.ndim != 3 or proposals.shape[-1] != 2 or force.shape != proposals.shape[1:]
            or not np.isfinite(proposals).all() or not np.isfinite(force).all()
            or not 0 <= angle <= math.pi / 2 or bisections < 0):
        raise ValueError("Expected finite planar actions and force with a valid search sector")

    def unit(x):
        return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1.e-10)

    axis = unit(proposals)
    gradient = unit(force)
    cross = axis[..., 0] * gradient[None, :, 1] - axis[..., 1] * gradient[None, :, 0]
    dot = np.sum(axis * gradient, axis=-1)
    turn = np.clip(np.arctan2(cross, dot), -angle, angle)
    tangent = np.stack([-axis[..., 1], axis[..., 0]], axis=-1)
    headings = axis * np.cos(turn)[..., None] + tangent * np.sin(turn)[..., None]
    result = np.zeros_like(proposals)
    for delta, heading, origin in zip(result, headings, proposals, strict=True):
        benefit = (heading * force).sum(-1)
        selected = np.flatnonzero(np.linalg.norm(origin, axis=-1) > 0)
        for i in selected[np.argsort(-benefit[selected], kind="stable")]:
            if benefit[i] < 0 and delta.any():
                continue
            options = [heading[i]]
            if angle:
                start = np.arctan2(origin[i, 1], origin[i, 0])
                options.extend(np.array([np.cos(a), np.sin(a)])
                               for a in (start, start + angle, start - angle))
            best_gain = 0.
            trial = delta.copy()
            for direction in options:
                trial[i] = direction
                limit = 1.
                if not legal(trial):
                    limit, high = 0., 1.
                    for _ in range(bisections):
                        mid = (limit + high) / 2
                        trial[i] = mid * direction
                        if legal(trial):
                            limit = mid
                        else:
                            high = mid
                rate = direction @ force[i]
                gain = limit * rate
                if gain > best_gain:
                    best_gain = gain
                    delta[i] = limit * direction
                if limit == 1. and rate >= 0:
                    break
        if not delta.any():
            delta[:] = origin
    return result
