"""Free affine coordinates and fixed operators for conditional flow matching."""

import numpy as np
import torch

ETA = 0.65
SCHEDULES = ("Straight", "Routed", "Isospectral", "Geometry")


def projectors(active, survivors, fixed, scales):
    """Return P and Q as independent [batch, coordinate, member, member] blocks.

    When a birth also pays into an equality, Q conserves the survivor sum alone.
    The physical constraint on normalized powers has coefficients 'scales'.
    """
    active = np.asarray(active, bool)
    scales = np.broadcast_to(np.asarray(scales, float), active.shape)
    fixed = np.asarray(fixed, bool)

    def construct(mask):
        axes = mask.transpose(0, 2, 1)
        out = axes[..., :, None] * np.eye(axes.shape[-1])
        row = mask[..., -1] * scales[..., -1] * fixed[:, None]
        denom = np.sum(row ** 2, axis=1)
        out[:, -1] -= row[:, :, None] * row[:, None, :] / np.where(denom > 0, denom, 1)[:, None, None]
        return out
    return construct(active), construct(active & np.asarray(survivors, bool)[..., None])


def centered_gram(profile, q, floor):
    """Project a member-by-address profile into each compatible survivor space."""
    features = np.asarray(profile, np.float64)
    if floor <= 0:
        raise ValueError("The weak-row floor must be positive")
    norm = np.linalg.norm(features, axis=-1, keepdims=True)
    basis = features / np.maximum(norm, floor)
    gram = basis @ basis.swapaxes(-1, -2)
    restricted = q @ gram[:, None] @ q
    rank = np.rint(np.trace(q, axis1=-2, axis2=-1)).astype(int)
    center = np.trace(restricted, axis1=-2, axis2=-1) / np.maximum(1, rank)
    ac = restricted - center[..., None, None] * q
    ac[rank < 2] = 0
    return (ac + ac.swapaxes(-1, -2)) * .5


def regularize(ac, delta):
    if delta <= 0:
        raise ValueError("A positive spectral floor is required")
    eigen = np.linalg.eigvalsh(ac)
    norm = np.maximum(-eigen[..., 0], eigen[..., -1])
    return ac / (norm + delta)[..., None, None]


def conjugate(schedule, q, rotations):
    """Polar factor on im Q, with randomness bound to the original member order.

    Restrict an independent Gaussian matrix on both sides, and keep identity on
    the complement. Its polar factor is orthogonal and commutes with Q.
    """
    eye = np.eye(q.shape[-1])
    matrix = q @ rotations @ q + (eye - q)
    left, _, right = np.linalg.svd(matrix)
    rotation = eye - q + q @ (left @ right) @ q
    return rotation @ schedule @ rotation.swapaxes(-1, -2)


def geometry_profile(members, addresses, support_weights, length):
    """Geometry-only distance kernel with prescribed spatial support weights."""
    if length <= 0:
        raise ValueError("The fitted length must be positive")
    d2 = np.sum((members[:, :, None, :2] - addresses[:, None, :, :2]) ** 2, axis=-1)
    return np.exp(-d2 / (2 * length**2)) * support_weights[:, None]


def apply_blocks(operator, values):
    return (operator @ values.transpose(1, 2).unsqueeze(-1)).squeeze(-1).transpose(1, 2)


def bridge(epsilon, target, time, projector, schedule=None):
    """Return state and derivative. The schedule is constant throughout a bridge."""
    source = apply_blocks(projector, epsilon)
    difference = apply_blocks(projector, target) - source
    bend = apply_blocks(schedule, difference) if schedule is not None else torch.zeros_like(source)
    t = time.reshape(-1, 1, 1)
    state = source + t * difference + ETA * t * (1 - t) * bend
    velocity = difference + ETA * (1 - 2 * t) * bend
    return state, velocity, difference, bend


@torch.no_grad()
def integrate(velocity, noise, projector, *, method="euler", evaluations=8, trace=False):
    """Integrate only the learned projected velocity. No schedule at generation."""
    if method not in ("euler", "midpoint") or evaluations < 1 or (method == "midpoint" and evaluations % 2):
        raise ValueError("Choose Euler or midpoint with an admissible number of evaluations")
    steps = evaluations if method == "euler" else evaluations // 2
    state = apply_blocks(projector, noise)
    saved = [state] if trace else []
    for step in range(steps):
        t = state.new_full((len(state),), step / steps)
        v = apply_blocks(projector, velocity(state, t))
        if method == "midpoint":
            mid = state + v * (.5 / steps)
            v = apply_blocks(projector, velocity(mid, t + .5 / steps))
        state = state + v / steps
        if trace:
            saved.append(state)
    return state, saved
