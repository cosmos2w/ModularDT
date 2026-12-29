"""Distribution over realizable edits before reading any of their fields.

Each moving member contributes a change of score at each observed location.
The request maps those changes to priorities and protections.  Positions and
movements are row vectors in the original installation frame, in diameters.
"""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def movement_features(context, layouts, response_scale):
    """Encode a geometry-only proposal pool with a root and public probes.

    Result axes are action, measurement, mover, initial/final position and
    channel. The second mover of a singleton has identical endpoints.
    """
    present = context["present"]
    observed = context["observed"]
    xy = context["xy"][present].astype(float)
    n = len(xy)
    field = context["field"][observed].astype(float)
    m = len(field)
    layouts = np.asarray(layouts, dtype=float)
    if (layouts.ndim != 3 or layouts.shape[1:] != xy.shape or not np.isfinite(layouts).all()
            or np.any(layouts[:, ~context["allowed"][present]])):
        raise ValueError("Expected finite moves on permitted physical members")
    lengths = np.linalg.norm(layouts, axis=-1)
    if (lengths > 1 + 1.e-8).any() or ((lengths > 0).sum(1) > 2).any() or n < 2:
        raise ValueError("Expected at most two movers, each within one diameter")
    indices = np.argsort(-lengths, kind="stable")[:, :2]
    moved = np.take_along_axis(layouts, indices[:, :, None], axis=1)
    pos = xy[indices]
    # physical_context stores column-vector rotations. Apply their
    # transpose to these row vectors for each wind on the shared site.
    frames = field[:, 8:12].reshape(m, 2, 2)
    relative = field[None, :, None, :2] * 10 - pos[:, None]
    endpoints = np.stack([relative, relative - moved[:, None]], axis=3)
    local = np.einsum("amkpc,mdc->amkpd", endpoints, frames)
    attr = context["member"][present][indices]
    access = context["edges"][observed, :, 3][:, indices].transpose(1, 0, 2)
    scales = np.asarray(response_scale)
    if scales.shape != (m,) or not np.isfinite(scales).all() or (scales <= 0).any():
        raise ValueError("Each measured quantity needs its own positive scale")
    probes = context["move"][:, present].reshape(8, -1).astype(float) * context["valid"][:, None]
    changes = context["change"][:, observed] * context["valid"][:, None]
    # Interpolate only on the subspace spanned by available probes.
    slope = np.linalg.solve(probes @ probes.T + 0.01 * np.eye(8), changes)
    linear = layouts.reshape(len(layouts), -1) @ probes.T @ slope

    def spread(x):
        return np.broadcast_to(x, (*local.shape[:-1], x.shape[-1]))

    features = np.concatenate([
        local / 10, np.tanh(local / 2), np.tanh(local * 2),
        (1 + local ** 2) ** -1, (1 + np.sum(local ** 2, axis=-1, keepdims=True)) ** -1,
        spread(attr[..., [2, 8, 9, 10, 11]][:, None, :, None]),
        spread(field[None, :, None, None, 2:6]),
        spread(field[None, :, None, None, 7:8]),
        spread(field[None, :, None, None, 13:15]),
        spread(field[None, :, None, None, 6:7]),
        spread(np.log1p(access)[..., None, None]),
    ], axis=-1)
    if not np.isfinite(features).all() or not np.isfinite(linear).all():
        raise ValueError("Nonfinite conditional features")
    return features.astype(np.float32), linear.astype(np.float32)


class ResponseEditor(nn.Module):
    """Score joint actions using one shared per-location potential and a probe residual."""

    def __init__(self, channels, width=48):
        super().__init__()
        self.potential = nn.Sequential(
            nn.Linear(channels, width), nn.SiLU(), nn.Linear(width, width), nn.SiLU(),
            nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 1, bias=False),
        )
        self.probe_weight = nn.Parameter(torch.tensor(0.25))

    def forward(self, features, linear, scale, operator, two_sided, valid):
        score = self.potential(features).squeeze(-1)
        signed = (score[..., 1] - score[..., 0]).sum(-1) + self.probe_weight * linear
        projections = (operator @ (scale[:, None] * signed).transpose(1, 2)[:, None])
        gain = projections[:, :, 0]
        guards = projections[:, :, 1:]
        severity = torch.where(two_sided[:, :, 1:, None], guards.abs(), -guards).amax(2)
        logits = 3 * torch.tanh(gain) - F.softplus(3 * (severity - 1))
        return logits.masked_fill(~valid[:, None], -1.e4), signed, gain


def preference_loss(logits, utility, valid):
    """KL from protected utility to move probabilities, excluding missing measurements."""
    scores = (4 * utility).masked_fill(~valid[:, None], -1.e4)
    log_target = scores.log_softmax(-1)
    return (log_target.exp() * (log_target - logits.log_softmax(-1))).sum(-1).mean(1)


def opposed_contrast(gain, opposite):
    """Odd component of the spatial preference between two requests."""
    contrast = gain[:, 0] - gain[:, 1]
    return 0.5 * (contrast - contrast.gather(1, opposite))


def directional_loss(gain, target_gain, opposite, valid):
    """Fit signed, scale-compressed contrasts only where both actions were observed."""
    teacher = opposed_contrast(target_gain, opposite)
    value = opposed_contrast(gain, opposite)
    use = valid & valid.gather(1, opposite) & (teacher.abs() >= 0.2)
    error = F.smooth_l1_loss(torch.asinh(value), torch.asinh(teacher), reduction="none")
    return (error * use).sum(1) / use.sum(1).clamp_min(1)
