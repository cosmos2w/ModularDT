"""Request-conditioned scoring and conditional generation of individual legal moves."""

from dataclasses import dataclass

import torch
from torch import nn

IMMEDIATE_SCORER = "Action_Immediate_Gain_Scorer"
INTERVAL_RANKER = "Action_Interval_Ranker"
IMMEDIATE_PROPOSER = "Proposal_Immediate_Improvement"
TRAJECTORY_PROPOSER = "Proposal_Successful_Trajectory"
SCORER_CONFIGURATIONS = (IMMEDIATE_SCORER, INTERVAL_RANKER)
PROPOSER_CONFIGURATIONS = (IMMEDIATE_PROPOSER, TRAJECTORY_PROPOSER)
MOTION_SCALE = 0.03
FLOW_STEPS = 8


@dataclass(frozen=True)
class MotionContext:
    members: torch.Tensor
    active: torch.Tensor
    free: torch.Tensor


def _encoder(inputs, width):
    return nn.Sequential(nn.Linear(inputs, width), nn.SiLU(), nn.Linear(width, width))


class ActionConditioner(nn.Module):
    """Combine frozen field embeddings with every original term and its ordered supports."""

    def __init__(self, *, encoder_width, member_dim, term_dim, offset_dim, width):
        super().__init__()
        self.member = _encoder(encoder_width + member_dim, width)
        self.term = _encoder(2 * encoder_width + term_dim, width)
        self.offset = nn.Linear(offset_dim, width)
        self.pair = nn.Sequential(nn.SiLU(), nn.Linear(width, width))
        self.combine = nn.Sequential(nn.SiLU(), nn.LayerNorm(width))

    def forward(self, features):
        members = self.member(torch.cat((features["encoded_members"], features["public_members"]), dim=-1))
        terms = self.term(torch.cat((features["encoded_supports"].flatten(-2), features["public_terms"]), dim=-1))
        pairs = self.pair(terms[:, None] + self.offset(features["support_offsets"]))
        term_mask = features["term_mask"][:, None, :, None]
        attended = (pairs * term_mask).sum(dim=2) / term_mask.sum(dim=2).clamp_min(1)
        return MotionContext(self.combine(members + attended), features["active"], features["free"])


def _pool_members(features, active):
    weights = active[:, None, :, None]
    return (features * weights).sum(dim=2) / weights.sum(dim=2).clamp_min(1)


class ActionScorer(nn.Module):
    """Use the same scalar head for immediate-gain fitting and interval ranking."""

    def __init__(self, *, axes, width=64, **dimensions):
        super().__init__()
        self.condition = ActionConditioner(width=width, **dimensions)
        self.state = nn.Linear(width, width)
        self.motion = nn.Linear(axes, width)
        self.local = nn.Sequential(nn.SiLU(), nn.Linear(width, width), nn.SiLU())
        self.score = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 1))

    def forward(self, context, motion):
        motion = torch.where(context.free[:, None], motion / MOTION_SCALE, 0.0)
        local = self.local(self.state(context.members)[:, None] + self.motion(motion))
        return self.score(_pool_members(local, context.active)).squeeze(-1)


class ActionProposer(nn.Module):
    """Sample a motion using a conditional rectified flow with an auxiliary utility head."""

    def __init__(self, *, axes, exchange_axis, width=64, **dimensions):
        super().__init__()
        self.condition = ActionConditioner(width=width, **dimensions)
        self.register_buffer("exchange_axes", torch.arange(axes) == exchange_axis)
        self.state = nn.Linear(width, width)
        self.motion = nn.Linear(axes, width)
        self.controls = _encoder(3, width)
        self.local = nn.Sequential(nn.SiLU(), nn.Linear(width, width), nn.SiLU())
        self.global_state = nn.Linear(width, width)
        self.velocity_head = nn.Sequential(nn.SiLU(), nn.Linear(width, axes))
        self.utility_head = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 1))

    def allowed(self, context, exchange):
        return context.free[:, None] & (~exchange[..., None, None] | self.exchange_axes)

    def _describe(self, context, motion, radius, exchange, time):
        controls = self.controls(torch.stack((radius / MOTION_SCALE, exchange.to(motion.dtype), time), dim=-1))
        members = self.state(context.members)[:, None] + self.motion(motion) + controls[:, :, None]
        local = self.local(members)
        return local, _pool_members(local, context.active)

    def utility(self, context, motion, radius, exchange):
        motion = torch.where(context.free[:, None], motion, 0.0)
        _, pooled = self._describe(context, motion, radius, exchange, torch.ones_like(radius))
        return self.utility_head(pooled).squeeze(-1)

    def velocity(self, context, motion, radius, exchange, time):
        allowed = self.allowed(context, exchange)
        local, pooled = self._describe(context, torch.where(allowed, motion, 0.0), radius, exchange, time)
        return torch.where(allowed, self.velocity_head(local + self.global_state(pooled)[:, :, None]), 0.0)

    def sample(self, context, noise, radius, exchange):
        """Push independent Gaussian latent moves through the same time-conditioned vector field."""
        motion = torch.where(self.allowed(context, exchange), noise, 0.0)
        for index in range(FLOW_STEPS):
            time = torch.full_like(radius, index / FLOW_STEPS)
            motion = motion + self.velocity(context, motion, radius, exchange, time) / FLOW_STEPS
        return motion * MOTION_SCALE
