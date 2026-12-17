"""Query/member finite responses, conditioned only on the current observed state."""

import math

import torch
from torch import nn

TREATMENTS = ("Field_Response", "Read_Mass_Response", "Aligned_Member_Response")
INTERVENTIONS = ("aligned", "uniform", "shift", "mask")


class Exchange(nn.Module):
    """Read individual records in both directions with a shared pair bias."""

    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.context = nn.MultiheadAttention(width, heads, batch_first=True)
        self.key = nn.Linear(width, width * 2)
        self.query = nn.Linear(width, width * 2)
        self.member_update = nn.Sequential(nn.Linear(width, width), nn.LayerNorm(width))
        self.query_update = nn.Sequential(nn.Linear(width, width), nn.LayerNorm(width))
        self.norm = nn.LayerNorm(width)

    def forward(self, members, queries, active, present, bias):
        context, _ = self.context(members, members, members, key_padding_mask=~active, need_weights=False)
        members = self.norm(members + context)

        def heads(tensor):
            return tensor.unflatten(-1, (self.heads, -1)).transpose(1, 2)

        keys, outgoing = map(heads, self.key(members).chunk(2, dim=-1))
        questions, incoming = map(heads, self.query(queries).chunk(2, dim=-1))
        scores = questions @ keys.transpose(-1, -2) / math.sqrt(keys.size(-1)) + bias
        to_query = scores.masked_fill(~active[:, None, None, :], -torch.inf).softmax(-1)
        # All-missing context gives zero update, including its numerically padded slots.
        to_member = scores.masked_fill(~present[:, None, :, None], -1e9).softmax(-2)
        to_member = to_member * present[:, None, :, None]
        member_read = (to_member.transpose(-1, -2) @ incoming).transpose(1, 2).flatten(2)
        query_read = (to_query @ outgoing).transpose(1, 2).flatten(2)
        return members + self.member_update(member_read), queries + self.query_update(query_read)


class SignedResponse(nn.Module):
    """Shared channel-conditioned head. Coefficients are in channel-scale units."""

    def __init__(
        self, treatment, *, member_dim, spatial_dim, channels, axes, width=128, heads=4, exchanges=2, quadratic=False
    ):
        super().__init__()
        if treatment not in TREATMENTS:
            raise ValueError(treatment)
        self.treatment = treatment
        self.quadratic = quadratic
        self.axes = axes
        self.channels = channels

        def encoder(inputs):
            return nn.Sequential(nn.Linear(inputs, width), nn.SiLU(), nn.Linear(width, width), nn.LayerNorm(width))

        self.member = encoder(member_dim)
        self.query = encoder(spatial_dim + 2 * channels + 3)
        # Six fixed spatial harmonics resolve short motions in normalized coordinates.
        self.register_buffer("frequency", math.pi * 2 ** torch.arange(6))
        self.edge = encoder(13 * spatial_dim + 3)
        self.bias = nn.Linear(width, heads)
        self.exchanges = nn.ModuleList(Exchange(width, heads) for _ in range(exchanges))
        self.from_query = nn.Linear(width, width)
        self.from_member = nn.Linear(width, width)
        self.combine = nn.Sequential(nn.SiLU(), nn.Linear(width, width), nn.SiLU())
        # A factorized output map shares a property decoder across learned channel codes.
        self.channel = nn.Parameter(torch.randn(channels, 16) / 4)
        self.properties = nn.Linear(width, 16 * axes * (1 + int(quadratic)))

    def encode(
        self,
        members,
        active,
        positions,
        values,
        valid,
        relative,
        mass,
        shares,
        shift_index,
        *,
        intervention="aligned",
    ):
        if intervention not in INTERVENTIONS:
            raise ValueError(intervention)
        present = valid.any(-1)
        permitted = present & (mass[..., 2] > 0)
        if self.treatment == "Field_Response" or intervention == "mask":
            mass = torch.zeros_like(mass)
        else:
            mass = torch.where(present[..., None], mass, 0.0)
        if self.treatment != "Aligned_Member_Response" or intervention == "mask":
            shares = torch.zeros_like(shares)
        else:
            if intervention == "uniform":
                shares = active[:, None, :] / active.sum(-1)[:, None, None]
            elif intervention == "shift":
                shares = shares.gather(2, shift_index[:, None, :].expand_as(shares))
            shares = torch.where(permitted[..., None] & active[:, None, :], shares, 0.0)
        members = self.member(torch.where(active[..., None], members, 0.0))
        queries = self.query(torch.cat((positions, torch.where(valid, values, 0.0), valid, mass), -1))
        relative = torch.where(active[:, None, :, None] & present[:, :, None, None], relative, 0.0)
        phase = (relative[..., None] * self.frequency).flatten(-2)
        edge = self.edge(
            torch.cat(
                (
                    relative,
                    relative.square().sum(-1, keepdim=True),
                    phase.sin(),
                    phase.cos(),
                    shares[..., None],
                    (shares * active.sum(-1)[:, None, None])[..., None],
                ),
                -1,
            )
        )
        bias = self.bias(edge).permute(0, 3, 1, 2)
        for exchange in self.exchanges:
            members, queries = exchange(members, queries, active, present, bias)
        return members, queries, edge

    def forward(
        self,
        members,
        active,
        free,
        positions,
        values,
        valid,
        relative,
        mass,
        shares,
        shift_index,
        *,
        intervention="aligned",
    ):
        members, queries, edge = self.encode(
            members, active, positions, values, valid, relative, mass, shares, shift_index, intervention=intervention
        )
        pair = self.combine(edge + self.from_query(queries)[:, :, None] + self.from_member(members)[:, None])
        # (batch, location, member, degree, property, code) -> channel rows
        coeff = self.properties(pair).unflatten(-1, (-1, self.axes, 16)) @ self.channel.T
        coeff = coeff.permute(0, 3, 1, 5, 2, 4)
        if self.quadratic:
            # Match linear and quadratic feature scales at the nominal 3 percent radius.
            coeff = torch.stack((coeff[:, 0], coeff[:, 1] / 0.03), dim=1)
        return torch.where(
            valid[:, None, :, :, None, None] & (free & active[..., None])[:, None, None, None], coeff, 0.0
        )


STATE_KEYS = ("members", "active", "free", "positions", "values", "valid", "relative", "mass", "shares", "shift_index")


def coefficients(model, batch, intervention="aligned"):
    """Explicit allowlist keeps requests, motion commands and future fields out of the estimator."""
    return model(*(batch[name] for name in STATE_KEYS), intervention=intervention)


def contract(coeff, motion):
    """Apply all edits at once, reusing the same predicted tensor even across different demands."""
    if coeff.size(1) == 2:
        motion = torch.cat((motion, motion.square()), dim=-2)
    matrix = coeff.permute(0, 2, 3, 1, 4, 5).flatten(3).flatten(1, 2)
    return (motion.flatten(2) @ matrix.transpose(1, 2)).unflatten(-1, coeff.shape[2:4])
