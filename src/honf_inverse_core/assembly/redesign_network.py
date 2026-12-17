"""Finite, signed field changes and optional physical discrepancy estimates."""

import math
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from .response_network import Exchange


class RedesignFeatures(NamedTuple):
    linear: torch.Tensor
    diagonal: torch.Tensor
    factors: torch.Tensor | None
    pair_weights: torch.Tensor | None
    same_member: torch.Tensor | None
    level_bias: torch.Tensor
    change_linear: torch.Tensor
    change_diagonal: torch.Tensor | None
    state_summary: torch.Tensor


class RedesignResponse(nn.Module):
    """Estimate finite changes from observed geometry, fields and read evidence.

    Field outputs use channel-standard-deviation units. The operation decoder and
    decision score are separate, so changing a request does not change this map.
    """

    def __init__(
        self,
        treatment,
        *,
        member_dim,
        spatial_dim,
        channels,
        axes,
        width=128,
        heads=4,
        exchanges=2,
        rank=4,
        offset=False,
        change_bias=False,
        successor=False,
        operations=0,
        seed=0,
    ):
        super().__init__()
        if treatment not in ("Fields", "Mass", "Aligned", "Shuffled"):
            raise ValueError(f"Unknown read treatment {treatment!r}")
        self.treatment = treatment
        self.seed = seed
        self.has_offset = offset
        self.has_change_bias = change_bias
        self.has_successor = successor
        self.axes = axes
        self.channels = channels
        self.rank = rank

        def encoder(inputs):
            return nn.Sequential(nn.Linear(inputs, width), nn.SiLU(), nn.Linear(width, width), nn.LayerNorm(width))

        # Each optional head has its own initialization stream. Every common
        # tensor, including heads common to only some arms, starts identically.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            self.member = encoder(member_dim)
            self.query = encoder(spatial_dim + 2 * channels + 3)
            self.edge = encoder(13 * spatial_dim + 3)
            self.bias = nn.Linear(width, heads)
            self.exchanges = nn.ModuleList(Exchange(width, heads) for _ in range(exchanges))
            self.from_query = nn.Linear(width, width)
            self.from_member = nn.Linear(width, width)
            self.combine = nn.Sequential(nn.SiLU(), nn.Linear(width, width), nn.SiLU())
            self.channel = nn.Parameter(torch.randn(channels, 16) / 4)
            self.properties = nn.Linear(width, 16 * axes * 2)
            if rank:
                torch.random.default_generator.manual_seed(seed + 1009)
                self.pair_factors = nn.Linear(width, channels * rank * axes)
                self.pair_weights = nn.Linear(width, channels * rank)
            if offset:
                torch.random.default_generator.manual_seed(seed + 2017)
                self.offset = nn.Linear(width, channels)
            if change_bias:
                torch.random.default_generator.manual_seed(seed + 3019)
                self.bias_properties = nn.Linear(width, 16 * axes * 2)
            if successor:
                torch.random.default_generator.manual_seed(seed + 4021)
                self.decision_context = nn.Linear(width, 16)
                self.decision = nn.Sequential(
                    nn.Linear(16 + 5 * operations + 5, width), nn.SiLU(), nn.Linear(width, 1)
                )
        self.register_buffer("frequency", math.pi * 2 ** torch.arange(6))

    def _coefficients(self, pair, head, permission):
        # [base, query, member, degree, axis, embedding] → [base, degree, query, channel, member, axis]
        coefficients = head(pair).unflatten(-1, (2, self.axes, 16)) @ self.channel.T
        coefficients = coefficients.permute(0, 3, 1, 5, 2, 4)
        coefficients = torch.where(permission[:, None], coefficients, 0.0)
        return coefficients[:, 0], coefficients[:, 1] / 0.03

    def encode_state(self, batch, intervention="aligned"):
        """Accept only current public features. Other keys do not enter the response map."""
        if intervention not in ("aligned", "masked", "cyclic", "mask", "shift"):
            raise ValueError(f"Unknown identity intervention {intervention!r}")
        members, active, free = (batch[key] for key in ("members", "active", "free"))
        positions, values, valid = (batch[key] for key in ("positions", "values", "valid"))
        present = batch.get("context", torch.ones_like(valid[..., 0]))
        seen = valid & present[..., None]
        mass = batch["mass"]
        available = seen.any(-1) & (mass[..., 2] > 0)
        mass = torch.where(available[..., None], mass, 0.0) if self.treatment != "Fields" else torch.zeros_like(mass)
        shares = batch["shares"]
        count = active.sum(-1)[:, None, None]
        if self.treatment in ("Aligned", "Shuffled") and intervention not in ("masked", "mask"):
            if intervention in ("cyclic", "shift"):
                shares = shares.gather(2, batch["shift_index"][:, None].expand_as(shares))
            elif self.treatment == "Shuffled":
                shares = shares.gather(2, batch["shuffle_index"][:, None].expand_as(shares))
            shares = torch.where(active[:, None], shares, 0.0)
            shares = shares - shares.sum(-1, keepdim=True) / count
            shares = torch.where(available[..., None] & active[:, None], shares, 0.0)
        else:
            shares = torch.zeros_like(shares)

        members = self.member(torch.where(active[..., None], members, 0.0))
        queries = self.query(torch.cat((positions, torch.where(seen, values, 0.0), seen, mass), -1))
        relative = torch.where(active[:, None, :, None], batch["relative"], 0.0)
        phase = (relative[..., None] * self.frequency).flatten(-2)
        edge = self.edge(torch.cat((
            relative, relative.square().sum(-1, keepdim=True), phase.sin(), phase.cos(),
            shares[..., None], (shares * count)[..., None],
        ), -1))
        bias = self.bias(edge).permute(0, 3, 1, 2)
        for exchange in self.exchanges:
            members, queries = exchange(members, queries, active, present, bias)
        pair = self.combine(edge + self.from_query(queries)[:, :, None] + self.from_member(members)[:, None])
        permitted = valid[..., None, None] & (free & active[..., None])[:, None, None]
        linear, diagonal = self._coefficients(pair, self.properties, permitted)

        factors = pair_weights = same_member = None
        if self.rank:
            factors = self.pair_factors(pair).unflatten(-1, (self.channels, self.rank, self.axes))
            factors = factors.permute(0, 1, 3, 2, 4, 5)
            factors = torch.where(permitted[..., None, :], factors, 0.0)
            pair_weights = self.pair_weights(queries).unflatten(-1, (self.channels, self.rank)) / 0.03
            # Factorized cross term = half (squared aggregate minus the self terms).
            weighted = factors.transpose(-2, -1) * pair_weights[..., None, None, :]
            same_member = weighted @ factors

        level_bias = torch.where(valid, self.offset(queries), 0.0) if self.has_offset else torch.zeros_like(values)
        change_linear, change_diagonal = (
            self._coefficients(pair, self.bias_properties, permitted)
            if self.has_change_bias else (torch.zeros_like(linear), None)
        )
        count_present = present.sum(1, keepdim=True).clamp_min(1)
        state_summary = (queries * present[..., None]).sum(1) / count_present
        return RedesignFeatures(
            linear, diagonal, factors, pair_weights, same_member, level_bias, change_linear, change_diagonal,
            state_summary,
        )

    def predict(self, features, motion):
        """Contract a batch of accepted normalized edits with one state encoding."""
        flat = motion.flatten(2)

        def response(linear, diagonal):
            coefficients = torch.cat((linear.flatten(3), diagonal.flatten(3)), -1)
            motion_terms = torch.cat((flat, flat.square()), -1)
            return _contract(motion_terms, coefficients)

        field_change = response(features.linear, features.diagonal)
        if self.rank:
            factors = features.factors.permute(0, 1, 2, 4, 3, 5).flatten(-2)
            aggregate = _contract(flat, factors.flatten(1, 2)).unflatten(-2, field_change.shape[-2:])
            weighted_square = (aggregate.square() * features.pair_weights[:, None]).sum(-1)
            motion_products = (motion[..., :, None] * motion[..., None, :]).flatten(2)
            same_member = _contract(motion_products, features.same_member.flatten(3))
            pair_change = 0.5 * (weighted_square - same_member)
            multi = motion.ne(0).any(-1).sum(-1) > 1
            field_change = field_change + torch.where(multi[..., None, None], pair_change, 0.0)
        return {
            "field_change": field_change,
            "level_bias": features.level_bias,
            "change_bias": (
                response(features.change_linear, features.change_diagonal)
                if self.has_change_bias else torch.zeros_like(field_change)
            ),
        }

    def successor_cost(
        self, features, base_operations, candidate_operations, bounds, operation_valid, motion, distance, slack,
        remaining_reads,
    ):
        """Estimate best remaining violation after a first action, in normalized units."""
        if not self.has_successor:
            raise ValueError("This configuration has no successor-value head")
        scope = operation_valid
        base = base_operations[:, None, None] if base_operations.ndim == 2 else base_operations[:, None]
        after = candidate_operations[:, :, None] if candidate_operations.ndim == 3 else candidate_operations
        base, after = base.expand_as(scope), after.expand_as(scope)
        lower, upper = bounds[:, None].unbind(-1)
        lower, upper = lower.expand_as(scope), upper.expand_as(scope)
        lower_gap = torch.where(scope & lower.isfinite(), lower - after, 0.0)
        upper_gap = torch.where(scope & upper.isfinite(), after - upper, 0.0)
        operation_features = torch.cat((
            torch.where(scope, base, 0.0), torch.where(scope, after - base, 0.0), lower_gap, upper_gap, scope,
        ), dim=-1)
        extras = torch.cat((
            motion.square().mean((-1, -2)).sqrt()[..., None], distance[..., None],
            slack[:, None].expand(-1, motion.size(1), -1),
            remaining_reads[:, None, None].expand(-1, motion.size(1), -1) / 13,
        ), -1)
        extras = extras[:, :, None].expand(-1, -1, bounds.size(1), -1)
        context = self.decision_context(features.state_summary)[:, None, None].expand(*scope.shape[:-1], -1)
        return F.softplus(self.decision(torch.cat((context, operation_features, extras), -1)).squeeze(-1))


def _contract(motion_terms, coefficients):
    shape = coefficients.shape[1:-1]
    return (motion_terms @ coefficients.flatten(1, -2).transpose(1, 2)).unflatten(-1, shape)


def decode_operations(field, operator):
    """Reduce field rows with exact ordered supports in field-scale-to-operation-scale units."""
    rows = operator.flatten(-2).transpose(-1, -2)
    flattened = field.flatten(-2)
    if operator.ndim == 4 and field.ndim == 3:
        return (flattened[:, None] @ rows).squeeze(1)
    return flattened @ rows
