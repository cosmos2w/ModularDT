"""Conditional flow over unordered components and physical query records."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from ..models.rectified_flow import ResidualMLPBlock, SinusoidalTimeEmbedding
from .types import Prediction, Public, Spec

_WIDTH = 128
_HEADS = 4
_BLOCKS = 3
_ASSIGNMENT_FLOOR = 1e-4


def _member_distribution(logits: Tensor, active: Tensor, permutation: Tensor | None) -> Tensor:
    active = active[:, None, :]
    distribution = logits.masked_fill(~active, torch.finfo(logits.dtype).min).softmax(dim=-1)
    distribution = distribution.masked_fill(~active, 0)
    if permutation is not None:
        distribution = distribution.gather(-1, permutation[:, None, :].expand_as(distribution))
    return distribution


def _positive_log(weights: Tensor) -> Tensor:
    return weights.clamp_min(torch.finfo(weights.dtype).tiny).log()


class _JointBlock(nn.Module):
    """Attend jointly with membership priors on both directions of member/query exchange."""

    def __init__(self) -> None:
        super().__init__()
        self.association = nn.ModuleDict(
            {
                "query_key": nn.Linear(_WIDTH, _WIDTH, bias=False),
                "member_key": nn.Linear(_WIDTH, _WIDTH, bias=False),
            }
        )
        self.strength = nn.Linear(_WIDTH, 2)
        self.norm = nn.LayerNorm(_WIDTH)
        self.qkv = nn.Linear(_WIDTH, 3 * _WIDTH)
        self.output = nn.Linear(_WIDTH, _WIDTH)
        self.residual = ResidualMLPBlock(_WIDTH, dropout=0.0)

    def forward(
        self,
        queries: Tensor,
        members: Tensor,
        environment: Tensor,
        active: Tensor,
        measure: Tensor,
        permutation: Tensor | None,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        query_count, member_count = queries.shape[1], members.shape[1]
        tokens = torch.cat((queries, members, environment[:, None]), dim=1)
        normalized = self.norm(tokens)
        query_tokens, member_tokens, _ = normalized.split((query_count, member_count, 1), dim=1)
        query_keys = self.association["query_key"](query_tokens)
        member_keys = self.association["member_key"](member_tokens)
        scores = (query_keys @ member_keys.transpose(1, 2)) * (_WIDTH**-0.5)
        assignment = _member_distribution(scores, active, permutation)
        strength = F.softplus(self.strength(query_tokens))

        # Query records contribute in proportion to their measure whenever read as sources.
        measure_total = measure.sum(dim=1, keepdim=True)
        measure_total = measure_total.masked_fill(measure_total == 0, 1)
        query_mass = _positive_log(measure / measure_total).masked_fill(measure <= 0, -torch.inf)
        member_read = (assignment + _ASSIGNMENT_FLOOR).log() + _positive_log(strength[..., :1])
        environment_read = _positive_log(strength[..., 1:])
        batch = tokens.shape[0]
        query_bias = torch.cat((query_mass[:, None].expand(-1, query_count, -1), member_read, environment_read), dim=-1)
        member_bias = torch.cat(
            (
                member_read.transpose(1, 2) + query_mass[:, None],
                tokens.new_zeros(batch, member_count, member_count + 1),
            ),
            dim=-1,
        )
        environment_bias = torch.cat(
            (environment_read.transpose(1, 2) + query_mass[:, None], tokens.new_zeros(batch, 1, member_count + 1)),
            dim=-1,
        )
        bias = torch.cat((query_bias, member_bias, environment_bias), dim=1)
        key_active = F.pad(active, (query_count, 1), value=True)
        bias = bias.masked_fill(~key_active[:, None, :], -torch.inf)

        head_dim = _WIDTH // _HEADS
        projected = self.qkv(normalized).reshape(batch, -1, 3, _HEADS, head_dim)
        query_heads, key_heads, value_heads = projected.permute(2, 0, 3, 1, 4).unbind(0)
        attended = F.scaled_dot_product_attention(query_heads, key_heads, value_heads, attn_mask=bias[:, None])
        attended = attended.transpose(1, 2).reshape_as(tokens)
        updated = self.residual(tokens + self.output(attended))
        queries, members, environment = updated.split((query_count, member_count, 1), dim=1)
        return queries, members, environment.squeeze(1), assignment, strength


class _ProposalBlock(nn.Module):
    """Reconcile physical proposals and send the resulting member updates back to queries."""

    def __init__(self, spec: Spec) -> None:
        super().__init__()
        self.spatial_dim = spec.spatial_dim
        self.query_norm = nn.LayerNorm(_WIDTH)
        self.member_norm = nn.LayerNorm(_WIDTH)
        self.proposal_query = nn.Linear(_WIDTH, _WIDTH)
        self.proposal_member = nn.Linear(_WIDTH, _WIDTH, bias=False)
        self.proposal_output = nn.Linear(_WIDTH, spec.member_dim)
        self.association = nn.Linear(_WIDTH, 1, bias=False)
        self.strength = nn.Linear(_WIDTH, 2)
        self.proposal_features = nn.Sequential(nn.Linear(spec.member_dim, _WIDTH), nn.SiLU())
        self.commitment = nn.Linear(2 * _WIDTH + 1, _WIDTH)
        self.member_prior = nn.Linear(_WIDTH, _WIDTH)
        self.consensus_norm = nn.LayerNorm(_WIDTH)
        self.consensus = nn.MultiheadAttention(_WIDTH, _HEADS, batch_first=True)
        self.member_update = ResidualMLPBlock(_WIDTH, dropout=0.0)
        self.member_velocity = nn.Linear(_WIDTH, spec.member_dim)
        self.return_embedding = nn.Linear(spec.member_dim, _WIDTH)
        self.environment_update = nn.Linear(_WIDTH, _WIDTH, bias=False)
        self.query_update = ResidualMLPBlock(_WIDTH, dropout=0.0)

    def forward(
        self,
        queries: Tensor,
        members: Tensor,
        member_prior: Tensor,
        environment: Tensor,
        positions: Tensor,
        measure: Tensor,
        member_records: Tensor,
        active: Tensor,
        clamped: Tensor,
        time: Tensor,
        permutation: Tensor | None,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        normalized_queries = self.query_norm(queries)
        query_features = self.proposal_query(normalized_queries)
        member_features = self.proposal_member(self.member_norm(members))
        pair = F.silu(query_features[:, :, None, :] + member_features[:, None, :, :])
        local = self.proposal_output(pair)
        common_positions = positions[:, :, None, :] + local[..., : self.spatial_dim]
        proposals = torch.cat((common_positions, local[..., self.spatial_dim :]), dim=-1)
        proposals = proposals.masked_fill(~active[:, None, :, None], 0)
        assignment = _member_distribution(self.association(pair).squeeze(-1), active, permutation)
        strength = F.softplus(self.strength(normalized_queries))

        weights = measure[..., None] * strength[..., :1] * assignment
        mass = weights.sum(dim=1)
        normalized_weights = weights / mass.masked_fill(mass == 0, 1)[:, None, :]
        proposal_features = self.proposal_features(proposals)
        mean = torch.einsum("bqm,bqmh->bmh", normalized_weights, proposal_features)
        second_moment = torch.einsum("bqm,bqmh->bmh", normalized_weights, proposal_features.square())
        summary = torch.cat((mean, second_moment, mass.log1p()[..., None]), dim=-1)
        commitment = self.commitment(summary) + self.member_prior(member_prior)
        normalized_commitment = self.consensus_norm(commitment)
        consensus, _ = self.consensus(
            normalized_commitment,
            normalized_commitment,
            normalized_commitment,
            key_padding_mask=~active,
            need_weights=False,
        )
        commitment = self.member_update(commitment + consensus)
        free = active & ~clamped
        velocity = self.member_velocity(commitment).masked_fill(~free[..., None], 0)
        members = members + commitment.masked_fill(~free[..., None], 0)

        # The return carries the component's provisional clean estimate in encoded units.
        # A fixed member contributes its supplied record because its velocity is zero.
        committed_records = member_records + (1 - time[:, None, None]) * velocity
        returned = assignment @ self.return_embedding(committed_records)
        environment_weights = measure * strength[..., 1]
        environment_mass = environment_weights.sum(dim=1, keepdim=True)
        environment_weights = environment_weights / environment_mass.masked_fill(environment_mass == 0, 1)
        environment_message = (environment_weights[:, None, :] @ normalized_queries).squeeze(1)
        environment = environment + self.environment_update(environment_message)
        queries = self.query_update(
            queries + strength[..., :1] * returned + strength[..., 1:] * environment[:, None, :]
        )
        return queries, members, environment, velocity, assignment, strength, proposals


class AssemblyNetwork(nn.Module):
    """One inverse generator with discrete heads and a conditional continuous flow."""

    def __init__(self, spec: Spec, route: str) -> None:
        super().__init__()
        self.spec = spec
        self.route = route
        if route not in ("Joint_Context_Flow", "Shared_Query_Assembly"):
            raise ValueError(f"Unknown assembly route {route!r}")

        self.term_input = nn.Sequential(nn.Linear(spec.term_dim, _WIDTH), nn.SiLU())
        self.fixed_input = nn.Sequential(nn.Linear(spec.member_dim, _WIDTH), nn.SiLU())
        self.allowed_input = nn.Linear(len(spec.counts), _WIDTH)
        self.public_context = nn.Sequential(nn.LayerNorm(_WIDTH), nn.Linear(_WIDTH, _WIDTH), nn.SiLU())
        self.count_embedding = nn.Embedding(len(spec.counts), _WIDTH)
        self.control_embedding = nn.Embedding(len(spec.controls) + 1, _WIDTH)
        self.count_head = nn.Sequential(nn.LayerNorm(_WIDTH), nn.Linear(_WIDTH, len(spec.counts)))
        self.control_head = nn.Sequential(nn.LayerNorm(_WIDTH), nn.Linear(_WIDTH, len(spec.controls)))
        self.positive_support = nn.Linear(_WIDTH, _WIDTH, bias=False)
        self.negative_support = nn.Linear(_WIDTH, _WIDTH, bias=False)
        self.query_input = nn.Linear(spec.query_dim + spec.spatial_dim, _WIDTH)
        self.member_input = nn.Linear(spec.member_dim + 1, _WIDTH)
        self.time_embedding = SinusoidalTimeEmbedding(_WIDTH)
        self.environment_input = nn.Linear(_WIDTH, _WIDTH)
        self.query_output = nn.Linear(_WIDTH, spec.query_dim)
        self.valid_head = nn.Linear(_WIDTH, 1)
        if route == "Joint_Context_Flow":
            self.blocks = nn.ModuleList(_JointBlock() for _ in range(_BLOCKS))
            self.member_output = nn.Linear(_WIDTH, spec.member_dim)
        else:
            self.blocks = nn.ModuleList(_ProposalBlock(spec) for _ in range(_BLOCKS))

    def _encode_public(self, public: Public) -> tuple[Tensor, Tensor]:
        term_mask = public.term_mask[..., None]
        terms = self.term_input(public.terms.masked_fill(~term_mask, 0)).masked_fill(~term_mask, 0)
        term_pool = terms.sum(dim=1) / term_mask.sum(dim=1).clamp_min(1)
        fixed_mask = public.fixed_mask[..., None]
        fixed = self.fixed_input(public.fixed.masked_fill(~fixed_mask, 0)).masked_fill(~fixed_mask, 0)
        fixed_pool = fixed.sum(dim=1) / fixed_mask.sum(dim=1).clamp_min(1)
        allowed = self.allowed_input(public.allowed.to(terms.dtype))
        return self.public_context(term_pool + fixed_pool + allowed), terms

    def count_logits(self, public: Public) -> Tensor:
        context, _ = self._encode_public(public)
        logits = self.count_head(context + self.control_embedding(public.control + 1))
        return logits.masked_fill(~public.allowed, -torch.inf)

    def control_logits(self, public: Public, count: Tensor) -> Tensor:
        context, _ = self._encode_public(public)
        return self.control_head(context + self.count_embedding(count))

    def forward(
        self,
        public: Public,
        count: Tensor,
        control: Tensor,
        members: Tensor,
        active: Tensor,
        clamped: Tensor,
        queries: Tensor,
        time: Tensor,
        *,
        permutation: Tensor | None = None,
    ) -> Prediction:
        """Predict velocities and the live assignment for the selected count and control.

        An intervention may permute assignment columns within compatible free members.
        Member states, local proposals and immutable contributors stay in their original slots.
        """
        context, terms = self._encode_public(public)
        time_encoding = self.time_embedding(time)
        condition = context + self.count_embedding(count) + self.control_embedding(control + 1) + time_encoding
        support = public.support.masked_fill(~public.term_mask[:, None, :], 0)
        local_request = self.positive_support(support.clamp_min(0) @ terms)
        local_request = local_request + self.negative_support((-support).clamp_min(0) @ terms)
        query_state = self.query_input(torch.cat((queries, public.positions), dim=-1))
        query_state = query_state + local_request + condition[:, None, :]
        member_records = members.masked_fill(~active[..., None], 0)
        member_state = self.member_input(torch.cat((member_records, clamped[..., None].to(members.dtype)), dim=-1))
        environment = self.environment_input(condition)

        proposals = None
        if self.route == "Joint_Context_Flow":
            for block in self.blocks:
                query_state, member_state, environment, assignment, strength = block(
                    query_state, member_state, environment, active, public.measure, permutation
                )
            member_velocity = self.member_output(member_state).masked_fill(~(active & ~clamped)[..., None], 0)
        else:
            # This prior sees the current component records and time. Request-dependent
            # features enter the component update through the aggregated proposals.
            member_prior = member_state + time_encoding[:, None, :]
            for block in self.blocks:
                query_state, member_state, environment, member_velocity, assignment, strength, proposals = block(
                    query_state,
                    member_state,
                    member_prior,
                    environment,
                    public.positions,
                    public.measure,
                    member_records,
                    active,
                    clamped,
                    time,
                    permutation,
                )
        return Prediction(
            member_velocity=member_velocity,
            query_velocity=self.query_output(query_state),
            assignment=assignment,
            strength=strength,
            valid_logits=self.valid_head(query_state).squeeze(-1),
            proposals=proposals,
        )
