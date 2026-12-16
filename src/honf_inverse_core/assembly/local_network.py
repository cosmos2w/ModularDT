"""One field-and-member velocity model for all local assembly objectives."""

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from ..models.rectified_flow import ResidualMLPBlock, SinusoidalTimeEmbedding
from .local_types import LocalPublic, LocalSpec, clamp_fields, clamp_members, normalized_measure

_WIDTH = 128
_HEADS = 4


@dataclass(frozen=True)
class LocalExchange:
    """Live quantities used by a proposal block when tracing is enabled."""

    assignment: Tensor
    strength: Tensor
    service_mass: Tensor
    signed_contribution: Tensor
    provisional_members: Tensor
    member_velocity: Tensor
    returned: Tensor


@dataclass(frozen=True)
class LocalPrediction:
    member_velocity: Tensor
    field_velocity: Tensor
    assignment: Tensor
    log_assignment: Tensor
    strength: Tensor
    context: Tensor | None
    blocks: tuple[LocalExchange, ...]


def _intervention_kernel(public: LocalPublic) -> Tensor:
    """Redistribute each slot's share within its exchangeable class."""
    typed = public.member_types[:, :, None] == public.member_types[:, None, :]
    same_free = (public.free[:, :, None] == public.free[:, None, :]).all(dim=-1)
    fixed = public.fixed.masked_fill(public.free | ~public.active[..., None], 0)
    same_fixed = (fixed[:, :, None] == fixed[:, None, :]).all(dim=-1)
    same_class = typed & same_free & same_fixed
    if public.exchange_group is not None:
        group = public.exchange_group
        same_class &= (group[:, :, None] == group[:, None, :]) & (group >= 0)[:, :, None]
    active_pairs = public.active[:, :, None] & public.active[:, None, :]
    identity = torch.eye(fixed.shape[1], device=fixed.device, dtype=torch.bool)
    compatible = (same_class | identity) & active_pairs
    return compatible.to(fixed.dtype) / compatible.sum(dim=-1, keepdim=True).clamp_min(1)


class _LocalProposalBlock(nn.Module):
    """Reconcile weighted signed messages and return the provisional clean records."""

    def __init__(self, member_dim: int):
        super().__init__()
        self.query_norm = nn.LayerNorm(_WIDTH)
        self.member_norm = nn.LayerNorm(_WIDTH)
        self.query_pair = nn.Linear(_WIDTH, _WIDTH)
        self.member_pair = nn.Linear(_WIDTH, _WIDTH, bias=False)
        self.association = nn.Linear(_WIDTH, 1, bias=False)
        self.strength = nn.Linear(_WIDTH, 2)
        self.message = nn.Linear(_WIDTH, _WIDTH)
        self.commitment = nn.Linear(2 * _WIDTH + 1, _WIDTH, bias=False)
        self.consensus_norm = nn.LayerNorm(_WIDTH)
        self.consensus = nn.MultiheadAttention(_WIDTH, _HEADS, batch_first=True)
        self.member_update = ResidualMLPBlock(_WIDTH, dropout=0.0)
        self.member_velocity = nn.Linear(_WIDTH, member_dim)
        self.return_embedding = nn.Linear(member_dim, _WIDTH)
        self.environment_update = nn.Linear(_WIDTH, _WIDTH, bias=False)
        self.query_update = ResidualMLPBlock(_WIDTH, dropout=0.0)

    def forward(
        self,
        queries: Tensor,
        members: Tensor,
        environment: Tensor,
        *,
        public: LocalPublic,
        measure: Tensor,
        member_records: Tensor,
        consensus_padding: Tensor,
        time: Tensor,
        block_transfer: bool,
        mix_assignment: float,
        exchange: Tensor | None,
        capture: bool,
    ):
        normalized_queries = self.query_norm(queries)
        query_features = self.query_pair(normalized_queries)
        member_features = self.member_pair(self.member_norm(members))
        pairs = F.silu(query_features[:, :, None, :] + member_features[:, None, :, :])
        messages = self.message(pairs)

        logits = self.association(pairs).squeeze(-1)
        supported = measure > 0
        allowed = public.active[:, None, :] & supported[..., None]
        log_assignment = logits.masked_fill(~allowed, torch.finfo(logits.dtype).min).log_softmax(dim=-1)
        assignment = log_assignment.exp().masked_fill(~allowed, 0)
        log_assignment = log_assignment.masked_fill(~allowed, 0)
        if exchange is not None:
            assignment = assignment.lerp(assignment @ exchange.to(assignment.dtype), mix_assignment)
            log_assignment = assignment.clamp_min(torch.finfo(assignment.dtype).tiny).log().masked_fill(~allowed, 0)
        strength = F.softplus(self.strength(normalized_queries))
        member_strength = strength[..., :1].masked_fill(~allowed.any(dim=-1, keepdim=True), 0)
        environment_strength = strength[..., 1:].masked_fill(~supported[..., None], 0)
        if block_transfer:
            assignment = torch.zeros_like(assignment)
            log_assignment = torch.zeros_like(log_assignment)
            member_strength = torch.zeros_like(member_strength)
        strength = torch.cat((member_strength, environment_strength), dim=-1)

        incidence = member_strength * assignment
        weights = measure[..., None] * incidence
        service_mass = weights.sum(dim=1)
        signed_contribution = weights[..., None] * messages
        denominator = service_mass[..., None] + max(1e-8, torch.finfo(service_mass.dtype).tiny)
        mean = signed_contribution.sum(dim=1) / denominator
        second_moment = (signed_contribution * messages).sum(dim=1) / denominator
        variance = (second_moment - mean.square()).clamp_min(0)
        summary = torch.cat((mean, variance, service_mass.log1p()[..., None]), dim=-1)

        commitment = members + self.commitment(summary)
        normalized = self.consensus_norm(commitment)
        consensus, _ = self.consensus(
            normalized, normalized, normalized, key_padding_mask=consensus_padding, need_weights=False
        )
        members = self.member_update(commitment + consensus).masked_fill(~public.active[..., None], 0)
        free = public.active[..., None] & public.free
        velocity = self.member_velocity(members).masked_fill(~free, 0)
        provisional = clamp_members(public, member_records + (1.0 - time[:, None, None]) * velocity)
        returned = incidence @ self.return_embedding(provisional)

        environment_weights = measure * environment_strength.squeeze(-1)
        environment_mass = environment_weights.sum(dim=1, keepdim=True)
        environment_weights = environment_weights / environment_mass.masked_fill(environment_mass == 0, 1)
        environment_message = (environment_weights[:, None, :] @ normalized_queries).squeeze(1)
        environment = environment + self.environment_update(environment_message)
        queries = self.query_update(queries + returned + environment_strength * environment[:, None, :])
        queries = queries.masked_fill(~supported[..., None], 0)
        trace = (
            LocalExchange(assignment, strength, service_mass, signed_contribution, provisional, velocity, returned)
            if capture
            else None
        )
        return queries, members, environment, velocity, assignment, log_assignment, strength, trace


class LocalAssemblyNetwork(nn.Module):
    """Condition on immutable records and send local demands through query exchange."""

    def __init__(self, spec: LocalSpec):
        super().__init__()
        self.spec = spec
        self.term_input = nn.Sequential(nn.Linear(spec.term_dim, _WIDTH), nn.SiLU())
        self.condition_input = nn.Linear(spec.condition_dim, _WIDTH)
        self.positive_support = nn.Linear(_WIDTH, _WIDTH, bias=False)
        self.negative_support = nn.Linear(_WIDTH, _WIDTH, bias=False)
        self.query_input = nn.Linear(2 * spec.field_dim + spec.spatial_dim, _WIDTH)
        self.member_input = nn.Linear(2 * spec.member_dim, _WIDTH)
        self.type_embedding = nn.Embedding(spec.member_types, _WIDTH)
        self.time_embedding = SinusoidalTimeEmbedding(_WIDTH)
        self.environment_input = nn.Linear(_WIDTH, _WIDTH)
        self.blocks = nn.ModuleList(_LocalProposalBlock(spec.member_dim) for _ in range(3))
        self.field_output = nn.Linear(_WIDTH, spec.field_dim)
        # Register the optional head after every generating parameter so common seeds
        # initialize the same shared tensors with or without teacher supervision.
        self.context_projection = nn.Linear(_WIDTH, sum(spec.context_dims)) if spec.context_dims else None

    def _encode_terms(self, public: LocalPublic) -> tuple[Tensor, Tensor]:
        valid_terms = public.term_mask[..., None]
        terms = self.term_input(public.terms.masked_fill(~valid_terms, 0)).masked_fill(~valid_terms, 0)
        shared = public.global_terms & public.term_mask
        shared_terms = terms.masked_fill(~shared[..., None], 0).sum(dim=1) / shared.sum(dim=1, keepdim=True).clamp_min(1)
        local = (public.term_mask & ~shared)[:, None, :] & (public.measure > 0)[..., None]
        if public.support.ndim == 4:
            positive, negative = public.support.unbind(dim=-1)
        else:
            positive, negative = public.support.clamp_min(0), (-public.support).clamp_min(0)
        positive = positive.masked_fill(~local, 0).to(terms.dtype)
        negative = negative.masked_fill(~local, 0).to(terms.dtype)
        return shared_terms, self.positive_support(positive @ terms) + self.negative_support(negative @ terms)

    def forward(
        self,
        public: LocalPublic,
        members: Tensor,
        fields: Tensor,
        time: Tensor,
        *,
        block_transfer: bool = False,
        mix_assignment: float = 0.0,
        project_context: bool = False,
        capture: bool = False,
    ) -> LocalPrediction:
        shared_terms, local_terms = self._encode_terms(public)
        shared = self.condition_input(public.condition) + self.time_embedding(time) + shared_terms
        measure = normalized_measure(public.measure)
        supported = measure > 0
        positions = public.positions.masked_fill(~supported[..., None], 0)
        fields = clamp_fields(public, fields)
        query_records = torch.cat((fields, public.observed.to(fields.dtype), positions), dim=-1)
        queries = self.query_input(query_records) + shared[:, None, :] + local_terms
        queries = queries.masked_fill(~supported[..., None], 0)

        member_records = clamp_members(public, members)
        member_inputs = torch.cat((member_records, public.free.to(member_records.dtype)), dim=-1)
        member_types = public.member_types.masked_fill(~public.active, 0)
        members = self.member_input(member_inputs) + self.type_embedding(member_types) + shared[:, None, :]
        members = members.masked_fill(~public.active[..., None], 0)
        environment = self.environment_input(shared)

        # For an empty inventory the attention sees one zero placeholder, whose
        # output is discarded along with all other inactive member states.
        empty = ~public.active.any(dim=1, keepdim=True)
        first = torch.arange(public.active.shape[1], device=members.device) == 0
        consensus_padding = ~(public.active | (empty & first))
        exchange = _intervention_kernel(public) if mix_assignment else None
        context = None
        traces = []
        for layer, block in enumerate(self.blocks):
            queries, members, environment, velocity, assignment, log_assignment, strength, trace = block(
                queries,
                members,
                environment,
                public=public,
                measure=measure,
                member_records=member_records,
                consensus_padding=consensus_padding,
                time=time,
                block_transfer=block_transfer,
                mix_assignment=mix_assignment,
                exchange=exchange,
                capture=capture,
            )
            if trace is not None:
                traces.append(trace)
            if layer == 1 and project_context and self.context_projection is not None:
                context = self.context_projection(queries).masked_fill(~supported[..., None], 0)

        free_fields = supported[..., None] & ~public.observed
        field_velocity = self.field_output(queries).masked_fill(~free_fields, 0)
        return LocalPrediction(velocity, field_velocity, assignment, log_assignment, strength, context, tuple(traces))
