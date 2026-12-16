"""Shared direct and revision flow for bounded physical observations."""

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from ..models.rectified_flow import SinusoidalTimeEmbedding
from .constrained_types import Demand, RevisionSource
from .local_network import _HEADS, _WIDTH, LocalExchange, _LocalProposalBlock
from .local_types import LocalPublic, LocalSpec, clamp_fields, clamp_members, normalized_measure


@dataclass(frozen=True)
class SignedDeficits:
    """Native reductions and dimensionless signed errors for individual terms."""

    value: Tensor
    evaluable: Tensor
    available: Tensor
    scaled: Tensor
    lower_deficit: Tensor
    upper_deficit: Tensor
    signed_deficit: Tensor
    lower_slack: Tensor
    upper_slack: Tensor
    inside: Tensor


@dataclass(frozen=True)
class ConstrainedExchange(LocalExchange):
    incidence: Tensor
    source_gate: Tensor
    prior_bias: Tensor
    message_variance: Tensor


@dataclass(frozen=True)
class ConstrainedPrediction:
    member_velocity: Tensor
    field_velocity: Tensor
    early_field_velocity: Tensor
    assignment: Tensor
    strength: Tensor
    blocks: tuple[ConstrainedExchange, ...]
    source_deficits: SignedDeficits | None
    provisional_deficits: SignedDeficits | None
    provisional_fields: Tensor | None
    prior_available: Tensor | None


def _ordered_support(public: LocalPublic) -> Tensor:
    support = public.support
    if support.ndim == 3:
        support = torch.stack((support.clamp_min(0), (-support).clamp_min(0)), dim=-1)
    local = (public.term_mask & ~public.global_terms)[:, None] & (public.measure > 0)[..., None]
    return support.masked_fill(~local[..., None], 0)


def signed_deficits(
    public: LocalPublic,
    demand: Demand,
    fields: Tensor,
    valid: Tensor,
    *,
    provisional: bool = False,
    support: Tensor | None = None,
) -> SignedDeficits:
    """Evaluate adapter-certified point and signed weighted-mean operations.

    A role must have every contributing sample available. Each role is reduced
    independently before taking the difference in native units.
    """
    support = _ordered_support(public) if support is None else support
    evaluable = public.term_mask & ~public.global_terms & demand.local
    if provisional:
        evaluable = evaluable & ~demand.exact
    channel = demand.channel.masked_fill(~evaluable, 0)
    indices = channel[:, None].expand(-1, fields.shape[1], -1)
    sample_valid = valid.gather(dim=-1, index=indices) & (public.measure > 0)[..., None]
    selected = fields.gather(dim=-1, index=indices).masked_fill(~sample_valid, 0)
    native = selected * demand.field_scale.gather(1, channel)[:, None] + demand.field_offset.gather(1, channel)[:, None]
    native = native.masked_fill(~sample_valid, 0)

    mass = support.sum(dim=1)
    missing = ((support > 0).any(dim=-1) & ~sample_valid).any(dim=1)
    available = evaluable & (mass[..., 0] > 0) & ~missing
    role_values = (support * native[..., None]).sum(dim=1) / mass.masked_fill(mass == 0, 1)
    value = (role_values[..., 0] - role_values[..., 1]).masked_fill(~available, 0)

    lower_present, upper_present = (demand.present & available[..., None]).unbind(dim=-1)
    lower, upper = demand.bounds.unbind(dim=-1)
    lower_margin = value.masked_fill(~lower_present, 0) - lower.masked_fill(~lower_present, 0)
    upper_margin = upper.masked_fill(~upper_present, 0) - value.masked_fill(~upper_present, 0)
    lower_closed, upper_closed = demand.closed.unbind(dim=-1)
    lower_inside = ~lower_present | (lower_margin > 0) | ((lower_margin == 0) & lower_closed)
    upper_inside = ~upper_present | (upper_margin > 0) | ((upper_margin == 0) & upper_closed)

    scaled = available & (demand.scale > 0)
    scale = demand.scale.masked_fill(~scaled, 1)
    lower_slack = lower_margin.masked_fill(~scaled, 0) / scale
    upper_slack = upper_margin.masked_fill(~scaled, 0) / scale
    lower_deficit = (-lower_slack).relu()
    upper_deficit = (-upper_slack).relu()
    return SignedDeficits(
        value,
        evaluable,
        available,
        scaled,
        lower_deficit,
        upper_deficit,
        lower_deficit - upper_deficit,
        lower_slack,
        upper_slack,
        available & lower_inside & upper_inside,
    )


class _DeficitInput(nn.Module):
    """Keep term and role identity through encoding before reducing query messages."""

    def __init__(self):
        super().__init__()
        self.term_message = nn.Linear(9, _WIDTH, bias=False)
        self.positive = nn.Linear(_WIDTH, _WIDTH, bias=False)
        self.negative = nn.Linear(_WIDTH, _WIDTH, bias=False)
        self.dispersion = nn.Linear(_WIDTH, _WIDTH, bias=False)

    def forward(self, deficits: SignedDeficits, terms: Tensor, support: Tensor, enabled: Tensor) -> Tensor:
        features = torch.stack(
            (
                deficits.lower_deficit,
                deficits.upper_deficit,
                deficits.signed_deficit,
                deficits.lower_slack,
                deficits.upper_slack,
                deficits.inside & deficits.scaled,
                deficits.available,
                deficits.scaled,
                enabled,
            ),
            dim=-1,
        )
        features = features.masked_fill(~enabled[..., None], 0).to(terms.dtype)
        messages = F.silu(self.term_message(features)) * (1 + terms.tanh())
        positive, negative = support.to(messages.dtype).unbind(dim=-1)
        weights = (positive + negative).masked_fill(~enabled[:, None], 0)
        mass = weights.sum(dim=-1, keepdim=True)
        mass = mass.masked_fill(mass == 0, 1)
        positive_message = positive @ messages
        negative_message = negative @ messages
        mean = (positive_message - negative_message) / mass
        variance = ((weights @ messages.square()) / mass - mean.square()).clamp_min(0)
        return self.positive(positive_message) + self.negative(negative_message) + self.dispersion(variance)


@dataclass(frozen=True)
class _GeometryFeatures:
    domain: Tensor
    query_member: Tensor
    member_pair: Tensor


def _geometry_features(
    public: LocalPublic, demand: Demand, member_records: Tensor, spatial_dim: int
) -> _GeometryFeatures:
    """Decode both coordinate systems before expressing lengths in reference units."""
    available = demand.geometry
    length = demand.length.masked_fill(~available, 1)
    axes = demand.axes.masked_fill(~available[:, None], 0)
    domain = torch.cat((axes / length[:, None], available[:, None]), dim=-1)
    locations = public.positions.masked_fill((public.measure <= 0)[..., None], 0) * axes[:, None]
    scale = demand.member_scale.masked_fill(~available[:, None], 0)
    offset = demand.member_offset.masked_fill(~available[:, None], 0)
    centers = member_records[..., :spatial_dim] * scale[:, None] + offset[:, None]
    displacement = (locations[:, :, None] - centers[:, None]) / length[:, None, None, None]
    distance = torch.linalg.vector_norm(displacement, dim=-1, keepdim=True)
    size = demand.size.masked_fill(~(available[:, None] & public.active), 0) / length[:, None]
    size = size[:, None, :, None].expand_as(distance)
    accessible = available[:, None, None] & (public.measure > 0)[..., None] & public.active[:, None]
    query_member = torch.cat((displacement, distance, size, accessible[..., None]), dim=-1)
    query_member = query_member.masked_fill(~accessible[..., None], 0)

    separation = torch.linalg.vector_norm(centers[:, :, None] - centers[:, None], dim=-1)
    diagonal = torch.eye(separation.shape[-1], dtype=torch.bool, device=separation.device)
    pair_available = available[:, None, None] & public.active[:, :, None] & public.active[:, None] & ~diagonal
    clearance = demand.clearance.masked_fill(~pair_available, 0)
    margin = ((separation - clearance) / length[:, None, None]).masked_fill(~pair_available, 0)
    member_pair = torch.stack((margin, pair_available), dim=-1)
    return _GeometryFeatures(domain, query_member, member_pair)


@dataclass(frozen=True)
class _SourcePrior:
    log_share: Tensor
    strength: Tensor
    available: Tensor


def _source_prior(public: LocalPublic, source: RevisionSource) -> _SourcePrior:
    """Construct the bounded prior on original, still-active member columns."""
    rows = (source.revision & source.prior)[:, None] & (public.measure > 0) & (source.strength > 0)
    shares = source.shares.detach().float().masked_fill(~(rows[..., None] & public.active[:, None]), 0)
    mass = shares.sum(dim=-1, keepdim=True)
    available = rows & (mass.squeeze(-1) > 0)
    conditional = shares / mass.masked_fill(mass == 0, 1)
    members = public.active.sum(dim=-1)[:, None, None]
    active = available[..., None] & public.active[:, None]
    log_share = (0.2 + 0.8 * members * conditional).log().masked_fill(~active, 0)
    strength = source.strength.detach().float().masked_fill(~available, 0).log1p()
    return _SourcePrior(log_share, strength, available)


class _ConstrainedProposalBlock(_LocalProposalBlock):
    """Round-2 proposal moments, consensus and return with geometric pair features."""

    def __init__(self, spec: LocalSpec):
        super().__init__(spec.member_dim)
        self.relative_geometry = nn.Linear(spec.spatial_dim + 3, _WIDTH, bias=False)
        self.clearance_bias = nn.Linear(2, _HEADS, bias=False)
        self.prior_gate = nn.Linear(_WIDTH + 2, 1)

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
        geometry: _GeometryFeatures,
        prior: _SourcePrior,
        block_transfer: bool,
        capture: bool,
    ):
        normalized_queries = self.query_norm(queries)
        query_features = self.query_pair(normalized_queries)
        member_features = self.member_pair(self.member_norm(members))
        relative = self.relative_geometry(geometry.query_member)
        pairs = F.silu(query_features[:, :, None, :] + member_features[:, None, :, :] + relative)
        messages = self.message(pairs)

        gate_context = torch.stack((prior.strength, prior.available), dim=-1).to(normalized_queries.dtype)
        gate = self.prior_gate(torch.cat((normalized_queries, gate_context), dim=-1)).sigmoid().squeeze(-1)
        gate = gate.masked_fill(~prior.available, 0)
        bias = (1 - time[:, None, None]) * gate[..., None] * prior.log_share
        logits = self.association(pairs).squeeze(-1)
        logits = logits + bias.to(logits.dtype)
        supported = measure > 0
        allowed = public.active[:, None, :] & supported[..., None]
        assignment = logits.masked_fill(~allowed, torch.finfo(logits.dtype).min).softmax(dim=-1)
        assignment = assignment.masked_fill(~allowed, 0)
        strength = F.softplus(self.strength(normalized_queries))
        member_strength = strength[..., :1].masked_fill(~allowed.any(dim=-1, keepdim=True), 0)
        environment_strength = strength[..., 1:].masked_fill(~supported[..., None], 0)
        if block_transfer:
            assignment = torch.zeros_like(assignment)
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
        attn_bias = self.clearance_bias(geometry.member_pair).permute(0, 3, 1, 2)
        attn_bias = attn_bias.masked_fill(consensus_padding[:, None, None, :], float("-inf"))
        consensus, _ = self.consensus(
            normalized,
            normalized,
            normalized,
            attn_mask=attn_bias.flatten(0, 1),
            need_weights=False,
        )
        members = self.member_update(commitment + consensus).masked_fill(~public.active[..., None], 0)
        free = public.active[..., None] & public.free
        velocity = self.member_velocity(members).masked_fill(~free, 0)
        provisional = clamp_members(public, member_records + (1 - time[:, None, None]) * velocity)
        returned = incidence @ self.return_embedding(provisional)

        environment_weights = measure * environment_strength.squeeze(-1)
        environment_mass = environment_weights.sum(dim=1, keepdim=True)
        environment_weights = environment_weights / environment_mass.masked_fill(environment_mass == 0, 1)
        environment_message = (environment_weights[:, None] @ normalized_queries).squeeze(1)
        environment = environment + self.environment_update(environment_message)
        queries = self.query_update(queries + returned + environment_strength * environment[:, None, :])
        queries = queries.masked_fill(~supported[..., None], 0)
        trace = (
            ConstrainedExchange(
                assignment,
                strength,
                service_mass,
                signed_contribution,
                provisional,
                velocity,
                returned,
                incidence,
                gate,
                bias,
                variance,
            )
            if capture
            else None
        )
        return queries, members, environment, velocity, assignment, strength, trace


class ConstrainedNetwork(nn.Module):
    """One joint network with an explicit residual input and a matched masked control."""

    def __init__(self, spec: LocalSpec, *, residual: bool):
        super().__init__()
        self.spec = spec
        self.residual = residual
        self.term_input = nn.Sequential(nn.Linear(spec.term_dim, _WIDTH), nn.SiLU())
        self.condition_input = nn.Linear(spec.condition_dim, _WIDTH)
        self.domain_input = nn.Linear(spec.spatial_dim + 1, _WIDTH, bias=False)
        self.mode_input = nn.Linear(1, _WIDTH, bias=False)
        self.positive_support = nn.Linear(_WIDTH, _WIDTH, bias=False)
        self.negative_support = nn.Linear(_WIDTH, _WIDTH, bias=False)
        self.query_input = nn.Linear(4 * spec.field_dim + spec.spatial_dim, _WIDTH)
        self.member_input = nn.Linear(3 * spec.member_dim, _WIDTH)
        self.type_embedding = nn.Embedding(spec.member_types, _WIDTH)
        self.time_embedding = SinusoidalTimeEmbedding(_WIDTH)
        self.environment_input = nn.Linear(_WIDTH, _WIDTH)
        self.blocks = nn.ModuleList(_ConstrainedProposalBlock(spec) for _ in range(3))
        self.field_output = nn.Linear(_WIDTH, spec.field_dim)
        self.provisional_input = nn.Linear(spec.field_dim, _WIDTH, bias=False)
        self.source_deficit_input = _DeficitInput()
        self.provisional_deficit_input = _DeficitInput()

    def forward(
        self,
        public: LocalPublic,
        members: Tensor,
        fields: Tensor,
        time: Tensor,
        demand: Demand,
        source: RevisionSource,
        *,
        capture: bool = False,
        block_transfer: bool = False,
    ) -> ConstrainedPrediction:
        member_records = clamp_members(public, members)
        geometry = _geometry_features(public, demand, member_records, self.spec.spatial_dim)
        prior = _source_prior(public, source)
        support = _ordered_support(public)
        terms = self.term_input(public.terms.masked_fill(~public.term_mask[..., None], 0))
        shared_mask = (public.term_mask & public.global_terms)[..., None]
        shared_terms = terms.masked_fill(~shared_mask, 0).sum(dim=1) / shared_mask.sum(dim=1).clamp_min(1)
        positive, negative = support.to(terms.dtype).unbind(dim=-1)
        local_terms = self.positive_support(positive @ terms) + self.negative_support(negative @ terms)
        shared = (
            self.condition_input(public.condition)
            + self.time_embedding(time)
            + shared_terms
            + self.domain_input(geometry.domain)
            + self.mode_input(source.revision[:, None].to(fields.dtype))
        )
        measure = normalized_measure(public.measure)
        supported = measure[..., None] > 0
        positions = public.positions.masked_fill(~supported, 0)
        fields = clamp_fields(public, fields)
        source_valid = source.valid & supported & source.revision[:, None, None]
        source_fields = source.fields.detach().masked_fill(~source_valid, 0)
        source_deficits = signed_deficits(public, demand, source_fields, source_valid, support=support)
        source_enabled = source_deficits.evaluable & source.revision[:, None] & self.residual
        source_input = self.source_deficit_input(source_deficits, terms, support, source_enabled)
        query_records = torch.cat((fields, public.observed, positions, source_fields, source_valid), dim=-1)
        queries = self.query_input(query_records) + shared[:, None, :] + local_terms + source_input
        queries = queries.masked_fill(~supported, 0)

        source_active = public.active & source.revision[:, None]
        source_members = source.members.detach().masked_fill(~source_active[..., None], 0)
        member_inputs = torch.cat((member_records, public.free, source_members), dim=-1)
        member_types = public.member_types.masked_fill(~public.active, 0)
        members = self.member_input(member_inputs) + self.type_embedding(member_types) + shared[:, None, :]
        members = members.masked_fill(~public.active[..., None], 0)
        environment = self.environment_input(shared)
        empty = ~public.active.any(dim=1, keepdim=True)
        first = torch.arange(public.active.shape[1], device=members.device) == 0
        consensus_padding = ~(public.active | (empty & first))
        free_fields = supported & ~public.observed

        traces = []
        provisional_input = None
        for layer, block in enumerate(self.blocks):
            if provisional_input is not None:
                queries = queries + provisional_input
            queries, members, environment, velocity, assignment, strength, trace = block(
                queries,
                members,
                environment,
                public=public,
                measure=measure,
                member_records=member_records,
                consensus_padding=consensus_padding,
                time=time,
                geometry=geometry,
                prior=prior,
                block_transfer=block_transfer,
                capture=capture,
            )
            if trace is not None:
                traces.append(trace)
            if layer == 0:
                early_velocity = self.field_output(queries).masked_fill(~free_fields, 0)
                provisional_fields = clamp_fields(public, fields + (1 - time[:, None, None]) * early_velocity).detach()
                provisional_deficits = signed_deficits(
                    public,
                    demand,
                    provisional_fields,
                    supported.expand_as(fields),
                    provisional=True,
                    support=support,
                )
                provisional_input = self.provisional_input(provisional_fields) + time[:, None, None].square() * (
                    self.provisional_deficit_input(
                        provisional_deficits,
                        terms,
                        support,
                        provisional_deficits.evaluable & self.residual,
                    )
                )

        field_velocity = self.field_output(queries).masked_fill(~free_fields, 0)
        return ConstrainedPrediction(
            velocity,
            field_velocity,
            early_velocity,
            assignment,
            strength,
            tuple(traces),
            source_deficits if capture else None,
            provisional_deficits if capture else None,
            provisional_fields if capture else None,
            prior.available if capture else None,
        )
