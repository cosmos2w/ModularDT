"""Learn request-independent finite changes on an applied receiver relation."""

from typing import NamedTuple

import torch
from torch import nn
from torch.nn.functional import silu

from honf_runtime.compat import load_trusted_checkpoint

from .field_effect_batch import stack_effect_sites
from .field_effect_scoring import (
    KnownEditScorer, finite_effect_loss, known_edit_order_loss, score_effect_predictions,
)
from .inventory_network import mlp

__all__ = [
    "FiniteEffectEncoder", "FiniteEffectDecoder", "KnownEditScorer", "finite_effect_loss",
    "known_edit_order_loss", "score_effect_predictions", "stack_effect_sites", "load_finite_response", "load_residual_response",
]

RESIDUAL_RESPONSE_SCHEMA = "honf_finite_residual_fit_v1"
FINITE_RESPONSE_SCHEMA = "honf_finite_response_fit_v1"


class EffectFeatures(NamedTuple):
    axes: torch.Tensor
    member_paths: torch.Tensor
    receiver_paths: torch.Tensor


class FiniteEffectEncoder(nn.Module):
    """Describe parent state, channels and motion coordinates before selecting a goal."""

    def __init__(self, member_dim, context_dim, query_dim, axes, fields, contrast_dim,
                 receiver_value_dim=0, *, width=32, row_dim=19):
        super().__init__()
        self.dimensions = dict(member_dim=member_dim, context_dim=context_dim, query_dim=query_dim,
                               axes=axes, fields=fields, contrast_dim=contrast_dim,
                               receiver_value_dim=receiver_value_dim, width=width, row_dim=row_dim)
        self.width = width
        self.member = mlp(member_dim + query_dim + 3 * axes, width, width)
        self.scenario = nn.Linear(context_dim, width)
        self.axis = nn.Linear(3, width)
        self.axis_identity = nn.Parameter(torch.empty(axes, width))
        self.field_identity = nn.Parameter(torch.empty(fields, width))
        nn.init.normal_(self.axis_identity, std=.15)
        nn.init.normal_(self.field_identity, std=.15)
        self.axis_argument = nn.Linear(1, width, bias=False)
        self.axis_basis = nn.Linear(width, width)
        self.site = nn.Linear(query_dim + 2 * fields, width)
        self.receiver = nn.Linear(query_dim + 1, width)
        self.receiver_environment = nn.Linear(query_dim + 1, width, bias=False)
        self.site_offset = nn.Linear(query_dim, width, bias=False)
        self.module_offset = nn.Linear(query_dim, width, bias=False)
        self.site_receiver = nn.Linear(width, width)
        self.site_member = nn.Linear(width, width)
        self.value = None
        value_features = 0
        if receiver_value_dim:
            head_width = max(1, width // contrast_dim)
            self.value = nn.Linear(receiver_value_dim, head_width, bias=False)
            value_features = 2 * contrast_dim * head_width
        self.relation = nn.Linear(contrast_dim + value_features + 2, width)
        self.row_combiner = mlp(4 * width + row_dim, width, width)
        self.row_weight = nn.Linear(width, 1)

    @classmethod
    def from_sites(cls, sites, *, width=32):
        return cls(
            sites.members.shape[-1], sites.context.shape[-1], sites.position.shape[-1],
            sites.free.shape[-1], sites.standard.shape[-1], sites.gamma.shape[-1],
            sites.projected.shape[-1], width=width,
        )

    def forward(self, batch):
        context = self.scenario(batch.context.asinh())
        attributes = torch.cat((batch.members, batch.member_positions,
                                batch.reference, batch.free, batch.leverage), -1)
        members = self.member(attributes.asinh()) + context[:, None]
        mechanics = self.axis(torch.stack((batch.reference, batch.free, batch.leverage), -1))
        axes = members[..., None, :] + mechanics + self.axis_identity

        r_parent, r_site, r_receiver = batch.receiver_index.unbind(-1)
        receiver_pos = batch.receiving[r_parent, r_receiver, :-1]
        site_pos = batch.position[r_parent, r_site]
        site = self.site(torch.cat((batch.position, batch.standard, batch.valid), -1).asinh())
        receiver = (
            self.receiver(batch.receiving[r_parent, r_receiver]) + context[r_parent]
            + self.receiver_environment(batch.environment)
            + self.site_offset(site_pos - receiver_pos) + site[r_parent, r_site]
        )
        receiver_features = self.site_receiver(silu(receiver[:, None] + self.field_identity))

        m_parent, _, m_receiver, donor = batch.member_index.unbind(-1)
        available = batch.projected_valid[m_parent, donor, None]
        relation = [batch.gamma, batch.gamma_valid[:, None], available]
        if self.value is not None:
            projected = self.value(batch.projected)[m_parent, donor]
            projected = projected * available[..., None]
            relation.extend((projected.flatten(-2), (projected * batch.gamma[..., None]).flatten(-2)))
        module = (
            receiver[batch.member_receiver] + members[m_parent, donor]
            + self.module_offset(batch.member_positions[m_parent, donor] - batch.receiving[m_parent, m_receiver, :-1])
            + self.relation(torch.cat(relation, -1).asinh())
        )
        member_features = self.site_member(silu(module[:, None] + self.field_identity))
        return EffectFeatures(axes, member_features, receiver_features)

    def axis_features(self, axes, amount):
        """Use the same nonlinear coordinate embedding on private edits and public probes."""
        return self.axis_basis(silu(axes[:, None] + self.axis_argument(amount[..., None].asinh())))

    @staticmethod
    def _request_sum(features, data, route, mass):
        values = features[route.edge, route.factor] * mass[route.edge, None]
        weighted = (route.weights[..., None] * values[:, None]).flatten(1)
        reduced = torch.segment_reduce(weighted, "sum", lengths=route.lengths, unsafe=True)
        return reduced.view(*data, 4, features.shape[-1])

    def request_contractions(self, features, batch, member_routes, receiver_routes, rows):
        """Preserve separate coefficient and demand lobes for each receiver and member."""
        parents, receivers, owners = batch.incident.shape
        direct = self._request_sum(features.member_paths, (parents, rows, owners), member_routes, batch.beta)
        grouped = self._request_sum(features.receiver_paths, (parents, rows, receivers), receiver_routes, batch.alpha)
        returned = batch.incident.transpose(-2, -1)[:, None] @ grouped.flatten(-2)
        return direct + returned.view_as(direct)

    def for_request(self, effect_request, batch, *, features=None, row_combiner=None, row_weight=None):
        effects, member, receiver = effect_request
        features = self(effects) if features is None else features
        row_combiner = self.row_combiner if row_combiner is None else row_combiner
        row_weight = self.row_weight if row_weight is None else row_weight
        parents, rows, _ = batch["rows"].shape
        contractions = self.request_contractions(features, effects, member, receiver, rows)
        row_data = batch["rows"][:, :, None].expand(-1, -1, effects.free.shape[1], -1)
        details = row_combiner(torch.cat((contractions.flatten(-2), row_data), -1).asinh())
        live = batch["row_valid"][:, :, None] & batch["member_valid"][:, None]
        weights = row_weight(details).squeeze(-1).masked_fill(~live, -1.e4).softmax(1) * live
        combined = (details * weights[..., None]).sum(1)

        arguments = effects.reference.new_tensor([0., -.25, .25, -1., 1.])
        arguments = arguments.view(1, -1, 1, 1).expand(parents, -1, *effects.reference.shape[1:])
        probes = self.axis_features(features.axes, arguments)
        basis = (probes[:, 1:] - probes[:, :1]).permute(0, 2, 3, 1, 4).flatten(-2)
        summary = combined[..., None, :].expand_as(features.axes)
        free = batch.get("free", effects.free)
        leverage = effects.leverage
        if "projector" in batch:
            leverage = batch["projector"].diagonal(dim1=-2, dim2=-1).reshape_as(free)
        return torch.cat((summary, basis), -1) * (free & (leverage > 0.))[..., None]


class FiniteEffectDecoder(nn.Module):
    """Decode changes for known feasible edits without using a field request."""

    def __init__(self, width, axes):
        super().__init__()
        self.fusion = mlp(width * axes, width, width)
        self.interaction = mlp(width, width, width)

    @staticmethod
    def _accumulate(feature, motion, path_mass, parent, site, parents, sites):
        response = torch.einsum("eaw,efw->eaf", motion, feature) * path_mass[:, None, None]
        shape = (parents * sites, *response.shape[1:])
        return response.new_zeros(shape).index_add(0, parent * sites + site, response)

    def forward(self, encoder, batch, actions, *, detached=False, return_parts=False, features=None):
        if (actions.ndim != 4 or actions.shape[0] != batch.free.shape[0]
                or actions.shape[-2:] != batch.free.shape[1:]):
            raise ValueError("Expected feasible standardized actions [parent, action, member, axis]")
        features = encoder(batch) if features is None else features
        actions = torch.where((batch.free & (batch.leverage > 0.))[:, None], actions, 0.)
        has_edit = actions.ne(0.).any(-1)
        zero = actions.new_zeros((len(actions), 1, *actions.shape[-2:]))
        coordinates = encoder.axis_features(features.axes, torch.cat((zero, actions), 1))
        if detached:
            features = EffectFeatures(*(value.detach() for value in features))
            coordinates = coordinates.detach()
        member = self.fusion(coordinates.flatten(-2))
        member = (member[:, 1:] - member[:, :1]) * has_edit[..., None]
        incident = batch.incident[:, None, :, :, None]
        weighted = incident * member[:, :, None]
        baseline = self.interaction(weighted.new_zeros(weighted.shape[-1]))
        single = self.interaction(weighted) - baseline
        together = self.interaction(weighted.sum(-2)) - baseline
        multi = ((incident[..., 0] > 0.) & has_edit[:, :, None]).sum(-1) > 1
        interactions = (together - single.sum(-2)) * multi[..., None]

        parents, sites, fields = batch.standard.shape
        m_parent, m_site, _, donor = batch.member_index.unbind(-1)
        r_parent, r_site, receiver = batch.receiver_index.unbind(-1)
        direct = self._accumulate(features.member_paths, member[m_parent, :, donor],
                                  batch.beta, m_parent, m_site, parents, sites)
        coupled = self._accumulate(features.receiver_paths, interactions[r_parent, :, receiver],
                                   batch.alpha, r_parent, r_site, parents, sites)

        def restore(values):
            return values.reshape(parents, sites, actions.shape[1], fields).transpose(1, 2) * batch.valid[:, None]

        if return_parts:
            return restore(direct + coupled), restore(direct), restore(coupled)
        return restore(direct + coupled)


def load_finite_response(path, device="cpu"):
    """Load the independently fitted encoder and decoder for inference or frozen training use."""
    return _load_effect(path, device, FINITE_RESPONSE_SCHEMA)


def load_residual_response(path, device="cpu"):
    """Return the additive correction only. Inference must supply its frozen base."""
    return _load_effect(path, device, RESIDUAL_RESPONSE_SCHEMA)


def _load_effect(path, device, schema):
    state = load_trusted_checkpoint(path)
    if state.get("schema") != schema:
        raise ValueError(f"Expected a {schema} checkpoint at {path}")
    dimensions = state["dimensions"]
    encoder = FiniteEffectEncoder(**dimensions)
    decoder = FiniteEffectDecoder(dimensions["width"], dimensions["axes"])
    model = nn.ModuleDict({"encoder": encoder, "decoder": decoder})
    model.load_state_dict(state["model"])
    model.to(device=device).eval().requires_grad_(False)
    metadata = {key: state[key] for key in ("configuration", "seed", "epoch", "dimensions", "normalization")}
    metadata.update({key: state["parents"][key] for key in ("relation_treatment", "physical_view")})
    if schema == RESIDUAL_RESPONSE_SCHEMA:
        metadata["potential"] = state["parents"]["potential"]
    return encoder, decoder, metadata
