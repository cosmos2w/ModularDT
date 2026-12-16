"""A finite stochastic member policy. The only evolving physical state is the design."""

from dataclasses import dataclass
from math import sqrt

import torch
from torch import Tensor, nn

INITIAL = "Initial_Field_Transport"
REFRESHED = "Refreshed_Field_Transport"
MEMBER = "Refreshed_Member_Transport"
CONFIGURATIONS = (INITIAL, REFRESHED, MEMBER)


@dataclass(frozen=True)
class TransportSpec:
    member_dim: int
    query_dim: int
    context_dim: int
    axis_dim: int
    spatial_dim: int
    width: int = 128
    heads: int = 4
    mode_dim: int = 16
    exchanges: int = 2
    ranges: tuple = (0.20, 0.15, 0.10, 0.05)
    sigma: tuple = (0.20, 0.15, 0.10, 0.05)


@dataclass(frozen=True)
class ObservationBatch:
    members: Tensor  # [draw, member, features], public records and current feasibility
    active: Tensor
    free: Tensor
    queries: Tensor  # one row per ordered support of each physical term
    weights: Tensor  # zero for padded rows
    relative: Tensor  # [draw, query, member, spatial dimension]
    context: Tensor  # dated observed fields and availability at public locations
    shares: Tensor  # coalesced conditional member shares
    masses: Tensor  # module and environment mass, and availability
    signed: Tensor  # proposed signed increment on each support in operation units


def mlp(inputs, outputs, width):
    return nn.Sequential(nn.Linear(inputs, width), nn.SiLU(), nn.Linear(width, outputs))


class Exchange(nn.Module):
    """One learned query-to-member route, member exchange and explicit return."""

    def __init__(self, spec):
        super().__init__()
        w, h = spec.width, spec.heads
        self.heads = h
        self.pair = nn.Linear(spec.spatial_dim + 1, w)
        self.sender = nn.Linear(w, w)
        self.receiver = nn.Linear(w, w)
        self.route = nn.Linear(w, h)
        self.gate = nn.Linear(w + 3, h)
        nn.init.zeros_(self.gate.weight)
        nn.init.constant_(self.gate.bias, 0.22)
        self.message = nn.Linear(w, w)
        self.receive = mlp(4 * w + h, w, w)
        self.coordinate = nn.MultiheadAttention(w, h, batch_first=True)
        self.member_norm = nn.LayerNorm(w)
        self.back = mlp(w, w, w)
        self.request_norm = nn.LayerNorm(w)

    def forward(self, x, q, batch, shares, masses, *, trace):
        n, length, _width = q.shape
        count = x.shape[1]
        rel = batch.relative
        spatial = self.pair(torch.cat((rel, rel.square().sum(-1, keepdim=True)), -1))
        pair = torch.tanh(self.sender(q)[:, :, None] + self.receiver(x)[:, None] + spatial)
        logits = self.route(pair).masked_fill(~batch.active[:, None, :, None], -torch.inf)
        learned = logits.softmax(dim=2)
        gate = 0.9 * self.gate(torch.cat((q, masses), -1)).sigmoid() * masses[..., 2:]
        route = learned + gate[:, :, None] * (shares[..., None] - learned)
        weight = route * batch.weights[:, :, None, None]
        mass = weight.sum(1)
        message = self.message(pair).reshape(n, length, count, self.heads, -1)
        # Retain an explicit signed channel as well as the contextual messages.
        message = message * (1.0 + batch.signed.abs()[:, :, None, None, None])
        message = message + batch.signed[:, :, None, None, None]
        contributions = weight.unsqueeze(-1) * message
        total = contributions.sum(1)
        mean = total / mass.clamp_min(1e-8).unsqueeze(-1)
        variance = (weight.unsqueeze(-1) * (message - mean[:, None]).square()).sum(1)
        variance = variance / mass.clamp_min(1e-8).unsqueeze(-1)
        info = torch.cat([x, mass, mean.flatten(2), total.flatten(2), variance.flatten(2)], -1)
        x = x + self.receive(info)
        exchange = self.coordinate(x, x, x, key_padding_mask=~batch.active, need_weights=False)[0]
        x = self.member_norm(x + exchange).masked_fill(~batch.active[..., None], 0)
        returned = self.back(x).reshape(n, count, self.heads, -1)
        q = self.request_norm(q + (route[..., None] * returned[:, None]).sum(2).flatten(2))
        evidence = {}
        if trace:
            evidence = {
                "learned": learned,
                "gate": gate,
                "routes": route,
                "service": mass,
                "signed_messages": contributions,
                "returned": returned,
            }
        return x, q, evidence


class MemberTransport(nn.Module):
    def __init__(self, spec: TransportSpec):
        super().__init__()
        self.spec = spec
        w = spec.width
        self.member = mlp(spec.member_dim, w, w)
        self.query = mlp(spec.query_dim, w, w)
        self.context = mlp(spec.context_dim, w, w)
        self.mode = nn.Linear(spec.mode_dim, w)
        self.stage = nn.Embedding(len(spec.ranges), w)
        self.exchanges = nn.ModuleList(Exchange(spec) for _ in range(spec.exchanges))
        self.action = mlp(w, spec.axis_dim, w)
        nn.init.normal_(self.action[-1].weight, std=0.02 / sqrt(w))
        nn.init.zeros_(self.action[-1].bias)

    def forward(self, batch, mode, stage, *, expose_reads=False, trace=False):
        common = self.context(batch.context).mean(1) + self.mode(mode) + self.stage.weight[stage]
        x = self.member(batch.members) + common[:, None]
        q = self.query(batch.queries) + common[:, None]
        masses = batch.masses if expose_reads else torch.zeros_like(batch.masses)
        shares = batch.shares if expose_reads else torch.zeros_like(batch.shares)
        evidence = []
        for layer in self.exchanges:
            x, q, details = layer(x, q, batch, shares, masses, trace=trace)
            if trace:
                evidence.append(details)
        # Returned tentative actions from all requested supports inform the joint decision.
        request_context = (batch.weights[..., None] * q).sum(1)
        return self.action(x + request_context[:, None]).masked_fill(~batch.free, 0), evidence
