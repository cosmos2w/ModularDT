"""A sparse spatial condition encoder for the shared hybrid inventory flow."""

import torch
from torch import nn
from torch.nn.functional import silu

from .inventory_network import Context, Exchange, InventoryFlow, InventoryHeads, mean_set, mlp


def _gather(nodes, indices):
    return nodes.gather(1, indices[..., None].expand(-1, -1, nodes.shape[-1]))


def _pool(values, order, lengths):
    # Every output segment has one ordered reduction, including in CUDA replay.
    return torch.segment_reduce(_gather(values, order), "sum", lengths=lengths, axis=1, unsafe=True)


def _describe(pooled, slots, sides):
    pooled = pooled.reshape(len(pooled), slots, sides, pooled.shape[-1])
    mass = pooled[..., :1]
    described = torch.cat((pooled[..., 1:] / (mass + 1e-6), mass.log1p(), mass > 0), -1)
    return described.flatten(-2), mass.sum(2)


def _context(values, mass):
    return (values * mass).sum(1) / (mass.sum(1) + 1e-6)


class SpatialFlow(InventoryHeads):
    """Mix each signed row with the physical records at each receiver and donor.

    Each edge carries the exact weighted sum of a term basis over its native
    sites. The affine term map and receiver/donor gates are separable, so this
    is the same contraction as computing those learned term messages at every
    site first. The subsequent nonlinear edge map uses the pair-specific mean,
    mass, and the row. It runs before different receiver/donor pairs merge.
    """

    def __init__(self, member_dim, global_dim, group_dim, term_dim, environment_dim, neutral_dim,
                 max_members=12, width=96, heads=4):
        super().__init__()
        route = width // 4
        self.member = mlp(member_dim, width, width)
        self.scenario = mlp(global_dim, width, width)
        self.request = mlp(group_dim, width, width)
        self.neutral = mlp(neutral_dim, route, width)
        self.term = nn.Linear(term_dim, route, bias=False)
        self.receiving = nn.Linear(environment_dim, route)
        self.module_sending = nn.Linear(member_dim, route)
        self.environment_sending = nn.Linear(environment_dim, route)
        self.edge_request = nn.Linear(width, route)
        self.sign = nn.Embedding(2, route)
        self.edge_message = nn.Linear(route + 2, route)
        self.donor_message = mlp(2 * (route + 2), width, width)
        self.receiver_message = mlp(4 * (route + 2), width, width)
        self.birth_geometry = mlp(3, route, width)
        self.source_exchange = Exchange(width, heads)
        self.global_norm = nn.LayerNorm(width)
        self._init_inventory_heads(max_members, width, heads)

    def encode(self, source):
        group_mask, valid = source["group_valid"], source["valid"]
        rows = self.request(source["groups"]) * group_mask[..., None]
        members = self.member(source["members"])
        environment = source["environment_nodes"]
        sender = torch.cat((self.module_sending(source["members"]), self.environment_sending(environment)), 1)
        edge_row, sign, address, donor = source["edge_index"].unbind(-1)
        receiver_gate = 1 + _gather(self.receiving(environment), address).tanh()
        donor_gate = 1 + _gather(sender, donor).tanh()
        term = self.term(source["edge_terms"]) * receiver_gate * donor_gate
        row = _gather(self.edge_request(rows), edge_row)
        mass = source["edge_mass"][..., None] * source["edge_valid"][..., None]
        pair = torch.cat((silu(term + row + self.sign(sign)), mass.log1p(), mass > 0), -1)
        payload = torch.cat((mass, self.edge_message(pair) * mass), -1)

        # Donors retain their own identity. Receivers retain both role and sign
        # until their incident row messages have been combined.
        donor_sums = _pool(payload, source["donor_order"], source["donor_lengths"])
        receiver_sums = _pool(payload, source["receiver_order"], source["receiver_lengths"])
        donors, donor_mass = _describe(donor_sums, sender.shape[1], 2)
        receivers, receiver_mass = _describe(receiver_sums, environment.shape[1], 4)
        donor_state = self.donor_message(donors)
        slots = members.shape[1]
        local = donor_state[:, :slots] * (donor_mass[:, :slots] > 0)
        env = _context(donor_state[:, slots:], donor_mass[:, slots:])
        env += _context(self.receiver_message(receivers), receiver_mass)

        neutral = mean_set(self.neutral(source["neutral"]), source["neutral_valid"])
        common = self.global_norm(self.scenario(source["context"]) + mean_set(rows, group_mask) + neutral + env)

        # A potential birth has no donor edge. It receives rows by physical
        # location and the free space around its reference position.
        distance = source["member_query_xy"][:, :, None] - source["group_xy"][:, None]
        clearance = source["members"][..., -2, None, None].expand(-1, -1, distance.shape[2], -1)
        gate = self.birth_geometry(torch.cat((distance, clearance), -1)).sigmoid()
        birth = (gate * rows[:, None]).sum(2) / group_mask.sum(1, keepdim=True).clamp_min(1)[..., None]
        birth = birth * (valid & ~source["present"])[..., None]
        tokens = self.source_exchange(members + local + common[:, None] + birth, valid)
        pooled = self.global_norm(mean_set(tokens, valid) + common)
        return Context(tokens, pooled, valid)


def restore_model(configuration, dimensions):
    if configuration in ("Compiled_Moment_Flow", "Frozen_R8_Moments"):
        return InventoryFlow(**dimensions)
    if configuration in ("Spatial_Geometry_Flow", "Spatial_Member_Flow", "Spatial_Marginal_Flow",
                         "Spatial_Reassigned_Flow", "Spatial_Routed_Flow"):
        return SpatialFlow(**dimensions)
    raise ValueError(f"Unknown spatial flow configuration {configuration!r}")
